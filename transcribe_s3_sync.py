#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Transcribe audio files stored in S3 with speaker diarization and sync local audio to S3.
UPDATED: Added Amazon Transcribe Medical support for healthcare conversations.
UPGRADED: Added audio recording capability to capture .mp3 audio from microphone and save to local dir before syncing to S3.
UPGRADED: Enhanced speaker identification to clearly label Doctor, Patient, Nurse, Family Member, and others (for up to 10 speakers).
          Assumes order of appearance: First speaker = Doctor, Second = Patient, Third = Nurse, Fourth = Family Member, etc.
UPGRADED: Included confidence levels in the output text for words with confidence < 0.95 (appended as (conf)).
UPGRADED: Set defaults so the script can run with just "python transcribe_s3_sync.py" (records 60s by default, uses default bucket).

Workflow:
1) Record audio from microphone as .mp3 for 60 seconds (default) and save to local_dir.
2) Ensure S3 bucket exists.
3) Sync local folder (audio files) -> s3://<bucket>/<prefix>/.
4) For each audio object in that prefix:
   - Start an Amazon Transcribe Medical job.
   - Wait for completion.
   - Download the resulting transcript JSON.
   - Produce a clean, diarized text transcript with role labels and confidence levels.
   - Save outputs into ./output (or --output_dir).

Notes:
- Make sure your **S3 bucket and Transcribe Medical client are in the SAME region**.
- Default region here is us-east-1 (override with --region if needed).
- Medical transcription is optimized for healthcare conversations (doctor-patient, clinical notes).
- For audio recording, requires pyaudio and pydub libraries (pip install pyaudio pydub). Also needs ffmpeg for mp3 export (install via OS package manager).
- Speaker labels are assigned based on order of first appearance in the transcript.
- Confidence levels are shown for low-confidence words to highlight potential medical term errors.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import boto3
import requests
from botocore.exceptions import ClientError, EndpointConnectionError, NoCredentialsError

# For audio recording (install with: pip install pyaudio pydub)
import pyaudio
import wave
from pydub import AudioSegment

# ---------- Constants ----------

AUDIO_EXTS = {".mp3", ".mp4", ".m4a", ".wav", ".flac", ".ogg", ".amr", ".webm", ".wma"}

# Medical specialty options for Transcribe Medical (FIXED: using correct AWS values)
MEDICAL_SPECIALTIES = {
    "primarycare": "PRIMARYCARE",
    "cardiology": "CARDIOLOGY", 
    "neurology": "NEUROLOGY",
    "oncology": "ONCOLOGY",
    "radiology": "RADIOLOGY",
    "urology": "UROLOGY"
}

# Speaker labels for clear identification
SPEAKER_LABELS = ["Doctor", "Patient", "Nurse", "Family Member", "Other"] + [f"Additional Speaker {i}" for i in range(5, 10)]

# ---------- Data structures ----------

@dataclass
class Settings:
    """Runtime configuration."""
    bucket: str
    region: str
    local_dir: str
    s3_prefix: str
    language: str
    max_speakers: int
    channel_identification: bool
    output_dir: str
    log_file: str = "transcribe.log"
    use_medical: bool = True  # Default to medical transcription
    specialty: str = "primarycare"  # Medical specialty for Transcribe Medical
    record_duration: int = 60  # Default to record 60 seconds


# ---------- Logging ----------

def setup_logger(log_file: str) -> logging.Logger:
    """
    Configure a root logger that logs to both console (INFO+) and a file (DEBUG+).
    """
    logger = logging.getLogger("vt_medical")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    # Console handler (INFO and above)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch_fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
    ch.setFormatter(ch_fmt)

    # File handler (DEBUG and above)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh_fmt = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh.setFormatter(fh_fmt)

    logger.addHandler(ch)
    logger.addHandler(fh)

    logger.debug("Logger initialized.")
    return logger


# ---------- Audio Recording ----------

def record_audio(duration: int, filename: str, sample_rate: int = 44100, channels: int = 1, log: logging.Logger = None) -> None:
    """
    Record audio from microphone for the given duration and save as .mp3.
    """
    if log:
        log.info(f"🎤 Starting audio recording for {duration} seconds... Speak now! (Doctor-Patient conversation)")
        log.info("💡 Pro tip: Start with 'Doctor:' then 'Patient:' for better speaker identification")

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=channels, rate=sample_rate, input=True, frames_per_buffer=1024)
    frames = []

    for _ in range(0, int(sample_rate / 1024 * duration)):
        data = stream.read(1024)
        frames.append(data)

    stream.stop_stream()
    stream.close()
    p.terminate()

    # Save as temporary WAV
    wav_filename = filename.replace('.mp3', '.wav')
    wf = wave.open(wav_filename, 'wb')
    wf.setnchannels(channels)
    wf.setsampwidth(p.get_sample_size(pyaudio.paInt16))
    wf.setframerate(sample_rate)
    wf.writeframes(b''.join(frames))
    wf.close()

    # Convert to MP3 using pydub
    try:
        sound = AudioSegment.from_wav(wav_filename)
        sound.export(filename, format="mp3", bitrate="128k")
        log.info(f"✅ Audio recorded and saved as {filename}")
    except Exception as e:
        log.error(f"❌ MP3 conversion failed: {e}")
        log.info("💡 Make sure FFmpeg is installed and in your PATH")
        # Fallback to WAV
        os.rename(wav_filename, filename.replace('.mp3', '.wav'))
        log.info(f"📁 Saved as WAV instead: {filename.replace('.mp3', '.wav')}")

    # Clean up WAV if MP3 succeeded
    if os.path.exists(filename):
        os.remove(wav_filename)


# ---------- Utility helpers ----------

def sanitize_job_name(name: str) -> str:
    """
    Convert an arbitrary filename into a Transcribe-safe job name:
    only [0-9a-zA-Z._-] are allowed.
    """
    return re.sub(r"[^0-9a-zA-Z._-]", "_", name)


def create_clients(region: str, use_medical: bool):
    """
    Create Boto3 clients for S3 and Transcribe/Transcribe Medical.
    """
    session = boto3.Session(region_name=region)
    s3 = session.client("s3")
    
    if use_medical:
        transcribe = session.client("transcribe-medical")
    else:
        transcribe = session.client("transcribe")
    
    return s3, transcribe


# ---------- S3 operations ----------

def ensure_bucket(s3, bucket: str, region: str, log: logging.Logger) -> None:
    """
    Ensure the S3 bucket exists; create if missing.
    """
    try:
        s3.head_bucket(Bucket=bucket)
        log.info(f"✅ S3 bucket exists: {bucket}")
    except ClientError:
        log.info(f"🔄 Creating S3 bucket: {bucket} in {region} ...")
        try:
            if region == "us-east-1":
                s3.create_bucket(Bucket=bucket)
            else:
                s3.create_bucket(
                    Bucket=bucket,
                    CreateBucketConfiguration={"LocationConstraint": region},
                )
            waiter = s3.get_waiter("bucket_exists")
            waiter.wait(Bucket=bucket)
            log.info("✅ Bucket created.")
        except ClientError as e:
            log.error(f"❌ Failed to create bucket '{bucket}': {e}", exc_info=True)
            raise


def list_s3_objects_map(s3, bucket: str, prefix: str, log: logging.Logger) -> Dict[str, Tuple[int, int]]:
    """
    List objects under bucket/prefix.
    Returns: { key: (size_bytes, last_modified_epoch) }
    """
    results: Dict[str, Tuple[int, int]] = {}
    paginator = s3.get_paginator("list_objects_v2")
    try:
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                results[obj["Key"]] = (
                    obj["Size"],
                    int(obj["LastModified"].timestamp()),
                )
    except ClientError as e:
        log.error(f"❌ Failed to list s3://{bucket}/{prefix}: {e}", exc_info=True)
        raise
    return results


def should_upload(local_path: str, s3_entry: Optional[Tuple[int, int]]) -> bool:
    """
    Decide if a local file should be uploaded to S3 (size or mtime differs).
    """
    local_size = os.path.getsize(local_path)
    local_mtime = int(os.path.getmtime(local_path))
    if s3_entry is None:
        return True
    s3_size, s3_mtime = s3_entry
    return (local_size != s3_size) or (local_mtime > s3_mtime)


def sync_directory_to_s3(s3, settings: Settings, log: logging.Logger) -> Tuple[int, int]:
    """
    Upload new/changed audio files from local_dir -> s3://bucket/prefix/.
    Returns: (uploaded_count, skipped_count)
    """
    if not os.path.isdir(settings.local_dir):
        raise FileNotFoundError(f"Local directory not found: {settings.local_dir}")

    existing = list_s3_objects_map(s3, settings.bucket, settings.s3_prefix, log)
    uploaded = 0
    skipped = 0

    for root, _, files in os.walk(settings.local_dir):
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            if ext not in AUDIO_EXTS:
                continue
            local_path = os.path.join(root, name)
            rel = os.path.relpath(local_path, start=settings.local_dir).replace("\\", "/")
            key = f"{settings.s3_prefix}{rel}"
            entry = existing.get(key)

            if should_upload(local_path, entry):
                log.info(f"📤 Uploading {rel} -> s3://{settings.bucket}/{key}")
                try:
                    s3.upload_file(local_path, settings.bucket, key)
                except ClientError as e:
                    log.error(f"❌ Upload failed for {local_path}: {e}", exc_info=True)
                    raise
                uploaded += 1
            else:
                skipped += 1

    log.info(f"✅ S3 sync done. Uploaded: {uploaded}, Skipped (unchanged): {skipped}")
    return uploaded, skipped


def list_audio_keys_in_prefix(s3, settings: Settings, log: logging.Logger) -> List[str]:
    """
    Return the list of audio object keys under s3://bucket/prefix/.
    """
    files = list_s3_objects_map(s3, settings.bucket, settings.s3_prefix, log)
    audio_keys = [k for k in files if os.path.splitext(k)[1].lower() in AUDIO_EXTS]
    return audio_keys


# ---------- Transcribe Medical operations ----------

def start_transcribe_medical_job(
    transcribe,
    job_name: str,
    media_s3_uri: str,
    language: str,
    specialty: str,
    max_speakers: int,
    channel_identification: bool,
    log: logging.Logger,
) -> None:
    """
    Start an Amazon Transcribe Medical job optimized for healthcare conversations.

    - media_s3_uri MUST be like: s3://bucket/key
    - Language is en-US for Medical.
    - Specialty helps optimize medical term recognition.
    """
    settings = {
        "ShowAlternatives": True,  # Shows confidence scores for medical terms
        "ContentIdentificationType": "PHI",  # Detects Protected Health Information
        "ContentRedactionType": "PHI",  # Redacts PHI if needed
    }

    if channel_identification:
        settings["ChannelIdentification"] = True
        job_type = "CONVERSATION"
    else:
        settings["ShowSpeakerLabels"] = True
        settings["MaxSpeakerLabels"] = max(2, int(max_speakers))
        job_type = "CONVERSATION"

    args = {
        "MedicalTranscriptionJobName": job_name,
        "LanguageCode": language,
        "Media": {"MediaFileUri": media_s3_uri},
        "Settings": settings,
        "Specialty": MEDICAL_SPECIALTIES[specialty],
        "Type": job_type,
    }

    log.info(f"🔬 Starting Transcribe Medical job: {job_name} (Specialty: {MEDICAL_SPECIALTIES[specialty]})")
    try:
        transcribe.start_medical_transcription_job(**args)
    except ClientError as e:
        log.error(f"❌ Failed to start Transcribe Medical job '{job_name}': {e}", exc_info=True)
        raise


def start_transcribe_job(
    transcribe,
    job_name: str,
    media_s3_uri: str,
    language: str,
    max_speakers: int,
    channel_identification: bool,
    log: logging.Logger,
) -> None:
    """
    Start a regular Amazon Transcribe job (fallback when not using medical).
    """
    settings = {}
    if channel_identification:
        settings["ChannelIdentification"] = True
    else:
        settings["ShowSpeakerLabels"] = True
        settings["MaxSpeakerLabels"] = max(2, int(max_speakers))

    args = {
        "TranscriptionJobName": job_name,
        "Media": {"MediaFileUri": media_s3_uri},
        "Settings": settings,
    }

    if language and language.lower() != "auto":
        args["LanguageCode"] = language
    else:
        args["IdentifyLanguage"] = True

    log.info(f"🔊 Starting regular Transcribe job: {job_name}")
    try:
        transcribe.start_transcription_job(**args)
    except ClientError as e:
        log.error(f"❌ Failed to start Transcribe job '{job_name}': {e}", exc_info=True)
        raise


def wait_for_medical_job(transcribe, job_name: str, log: logging.Logger, poll_sec: int = 10, timeout_min: int = 180) -> dict:
    """
    Poll Transcribe Medical job status until completion or failure; returns job description.
    """
    deadline = time.time() + timeout_min * 60
    while time.time() < deadline:
        try:
            resp = transcribe.get_medical_transcription_job(MedicalTranscriptionJobName=job_name)
        except ClientError as e:
            log.error(f"❌ get_medical_transcription_job failed for {job_name}: {e}", exc_info=True)
            raise

        status = resp["MedicalTranscriptionJob"]["TranscriptionJobStatus"]
        if status in ("COMPLETED", "FAILED"):
            return resp
        log.info(f"⏳ Medical job {job_name} status: {status} ...")
        time.sleep(poll_sec)

    raise TimeoutError(f"⏰ Medical transcription job timed out: {job_name}")


def wait_for_job(transcribe, job_name: str, log: logging.Logger, poll_sec: int = 10, timeout_min: int = 180) -> dict:
    """
    Poll regular Transcribe job status until completion or failure; returns job description.
    """
    deadline = time.time() + timeout_min * 60
    while time.time() < deadline:
        try:
            resp = transcribe.get_transcription_job(TranscriptionJobName=job_name)
        except ClientError as e:
            log.error(f"❌ get_transcription_job failed for {job_name}: {e}", exc_info=True)
            raise

        status = resp["TranscriptionJob"]["TranscriptionJobStatus"]
        if status in ("COMPLETED", "FAILED"):
            return resp
        log.info(f"⏳ Job {job_name} status: {status} ...")
        time.sleep(poll_sec)

    raise TimeoutError(f"⏰ Transcription job timed out: {job_name}")


def download_json(url: str, dest_path: str, log: logging.Logger) -> None:
    """
    Download a JSON file from a URL (the Transcribe/Transcribe Medical transcript URI) to dest_path.
    """
    try:
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        with open(dest_path, "wb") as f:
            f.write(r.content)
    except requests.RequestException as e:
        log.error(f"❌ Failed to download transcript JSON from {url}: {e}", exc_info=True)
        raise


def build_speaker_map(speaker_labels: dict) -> Dict[str, str]:
    """
    Build a mapping: word start_time -> speaker_label for transcripts.
    """
    ts_to_spk: Dict[str, str] = {}
    for seg in speaker_labels.get("segments", []):
        spk = seg.get("speaker_label")
        for item in seg.get("items", []):
            start = item.get("start_time")
            if start:
                ts_to_spk[start] = spk
    return ts_to_spk


def pretty_print_medical_transcript(results: dict) -> str:
    """
    Produce a diarized "Doctor: text" / "Patient: text" / "Nurse: text" etc. transcript from Transcribe Medical 'results'.
    Enhanced for medical content with confidence levels appended to low-confidence words (<0.95).
    Speakers are assigned labels based on order of appearance.
    """
    transcripts = results.get("transcripts", [])
    items = results.get("items", [])
    speaker_labels = results.get("speaker_labels")

    # Fallback: single text
    if not speaker_labels:
        return transcripts[0]["transcript"] if transcripts else ""

    ts_to_spk = build_speaker_map(speaker_labels)
    spk_index: Dict[str, int] = {}

    def spk_name(lbl: Optional[str]) -> Optional[str]:
        if lbl is None:
            return None
        if lbl not in spk_index:
            spk_index[lbl] = len(spk_index)
        index = spk_index[lbl]  # 0-based for list
        return f"{SPEAKER_LABELS[index] if index < len(SPEAKER_LABELS) else f'Speaker {index + 1}'}: "

    out_lines: List[str] = []
    current_spk: Optional[str] = None
    current_line: List[str] = []

    def flush():
        nonlocal current_spk, current_line
        if current_spk is not None and current_line:
            out_lines.append(f"{current_spk}{' '.join(current_line)}")
        current_line = []

    for it in items:
        typ = it.get("type")
        if typ == "pronunciation":
            alt = it["alternatives"][0]
            word = alt["content"]
            confidence = float(alt.get("confidence", "1.0"))
            
            # Append confidence if low (show for all words < 0.95)
            if confidence < 0.95:
                word = f"{word} ({confidence:.2f})"
            
            start_time = it.get("start_time")
            name = spk_name(ts_to_spk.get(start_time, None)) or current_spk
            if name != current_spk:
                flush()
                current_spk = name
            current_line.append(word)
        elif typ == "punctuation":
            alt = it["alternatives"][0]
            punct = alt["content"]
            if current_line:
                current_line[-1] = current_line[-1] + punct
            else:
                current_line.append(punct)

    flush()
    return "\n".join(out_lines)


def pretty_print_transcript(results: dict) -> str:
    """
    Produce a diarized "Speaker N: text" transcript from regular Transcribe 'results'.
    """
    transcripts = results.get("transcripts", [])
    items = results.get("items", [])
    speaker_labels = results.get("speaker_labels")

    # Fallback: single text
    if not speaker_labels:
        return transcripts[0]["transcript"] if transcripts else ""

    ts_to_spk = build_speaker_map(speaker_labels)
    spk_index: Dict[str, int] = {}

    def spk_name(lbl: Optional[str]) -> Optional[str]:
        if lbl is None:
            return None
        if lbl not in spk_index:
            spk_index[lbl] = len(spk_index) + 1
        return f"Speaker {spk_index[lbl]}: "

    out_lines: List[str] = []
    current_spk: Optional[str] = None
    current_line: List[str] = []

    def flush():
        nonlocal current_spk, current_line
        if current_spk is not None and current_line:
            out_lines.append(f"{current_spk}{' '.join(current_line)}")
        current_line = []

    for it in items:
        typ = it.get("type")
        if typ == "pronunciation":
            alt = it["alternatives"][0]
            word = alt["content"]
            start_time = it.get("start_time")
            name = spk_name(ts_to_spk.get(start_time, None)) or current_spk
            if name != current_spk:
                flush()
                current_spk = name
            current_line.append(word)
        elif typ == "punctuation":
            alt = it["alternatives"][0]
            punct = alt["content"]
            if current_line:
                current_line[-1] = current_line[-1] + punct
            else:
                current_line.append(punct)

    flush()
    return "\n".join(out_lines)


def process_audio_key(
    s3,
    transcribe,
    key: str,
    settings: Settings,
    log: logging.Logger,
) -> None:
    """
    Run the full Transcribe/Transcribe Medical flow for a single S3 object key:
    start job -> wait -> download JSON -> format TXT.
    """
    basename = os.path.basename(key)
    job_base = os.path.splitext(basename)[0]
    safe_base = sanitize_job_name(job_base)
    job_name = f"vt_medical_{safe_base}_{uuid.uuid4().hex[:8]}" if settings.use_medical else f"vt_{safe_base}_{uuid.uuid4().hex[:8]}"

    # IMPORTANT: batch Transcribe needs an S3 URI
    media_s3_uri = f"s3://{settings.bucket}/{key}"

    # Start the appropriate job
    if settings.use_medical:
        start_transcribe_medical_job(
            transcribe=transcribe,
            job_name=job_name,
            media_s3_uri=media_s3_uri,
            language=settings.language,
            specialty=settings.specialty,
            max_speakers=settings.max_speakers,
            channel_identification=settings.channel_identification,
            log=log,
        )
        # Wait for completion
        resp = wait_for_medical_job(transcribe, job_name, log)
    else:
        start_transcribe_job(
            transcribe=transcribe,
            job_name=job_name,
            media_s3_uri=media_s3_uri,
            language=settings.language,
            max_speakers=settings.max_speakers,
            channel_identification=settings.channel_identification,
            log=log,
        )
        # Wait for completion
        resp = wait_for_job(transcribe, job_name, log)

    if settings.use_medical:
        job = resp["MedicalTranscriptionJob"]
    else:
        job = resp["TranscriptionJob"]
        
    status = job["TranscriptionJobStatus"]

    if status != "COMPLETED":
        reason = job.get("FailureReason", "Unknown")
        raise RuntimeError(f"❌ Job failed: {job_name} - {reason}")

    transcript_url = job["Transcript"]["TranscriptFileUri"]

    # Paths
    os.makedirs(settings.output_dir, exist_ok=True)
    service_name = "medical" if settings.use_medical else "transcribe"
    json_path = os.path.join(settings.output_dir, f"{job_base}_{service_name}.json")
    txt_path = os.path.join(settings.output_dir, f"{job_base}_{service_name}.txt")

    # Download JSON + write TXT
    log.info(f"📥 Downloading {'Medical ' if settings.use_medical else ''}transcript JSON -> {json_path}")
    download_json(transcript_url, json_path, log)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if settings.use_medical:
        pretty = pretty_print_medical_transcript(data.get("results", {}))
    else:
        pretty = pretty_print_transcript(data.get("results", {}))

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(pretty)

    log.info(f"✅ Wrote {'Medical ' if settings.use_medical else ''}text transcript -> {txt_path}")


# ---------- CLI / Main ----------

def parse_args() -> Settings:
    """
    Parse CLI arguments into a Settings dataclass.
    """
    p = argparse.ArgumentParser(description="Record audio, S3 sync + Amazon Transcribe Medical (healthcare optimized with role labels and confidence).")
    
    # Core arguments with defaults
    p.add_argument("--bucket", default="my-voice2text-us-east1", help="S3 bucket name (default: my-voice2text-us-east1).")
    p.add_argument("--region", default="us-east-1", help="AWS region (default: us-east-1).")
    p.add_argument("--local_dir", default="./audio", help="Local audio directory to sync.")
    p.add_argument("--prefix", dest="s3_prefix", default="input/", help="S3 prefix for incoming audio (default: input/).")
    p.add_argument("--language", default="en-US", help='Language code (Medical only supports "en-US").')
    p.add_argument("--max_speakers", type=int, default=10, help="Max speakers for diarization (2-10, default 10).")
    p.add_argument("--channel_identification", action="store_true", help="Use channel identification instead of speaker labels.")
    p.add_argument("--output_dir", default="./output", help="Local folder to store transcripts.")
    p.add_argument("--log_file", default="transcribe_medical.log", help="Log file path (default: transcribe_medical.log).")
    
    # Medical-specific arguments
    p.add_argument("--no-medical", dest="use_medical", action="store_false", help="Use regular Transcribe instead of Medical.")
    p.add_argument("--specialty", choices=list(MEDICAL_SPECIALTIES.keys()), default="primarycare", 
                   help=f"Medical specialty (default: primarycare). Options: {', '.join(MEDICAL_SPECIALTIES.keys())}")

    # Recording argument
    p.add_argument("--record_duration", type=int, default=60, help="Duration in seconds to record audio from microphone before processing (0 to skip, default 60).")

    args = p.parse_args()

    # Validate medical settings
    if args.use_medical and args.language.lower() != "en-us":
        print("⚠️  Warning: Transcribe Medical only supports English (en-US). Setting language to en-US.")
        args.language = "en-US"

    return Settings(
        bucket=args.bucket,
        region=args.region,
        local_dir=args.local_dir,
        s3_prefix=args.s3_prefix,
        language=args.language,
        max_speakers=args.max_speakers,
        channel_identification=args.channel_identification,
        output_dir=args.output_dir,
        log_file=args.log_file,
        use_medical=args.use_medical,
        specialty=args.specialty,
        record_duration=args.record_duration,
    )


def main() -> int:
    """
    Program entry point. Returns a process exit code.
    """
    settings = parse_args()
    log = setup_logger(settings.log_file)

    log.info(f"🚑 Starting {'Medical' if settings.use_medical else 'Regular'} Transcription Pipeline")
    log.info(f"📋 Medical Specialty: {MEDICAL_SPECIALTIES[settings.specialty]}")
    log.debug(f"Effective settings: {settings}")

    # Optional: Record audio if duration > 0
    if settings.record_duration > 0:
        os.makedirs(settings.local_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(settings.local_dir, f"recording_{timestamp}.mp3")
        try:
            record_audio(settings.record_duration, filename, log=log)
        except Exception as e:
            log.error(f"❌ Audio recording failed: {e}", exc_info=True)
            return 5

    # Create clients
    try:
        s3, transcribe = create_clients(settings.region, settings.use_medical)
    except Exception as e:
        log.error(f"❌ Failed to create AWS clients: {e}", exc_info=True)
        return 2

    # Ensure bucket + sync local audio
    try:
        ensure_bucket(s3, settings.bucket, settings.region, log)
        sync_directory_to_s3(s3, settings, log)
    except (NoCredentialsError, ClientError, EndpointConnectionError, FileNotFoundError) as e:
        log.error(f"❌ Setup/sync error: {e}", exc_info=True)
        return 3

    # Collect audio keys to process
    try:
        audio_keys = list_audio_keys_in_prefix(s3, settings, log)
        if not audio_keys:
            log.info("❌ No audio files found in S3 after sync. Put audio in the local folder and re-run.")
            return 0
    except ClientError as e:
        log.error(f"❌ Error listing audio keys: {e}", exc_info=True)
        return 4

    # Process each audio object
    for key in audio_keys:
        log.info(f"🔬 Processing: s3://{settings.bucket}/{key}")
        try:
            process_audio_key(s3, transcribe, key, settings, log)
        except TimeoutError as e:
            log.error(f"⏰ Timeout for {key}: {e}", exc_info=True)
            continue
        except (ClientError, EndpointConnectionError) as e:
            log.error(f"❌ AWS error for {key}: {e}", exc_info=True)
            continue
        except requests.RequestException as e:
            log.error(f"❌ Network error while downloading transcript for {key}: {e}", exc_info=True)
            continue
        except Exception as e:
            log.error(f"❌ Unexpected error for {key}: {e}", exc_info=True)
            continue

    log.info("🏥 Medical Transcription Complete ✅")
    log.info(f"📁 Check your transcripts in: {settings.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
# ---------- End of file ----------