import os, re, uuid, json, time
from typing import Dict, List, Tuple, Optional
import boto3
import requests
from botocore.exceptions import ClientError
from pydub import AudioSegment
from botocore.config import Config
from boto3.s3.transfer import TransferConfig as S3TransferConfig
from .settings import settings

AUDIO_EXTS = {".mp3", ".mp4", ".m4a", ".wav", ".flac", ".ogg", ".amr", ".webm", ".wma"}

MEDICAL_SPECIALTIES = {
    "primarycare": "PRIMARYCARE",
    "cardiology": "CARDIOLOGY",
    "neurology": "NEUROLOGY",
    "oncology": "ONCOLOGY",
    "radiology": "RADIOLOGY",
    "urology": "UROLOGY",
}

# ---------- AWS clients ----------

def aws_clients():
    """
    Create accelerated S3 client (if bucket acceleration is enabled)
    and a Transcribe client in the same region.
    """
    cfg = Config(
        region_name=settings.region,
        max_pool_connections=64,
        retries={"max_attempts": 5, "mode": "standard"},
        s3={"use_accelerate_endpoint": True},  # works even if accel is off (SDK falls back)
    )
    session = boto3.Session(region_name=settings.region)
    s3 = session.client("s3", config=cfg)
    transcribe = session.client("transcribe", config=cfg)
    return s3, transcribe

S3_TRANSFER_CFG = S3TransferConfig(
    multipart_threshold=8 * 1024 * 1024,  # 8 MB
    multipart_chunksize=8 * 1024 * 1024,
    max_concurrency=16,
    use_threads=True,
)

# ---------- Helpers ----------

def sanitize_job_name(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z._-]", "_", name)

def ensure_bucket(s3, bucket: str, region: str):
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        if region == "us-east-1":
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
        s3.get_waiter("bucket_exists").wait(Bucket=bucket)

def upload_file_to_s3(s3, local_path: str, bucket: str, key: str):
    s3.upload_file(local_path, bucket, key, Config=S3_TRANSFER_CFG)
    return f"s3://{bucket}/{key}"

# ---------- Convert to MP3 ----------

def to_mp3(src_path: str, dest_dir: str) -> str:
    base = os.path.splitext(os.path.basename(src_path))[0]
    mp3_path = os.path.join(dest_dir, f"{base}.mp3")
    os.makedirs(dest_dir, exist_ok=True)
    audio = AudioSegment.from_file(src_path)
    audio.export(mp3_path, format="mp3", bitrate="128k")
    return mp3_path

# ---------- Transcribe ----------

def start_job(transcribe, media_s3_uri: str, safe_base: str) -> Tuple[str, str]:
    if settings.use_medical:
        job_name = f"vt_med_{safe_base}_{uuid.uuid4().hex[:8]}"
        args = {
            "MedicalTranscriptionJobName": job_name,
            "LanguageCode": "en-US",
            "Media": {"MediaFileUri": media_s3_uri},
            "OutputBucketName": settings.bucket,
            "OutputKey": f"transcripts/{safe_base}/medical/",
            "Settings": {
                "ShowSpeakerLabels": not settings.channel_identification,
                "ChannelIdentification": settings.channel_identification,
                "MaxSpeakerLabels": max(2, settings.max_speakers),
                "ShowAlternatives": True,
                "MaxAlternatives": 2,
            },
            "Specialty": MEDICAL_SPECIALTIES[settings.specialty],
            "Type": "CONVERSATION",
        }
        transcribe.start_medical_transcription_job(**args)
        return job_name, "medical"
    else:
        job_name = f"vt_std_{safe_base}_{uuid.uuid4().hex[:8]}"
        args = {
            "TranscriptionJobName": job_name,
            "Media": {"MediaFileUri": media_s3_uri},
            "Settings": {
                "ShowSpeakerLabels": not settings.channel_identification,
                "ChannelIdentification": settings.channel_identification,
                "MaxSpeakerLabels": max(2, settings.max_speakers),
            },
        }
        if settings.language and settings.language.lower() != "auto":
            args["LanguageCode"] = settings.language
        else:
            args["IdentifyLanguage"] = True
        transcribe.start_transcription_job(**args)
        return job_name, "transcribe"

def wait_for_job(transcribe, job_name: str, service: str, poll_sec: int = 10, timeout_min: int = 180) -> dict:
    deadline = time.time() + timeout_min * 60
    while time.time() < deadline:
        if service == "medical":
            resp = transcribe.get_medical_transcription_job(MedicalTranscriptionJobName=job_name)
            job = resp["MedicalTranscriptionJob"]
        else:
            resp = transcribe.get_transcription_job(TranscriptionJobName=job_name)
            job = resp["TranscriptionJob"]
        status = job["TranscriptionJobStatus"]
        if status in ("COMPLETED", "FAILED"):
            return job
        time.sleep(poll_sec)
    raise TimeoutError(f"Job timed out: {job_name}")

# ---------- Download transcript ----------

def download_transcript(s3, url: str, dest_path: str):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if url.startswith("s3://"):
        bucket, key = url[5:].split("/", 1)
        obj = s3.get_object(Bucket=bucket, Key=key)
        body = obj["Body"].read()
    elif "amazonaws.com" in url:
        from urllib.parse import urlparse
        parsed = urlparse(url)
        parts = parsed.path.lstrip("/").split("/", 1)
        bucket, key = parts[0], parts[1]
        obj = s3.get_object(Bucket=bucket, Key=key)
        body = obj["Body"].read()
    else:
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        body = r.content
    with open(dest_path, "wb") as f:
        f.write(body)

# ---------- Formatting ----------

def build_speaker_map(speaker_labels: dict) -> Dict[str, str]:
    ts_to_spk: Dict[str, str] = {}
    for seg in speaker_labels.get("segments", []):
        spk = seg.get("speaker_label")
        for item in seg.get("items", []):
            start = item.get("start_time")
            if start:
                ts_to_spk[start] = spk
    return ts_to_spk

def doc_confidence(results: dict) -> float:
    items = results.get("items", [])
    vals: List[float] = []
    for it in items:
        if it.get("type") == "pronunciation":
            alt = it.get("alternatives", [{}])[0]
            c = alt.get("confidence")
            if c is not None:
                try:
                    vals.append(float(c))
                except (TypeError, ValueError):
                    pass
    return sum(vals)/len(vals) if vals else 1.0

def pretty_turns(results: dict) -> List[dict]:
    items = results.get("items", [])
    speaker_labels = results.get("speaker_labels")
    transcripts = results.get("transcripts", [])

    if not speaker_labels:
        text = transcripts[0]["transcript"] if transcripts else ""
        return [{"speaker": "Speaker 1", "words": [{"text": w} for w in text.split()], "text": text}]

    ts_to_spk = build_speaker_map(speaker_labels)
    spk_index: Dict[str, int] = {}

    def spk_name(lbl: Optional[str]) -> Optional[str]:
        if lbl is None: return None
        if lbl not in spk_index:
            spk_index[lbl] = len(spk_index) + 1
        return f"Speaker {spk_index[lbl]}"

    turns: List[dict] = []
    current_speaker: Optional[str] = None
    current_words: List[dict] = []

    def flush():
        nonlocal current_speaker, current_words
        if current_speaker and current_words:
            text = " ".join(w["text"] for w in current_words)
            turns.append({"speaker": current_speaker, "words": current_words, "text": text})
            current_words = []

    for it in items:
        typ = it.get("type")
        if typ == "pronunciation":
            alt = it["alternatives"][0]
            word = alt["content"]
            start_time = it.get("start_time")
            spk = spk_name(ts_to_spk.get(start_time)) or current_speaker or "Speaker 1"
            if spk != current_speaker:
                flush()
                current_speaker = spk
            current_words.append({"text": word})
        elif typ == "punctuation":
            punct = it["alternatives"][0]["content"]
            if current_words:
                current_words[-1]["text"] = current_words[-1]["text"] + punct
            else:
                current_words.append({"text": punct})
    flush()
    return turns

def write_txt(turns: List[dict], out_path: str, doc_conf: float):
    lines: List[str] = []
    lines.append(f"Document confidence: {doc_conf:.4f} ({doc_conf*100:.1f}%)\n")
    for t in turns:
        lines.append(f"{t['speaker']}: {' '.join(w['text'] for w in t['words'])}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# ---------- Orchestration ----------

def transcribe_uploaded(local_path: str) -> Tuple[str, str, str, List[dict], float]:
    s3, transcribe = aws_clients()
    ensure_bucket(s3, settings.bucket, settings.region)

    mp3_path = to_mp3(local_path, settings.local_audio_dir)
    base = os.path.basename(mp3_path)
    safe_base = sanitize_job_name(os.path.splitext(base)[0])
    key = f"input/{base}"
    media_uri = upload_file_to_s3(s3, mp3_path, settings.bucket, key)

    job_name, service = start_job(transcribe, media_uri, safe_base)
    job = wait_for_job(transcribe, job_name, service)
    if job.get("TranscriptionJobStatus") == "FAILED":
        raise RuntimeError(job.get("FailureReason", "Unknown failure"))

    transcript_url = job["Transcript"]["TranscriptFileUri"]

    json_path = os.path.join(settings.output_dir, f"{safe_base}_{service}.json")
    txt_path = os.path.join(settings.output_dir, f"{safe_base}_{service}.txt")

    download_transcript(s3, transcript_url, json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", {})
    turns = pretty_turns(results)
    conf = doc_confidence(results)
    write_txt(turns, txt_path, doc_conf=conf)

    return job_name, service, txt_path, turns, conf
