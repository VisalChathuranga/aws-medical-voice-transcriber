from pydantic import Field
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # AWS
    bucket: str = Field(default="my-voice2text-us-east1")
    region: str = Field(default="us-east-1")

    # Choose engine in UI or via env
    use_medical: bool = Field(default=True)          # True = Transcribe Medical, False = standard Transcribe
    specialty: str = Field(default="primarycare")    # primarycare|cardiology|neurology|oncology|radiology|urology
    language: str = Field(default="en-US")           # If known, keep fixed to skip IdentifyLanguage

    # S3 acceleration & upload tuning
    s3_accelerate: bool = Field(default=True)        # use accelerate endpoint for uploads
    s3_enable_accelerate_if_needed: bool = Field(default=True)  # one-time toggle at runtime if not enabled
    s3_max_concurrency: int = Field(default=16)      # threads for multipart upload
    s3_multipart_threshold_mb: int = Field(default=8)
    s3_multipart_chunksize_mb: int = Field(default=8)

    # Local paths
    local_audio_dir: str = Field(default="./audio")
    output_dir: str = Field(default="./output")

    # Diarization / channels
    channel_identification: bool = Field(default=False)
    max_speakers: int = Field(default=10)

    # Audio optimization (smaller uploads → faster)
    force_reencode: bool = Field(default=True)       # always re-encode to target for predictable size
    target_sample_rate: int = Field(default=16000)   # 16 kHz is ideal for speech
    target_channels: int = Field(default=1)          # mono
    target_bitrate: str = Field(default="64k")       # MP3 CBR ~64 kbps

    class Config:
        env_file = ".env"

settings = Settings()
