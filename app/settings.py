from pydantic import Field
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # AWS
    bucket: str = Field(default="my-voice2text-us-east1")
    region: str = Field(default="us-east-1")
    use_medical: bool = Field(default=True)
    specialty: str = Field(default="primarycare")
    language: str = Field(default="en-US")

    # Local paths
    local_audio_dir: str = Field(default="./audio")
    output_dir: str = Field(default="./output")

    # Other
    channel_identification: bool = Field(default=False)
    max_speakers: int = Field(default=10)

    class Config:
        env_file = ".env"

settings = Settings()
