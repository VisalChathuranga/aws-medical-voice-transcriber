from pydantic import BaseModel
from typing import List

class TranscriptWord(BaseModel):
    text: str

class TranscriptTurn(BaseModel):
    speaker: str
    words: List[TranscriptWord]
    text: str

class TranscribeResponse(BaseModel):
    job_name: str
    service: str
    transcript_txt_path: str
    download_url: str
    document_confidence: float
    turns: List[TranscriptTurn]
