conda create -n aws-voice-to-text-env python=3.11  -y

conda activate aws-voice-to-text-env

pip install -r requirements.txt


aws configure

python transcribe_s3_sync.py \
  --bucket my-voice2text-us-east1 \
  --region us-east-1 \
  --local_dir ./audio \
  --max_speakers 2 \
  --output_dir ./output


uvicorn app.main:app --reload --port 8000
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
