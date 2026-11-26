FROM runpod/pytorch:1.5.1-cu1281-torch280-ubuntu2404

ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_IGNORE_INSTALLED=1 \
    DEBIAN_FRONTEND=noninteractive \
    TORCH_HOME=/opt/cache/torch \
    XDG_CACHE_HOME=/opt/cache \
    VT_WHISPER=/opt/models/whisper-large-v3 \
    VT_WAVLM=/opt/models/wavlm-base-plus-sv \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends rsync openssh-client git libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    runpod==1.7.13 \
    transformers==4.57.0 \
    tokenizers==0.22.2 \
    huggingface_hub==0.36.2 \
    hf-xet \
    safetensors==0.8.0rc0 \
    accelerate==1.12.0 \
    loguru==0.8.0 \
    "langcodes[data]==3.5.1" \
    einops==0.8.2 \
    librosa==0.11.0 \
    soundfile==0.13.1 \
    numpy==2.2.6 \
    scipy==1.18.1 \
    pydantic==2.12.5 \
    PyYAML==6.0.3 \
    torchdiffeq==0.2.5 \
    tqdm==4.70.1 \
    lingua-language-detector==2.2.0 \
    WeTextProcessing==1.3.0 \
    pynini==2.1.7 \
    jiwer==4.0.0 \
    pyloudnorm==0.2.0 \
    threadpoolctl

RUN git clone https://github.com/studio-dots-ai/dots.tts /opt/dots.tts \
    && cd /opt/dots.tts \
    && git checkout 4cf7d6b13f \
    && rm -rf .git

RUN python3 -c "from huggingface_hub import snapshot_download; \
    snapshot_download('openai/whisper-large-v3', local_dir='/opt/models/whisper-large-v3', allow_patterns=['*.json','*.txt','model.safetensors']); \
    snapshot_download('microsoft/wavlm-base-plus-sv', local_dir='/opt/models/wavlm-base-plus-sv', allow_patterns=['*.json','pytorch_model.bin','model.safetensors'])"

RUN python3 -c "import torch; torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True)"

RUN python3 -c "from tn.english.normalizer import Normalizer; Normalizer().normalize('test 123')" || true

WORKDIR /app
COPY handler.py /app/handler.py

CMD ["python3", "-u", "/app/handler.py"]
