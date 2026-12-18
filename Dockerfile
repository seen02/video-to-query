# video-to-query 웹 서버 이미지 (FastAPI + Laya CPU)
# - VLM(Ollama 또는 클라우드 API)은 이미지에 포함하지 않고 외부에 연결합니다.
# - Laya 체크리스트 모델은 CPU 전용 PyTorch로 실행합니다(GPU 불필요).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/app/.cache/huggingface

# OpenCV(headless)가 쓰는 최소 시스템 라이브러리
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) CPU 전용 PyTorch 먼저 설치 (기본 리눅스 휠은 CUDA 포함이라 수 GB)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

# 2) 나머지 의존성: 화면 없는 서버용으로 opencv-python -> opencv-python-headless, 테스트 도구 제외
COPY requirements.txt .
RUN sed -e 's/^opencv-python\b/opencv-python-headless/' -e '/^pytest/d' requirements.txt > /tmp/req.txt \
    && pip install -r /tmp/req.txt

# 3) 앱 코드와 샘플 영상
COPY main.py benchmark.py ./
COPY src ./src
COPY data ./data

# root가 아닌 사용자로 실행. 업로드·결과·모델 캐시 폴더는 볼륨으로 유지
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data/web_uploads /app/outputs/web_runs "$HF_HOME" \
    && chown -R app:app /app/data/web_uploads /app/outputs /home/app/.cache
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

CMD ["uvicorn", "src.web.app:app", "--host", "0.0.0.0", "--port", "8000"]
