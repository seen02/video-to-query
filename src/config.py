import os
from dotenv import load_dotenv

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://admin:admin@localhost:5432/video_query_db",
)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
VLM_MODEL = os.getenv("VLM_MODEL", "qwen2.5vl:3b")
VLM_TEMPERATURE = float(os.getenv("VLM_TEMPERATURE", "0.0"))
_vlm_seed_raw = os.getenv("VLM_SEED", "42").strip()
VLM_SEED: int | None = int(_vlm_seed_raw) if _vlm_seed_raw else None
MAX_VIDEO_FRAMES = int(os.getenv("MAX_VIDEO_FRAMES", "3"))

# 클라우드 VLM API (OpenAI 호환 엔드포인트). 키는 웹 화면에서 직접 넣거나 아래 환경변수로 설정
# provider -> (base_url, API 키 환경변수 후보)
VLM_API_PROVIDERS: dict[str, dict] = {
    "gemini": {
        "base_url": os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
        "key_envs": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    },
    "openai": {
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "key_envs": ("OPENAI_API_KEY",),
    },
}


def get_provider_api_key(provider: str) -> str | None:
    """서버 환경변수에 설정된 provider API 키를 반환합니다(없으면 None)."""
    spec = VLM_API_PROVIDERS.get(provider)
    if not spec:
        return None
    for name in spec["key_envs"]:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return None

# VLM 입력 해상도 (노트북 4GB 기본값: 384x216 / 448x252, 데스크탑 12GB 권장: 512x288 / 768x432)
FRAME_WIDTH = int(os.getenv("FRAME_WIDTH", "384"))
FRAME_HEIGHT = int(os.getenv("FRAME_HEIGHT", "216"))
STORYBOARD_WIDTH = int(os.getenv("STORYBOARD_WIDTH", "448"))
STORYBOARD_HEIGHT = int(os.getenv("STORYBOARD_HEIGHT", "252"))

LAYA_MODEL_ID = os.getenv("LAYA_MODEL_ID", "convaiinnovations/laya")
LAYA_REVISION = os.getenv("LAYA_REVISION", "ad9acb9735027bc4eabc1dfb2a15d58bfec0c772")
LAYA_DEVICE = os.getenv("LAYA_DEVICE", "cpu")
LAYA_CONFIDENCE_THRESHOLD = float(os.getenv("LAYA_CONFIDENCE_THRESHOLD", "0.55"))
