"""video-to-query 웹 서버 (FastAPI).

실행: uvicorn src.web.app:app --host 127.0.0.1 --port 8000

- 서버 시작 시 Laya 체크리스트 모델과 DB를 1회만 준비합니다(백그라운드).
- 분석 요청은 큐에 넣고 워커 1개가 순서대로 처리합니다.
  (하나의 Ollama/GPU에 동시 요청이 몰리지 않도록 하기 위함)
- 브라우저는 POST /api/analyze 로 job_id를 받은 뒤 GET /api/jobs/{id} 를 폴링합니다.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
import os
from pathlib import Path
import queue
import re
import threading
import time
import traceback
from typing import Any
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import httpx

from src.config import (
    LAYA_CONFIDENCE_THRESHOLD,
    OLLAMA_BASE_URL,
    VLM_API_PROVIDERS,
    VLM_MODEL,
    get_provider_api_key,
)
from src.pipeline import make_run_dir, run_pipeline
from src.stage2_checklist.judge import STAGE1_QUESTIONS

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_DIR = ROOT / "data" / "eval_videos"
UPLOAD_DIR = ROOT / "data" / "web_uploads"
RUNS_DIR = ROOT / "outputs" / "web_runs"

ALLOWED_EXT = {".mp4", ".webm", ".mov", ".avi", ".mkv", ".mpg", ".mpeg"}
MAX_UPLOAD_MB = int(os.getenv("WEB_MAX_UPLOAD_MB", "300"))
# auto: 서버 시작 시 DB 연결을 시도해 되면 사용 / true: 필수 / false: 사용 안 함(Laya 판정까지만)
WEB_ENABLE_DB = os.getenv("WEB_ENABLE_DB", "auto").strip().lower()
WEB_MODES = ["storyboard", "forensic", "whole", "chunked"]
STEP_ORDER = ["video", "caption", "checklist", "query", "saved"]
VLM_KINDS = {"onprem", "api"}


def _api_vlm_enabled() -> bool:
    """WEB_VLM_API_ENABLED=false 이면 클라우드 API VLM을 막습니다(공용 배포 시 외부 API 사용 차단)."""
    return os.getenv("WEB_VLM_API_ENABLED", "true").strip().lower() not in ("false", "0", "no", "off")


def _allowed_onprem_models() -> list[str]:
    """WEB_ONPREM_MODELS(쉼표 구분)가 있으면 그 모델만 허용합니다(공용 GPU 서버에 다른 모델을 올리지 않도록)."""
    return [m.strip() for m in os.getenv("WEB_ONPREM_MODELS", "").split(",") if m.strip()]
MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,100}$")


class AppState:
    def __init__(self) -> None:
        self.judge = None
        self.judge_status = "loading"  # loading / ready / error
        self.judge_error: str | None = None
        self.judge_ready = threading.Event()
        self.engine = None
        self.db_status = "checking"  # checking / ready / disabled / error
        self.db_error: str | None = None
        self.jobs: dict[str, dict[str, Any]] = {}
        self.jobs_lock = threading.Lock()
        self.job_queue: "queue.Queue[str]" = queue.Queue()
        # 화면에서 입력한 API 키는 job(조회 API로 노출됨)에 넣지 않고 따로 보관 후 사용 즉시 삭제
        self.job_secrets: dict[str, str] = {}


state = AppState()


# ---------------------------------------------------------------------------
# 서버 시작 시 1회 준비: Laya 로드 + DB 초기화
# ---------------------------------------------------------------------------
def _load_judge() -> None:
    try:
        from src.stage2_checklist.judge import ChecklistJudge

        state.judge = ChecklistJudge(preload=True)
        state.judge_status = "ready"
    except Exception as exc:  # pragma: no cover - 환경 의존
        state.judge_status = "error"
        state.judge_error = f"{type(exc).__name__}: {exc}"
    finally:
        state.judge_ready.set()


def _prepare_db() -> None:
    if WEB_ENABLE_DB in ("false", "0", "no", "off"):
        state.db_status = "disabled"
        return
    try:
        from src.stage3_db.models import get_engine, init_db_and_seed

        engine = get_engine()
        init_db_and_seed(engine)
        state.engine = engine
        state.db_status = "ready"
    except Exception as exc:
        state.db_error = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
        state.db_status = "error" if WEB_ENABLE_DB in ("true", "1", "yes", "on") else "disabled"


# ---------------------------------------------------------------------------
# 작업 큐 워커 (1개)
# ---------------------------------------------------------------------------
def _new_job(video_path: Path, video_url: str | None, source_name: str, params: dict[str, Any]) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id,
        "status": "queued",  # queued / running / done / error
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_name": source_name,
        "video_path": str(video_path),
        "video_url": video_url,
        "params": params,
        "steps": {s: {"status": "pending"} for s in STEP_ORDER},
        "result": None,
        "error": None,
    }
    job["steps"]["video"] = {"status": "done"}
    with state.jobs_lock:
        state.jobs[job_id] = job
    return job


def _set_step(job: dict[str, Any], step: str, status: str, **extra: Any) -> None:
    with state.jobs_lock:
        job["steps"][step] = {"status": status, **extra}


def _run_job(job: dict[str, Any]) -> None:
    params = job["params"]
    job["status"] = "running"
    job["started_at"] = time.time()

    state.judge_ready.wait()
    if state.judge is None:
        raise RuntimeError(f"Laya 모델을 불러오지 못했습니다: {state.judge_error}")

    use_db = state.db_status == "ready"
    run_dir = make_run_dir(job["video_path"], params["mode"] if not params.get("description") else "custom_text", str(RUNS_DIR))
    job["run_dir"] = str(run_dir)

    def on_step(step: str, payload: dict[str, Any]) -> None:
        if step == "caption_start":
            _set_step(job, "caption", "running")
        elif step == "caption_done":
            _set_step(job, "caption", "done", elapsed_sec=payload["caption"].get("elapsed_sec"))
        elif step == "checklist_start":
            _set_step(job, "checklist", "running")
        elif step == "checklist_done":
            _set_step(job, "checklist", "done", elapsed_sec=payload["checklist"].get("elapsed_sec"))
        elif step == "query_start":
            _set_step(job, "query", "running")
        elif step == "query_done":
            _set_step(job, "query", "skipped" if payload["query"].get("skipped") else "done")
        elif step == "saved":
            _set_step(job, "saved", "done")

    result = run_pipeline(
        video_path=job["video_path"],
        mode=params["mode"],
        interest=params["interest"],
        custom_description=params.get("description") or None,
        event_sec=params.get("event_sec"),
        run_dir=run_dir,
        judge=state.judge,
        engine=state.engine,
        use_db=use_db,
        on_step=on_step,
        vlm_provider=params["vlm"]["provider"],
        vlm_model=params["vlm"]["model"],
        vlm_api_key=state.job_secrets.pop(job["id"], None),
    )
    job["result"] = _shape_result(result, run_dir)
    job["status"] = "done"
    job["elapsed_sec"] = round(time.time() - job["started_at"], 2)


def _collect_run_images(run_dir: str | None) -> list[dict[str, str]]:
    """실행 폴더에 저장된 VLM 입력 이미지(jpg) 목록. 폴더가 없으면 빈 리스트."""
    if not run_dir or not Path(run_dir).is_dir():
        return []
    return [
        {"name": f.stem, "url": f"/runs/{Path(run_dir).name}/{f.name}"}
        for f in sorted(Path(run_dir).glob("*.jpg"))
    ]


def _worker() -> None:
    while True:
        job_id = state.job_queue.get()
        job = state.jobs.get(job_id)
        if job is None:
            continue
        try:
            _run_job(job)
        except Exception as exc:
            job["status"] = "error"
            job["error"] = f"{type(exc).__name__}: {exc}"
            job["traceback"] = traceback.format_exc(limit=6)
            # VLM 호출이 실패해도 이미 만들어 둔 입력 이미지는 화면에 보여줄 수 있도록 기록
            job["partial_images"] = _collect_run_images(job.get("run_dir"))
            for step, info in job["steps"].items():
                if info["status"] == "running":
                    job["steps"][step] = {"status": "error"}
        finally:
            state.job_secrets.pop(job_id, None)
            state.job_queue.task_done()


# ---------------------------------------------------------------------------
# 결과를 화면용 구조로 정리
# ---------------------------------------------------------------------------
SECTION_RE = re.compile(
    r"^\s*\**\s*([1-6])[).]\s*\**\s*([A-Za-z &]+?)\s*\**\s*:\s*\**\s*(.*)$"
)


def _parse_description(text: str) -> list[dict[str, str]]:
    """VLM 6줄 설명을 [{no, label, text}] 로 분리합니다. 형식이 깨지면 빈 리스트."""
    sections: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in text.splitlines():
        m = SECTION_RE.match(line)
        if m:
            current = {"no": m.group(1), "label": m.group(2).strip(), "text": m.group(3).strip().strip("*").strip()}
            sections.append(current)
        elif current is not None and line.strip():
            current["text"] = (current["text"] + " " + line.strip()).strip()
    return sections


def _shape_checklist(checklist: dict[str, Any]) -> list[dict[str, Any]]:
    norm = checklist.get("normalized", {})
    conf = checklist.get("confidences", {})
    raw1 = (checklist.get("raw", {}).get("stage1", {}) or {}).get("answers", {}) or {}
    raw2 = ((checklist.get("raw", {}).get("stage2", {}) or {}).get("answers", {})) or {}

    items: list[dict[str, Any]] = []
    for key in STAGE1_QUESTIONS:
        raw = raw1.get(key) if isinstance(raw1.get(key), dict) else {}
        items.append(
            {
                "key": key,
                "stage": 1,
                "choice": norm.get(key),
                "confidence": conf.get(key),
                "probabilities": raw.get("probabilities") or {},
            }
        )
    rd = raw2.get("road_detail") if isinstance(raw2.get("road_detail"), dict) else {}
    items.append(
        {
            "key": "road_detail",
            "stage": 2,
            "choice": norm.get("road_detail"),
            "confidence": conf.get("road_detail"),
            "probabilities": rd.get("probabilities") or {},
        }
    )
    return items


def _to_url(path_str: str, run_dir: Path) -> str:
    return f"/runs/{run_dir.name}/{Path(path_str).name}"


def _shape_result(result: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    caption = result["caption"]
    checklist = result["checklist"]
    query = result["query"]
    norm = checklist.get("normalized", {})
    conf = checklist.get("confidences", {})
    return {
        "run_folder": run_dir.name,
        "caption": {
            "mode": caption.get("mode"),
            "description": caption.get("description", ""),
            "sections": _parse_description(caption.get("description", "")),
            "elapsed_sec": caption.get("elapsed_sec"),
            "vlm_calls": caption.get("vlm_calls"),
            "frames_used": caption.get("frames_used"),
            "meta": caption.get("meta", {}),
            "usage": caption.get("usage"),
            "images": [
                {"name": Path(p).stem, "url": _to_url(p, run_dir)} for p in caption.get("saved_images", [])
            ],
        },
        "checklist": {
            "elapsed_sec": checklist.get("elapsed_sec"),
            "items": _shape_checklist(checklist),
            "has_accident_scene": norm.get("has_accident_scene"),
            "has_accident_scene_prob": conf.get("has_accident_scene_prob"),
            "explicit_normal_guard": norm.get("explicit_normal_guard"),
        },
        "query": {
            "skipped": query.get("skipped", False),
            "matched_level": query.get("matched_level"),
            "generated_sql": query.get("generated_sql"),
            "records": query.get("matched_records", []),
        },
        "report_url": f"/runs/{run_dir.name}/report.md",
        "json_url": f"/runs/{run_dir.name}/result.json",
    }


# ---------------------------------------------------------------------------
# FastAPI 앱
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=_load_judge, name="laya-loader", daemon=True).start()
    threading.Thread(target=_prepare_db, name="db-prepare", daemon=True).start()
    threading.Thread(target=_worker, name="pipeline-worker", daemon=True).start()
    yield


app = FastAPI(title="video-to-query", lifespan=lifespan)


@app.middleware("http")
async def no_cache_ui(request, call_next):
    """화면(index.html, /static)은 매번 서버에 변경 여부를 확인하게 해 새로고침만으로 최신 코드가 반영되도록 합니다.
    (Cache-Control이 없으면 브라우저가 휴리스틱 캐시로 예전 app.js를 계속 씀)"""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response
RUNS_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/runs", StaticFiles(directory=RUNS_DIR), name="runs")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/samples", StaticFiles(directory=SAMPLE_DIR), name="samples")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def _check_ollama() -> dict[str, Any]:
    base = OLLAMA_BASE_URL.rstrip("/")
    api_root = base[:-3] if base.endswith("/v1") else base
    try:
        r = httpx.get(f"{api_root}/api/tags", timeout=3.0)
        r.raise_for_status()
        names = [m.get("name") for m in r.json().get("models", [])]
        return {"reachable": True, "model_available": VLM_MODEL in names}
    except Exception as exc:
        return {"reachable": False, "model_available": False, "error": type(exc).__name__}


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "vlm_model": VLM_MODEL,
        "vlm_api_enabled": _api_vlm_enabled(),
        "vlm_api_keys": {p: _api_vlm_enabled() and bool(get_provider_api_key(p)) for p in VLM_API_PROVIDERS},
        "onprem_models": _allowed_onprem_models(),
        "laya_threshold": LAYA_CONFIDENCE_THRESHOLD,
        "ollama": _check_ollama(),
        "laya": {"status": state.judge_status, "error": state.judge_error},
        "db": {"status": state.db_status, "error": state.db_error},
        "queue_size": state.job_queue.qsize(),
        "modes": WEB_MODES,
    }


@app.get("/api/samples")
def samples() -> list[dict[str, str]]:
    if not SAMPLE_DIR.exists():
        return []
    return [
        {"name": p.name, "url": f"/samples/{p.name}"}
        for p in sorted(SAMPLE_DIR.iterdir())
        if p.suffix.lower() in ALLOWED_EXT
    ]


def _validate_vlm(
    kind: str, provider: str | None, model: str | None, api_key: str | None
) -> tuple[dict[str, Any], str | None]:
    """화면에서 고른 VLM 설정을 검증합니다. 반환: (job에 기록할 설정, API 키)"""
    kind = (kind or "onprem").strip()
    if kind not in VLM_KINDS:
        raise HTTPException(400, f"지원하지 않는 VLM 종류입니다: {kind}")
    model = (model or "").strip()
    if model and not MODEL_ID_RE.match(model):
        raise HTTPException(400, f"모델 ID 형식이 올바르지 않습니다: {model}")
    if kind == "onprem":
        model = model or VLM_MODEL
        allowed = _allowed_onprem_models()
        if allowed and model not in allowed:
            raise HTTPException(400, f"이 서버에서 사용할 수 있는 모델이 아닙니다: {model} (허용: {', '.join(allowed)})")
        return {"kind": "onprem", "provider": "ollama", "model": model}, None

    if not _api_vlm_enabled():
        raise HTTPException(400, "이 서버에서는 외부 API VLM을 사용하지 않습니다. 온프레미스 모델을 선택해 주세요.")

    provider = (provider or "").strip()
    if provider not in VLM_API_PROVIDERS:
        raise HTTPException(400, f"아직 연동되지 않은 API 제공자입니다: {provider or '(없음)'}")
    if not model:
        raise HTTPException(400, "API 모델을 선택하거나 입력해 주세요.")
    api_key = (api_key or "").strip() or None
    if not api_key and not get_provider_api_key(provider):
        envs = ", ".join(VLM_API_PROVIDERS[provider]["key_envs"])
        raise HTTPException(400, f"{provider} API 키가 없습니다. 화면에 키를 입력하거나 서버 환경변수({envs})를 설정해 주세요.")
    return {"kind": "api", "provider": provider, "model": model, "key_source": "form" if api_key else "env"}, api_key


@app.post("/api/analyze")
async def analyze(
    file: UploadFile | None = File(None),
    sample: str | None = Form(None),
    mode: str = Form("storyboard"),
    interest: str = Form("보험/과실비율"),
    event_sec: float | None = Form(None),
    description: str | None = Form(None),
    vlm_kind: str = Form("onprem"),
    vlm_provider: str | None = Form(None),
    vlm_model: str | None = Form(None),
    vlm_api_key: str | None = Form(None),
) -> dict[str, Any]:
    if mode not in WEB_MODES:
        raise HTTPException(400, f"지원하지 않는 모드입니다: {mode}")
    vlm, api_key = _validate_vlm(vlm_kind, vlm_provider, vlm_model, vlm_api_key)

    if file is not None and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(400, f"지원하지 않는 영상 형식입니다: {ext}")
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(file.filename).stem)[:60] or "video"
        dest = UPLOAD_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}_{safe_stem}{ext}"
        size = 0
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"영상은 {MAX_UPLOAD_MB}MB 이하만 업로드할 수 있습니다.")
                out.write(chunk)
        video_path, video_url, source_name = dest, f"/uploads/{dest.name}", file.filename
    elif sample:
        candidate = (SAMPLE_DIR / sample).resolve()
        if candidate.parent != SAMPLE_DIR.resolve() or not candidate.is_file():
            raise HTTPException(400, "샘플 영상을 찾을 수 없습니다.")
        video_path, video_url, source_name = candidate, f"/samples/{candidate.name}", candidate.name
    else:
        raise HTTPException(400, "영상 파일을 업로드하거나 샘플 영상을 선택해 주세요.")

    params = {
        "mode": mode,
        "interest": interest,
        "event_sec": event_sec,
        "description": (description or "").strip() or None,
        "vlm": vlm,
    }
    job = _new_job(video_path, video_url, source_name, params)
    if api_key:
        state.job_secrets[job["id"]] = api_key
    state.job_queue.put(job["id"])
    return {"job_id": job["id"], "queue_position": state.job_queue.qsize()}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "작업을 찾을 수 없습니다.")
    with state.jobs_lock:
        return {k: v for k, v in job.items() if k != "traceback"}


@app.get("/api/jobs")
def list_jobs() -> list[dict[str, Any]]:
    with state.jobs_lock:
        jobs = sorted(state.jobs.values(), key=lambda j: j["created_at"], reverse=True)
        return [
            {"id": j["id"], "status": j["status"], "source_name": j["source_name"], "created_at": j["created_at"]}
            for j in jobs[:30]
        ]
