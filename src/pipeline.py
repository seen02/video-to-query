"""CLI(main.py)와 웹(src/web/app.py)이 함께 쓰는 단일 영상 분석 파이프라인.

영상 -> [1단계] VLM 입력 이미지 + 상황 설명 -> [2단계] Laya 체크리스트 판정
-> [3~4단계] 과실비율 DB 조회(선택) -> [5단계] 실행 폴더에 리포트 저장
"""

from datetime import datetime
from pathlib import Path
import time
from typing import Any, Callable

from src.stage1_video.captioner import describe_video
from src.stage2_checklist.judge import ChecklistJudge
from src.stage3_db.query_builder import execute_checklist_query
from src.stage4_report.writer import save_pipeline_output

# on_step(step, payload): step은 "caption_start" / "caption_done" / "checklist_start" / "checklist_done"
#                         / "query_start" / "query_done" / "saved" 중 하나
StepCallback = Callable[[str, dict[str, Any]], None]

DB_SKIPPED_RESULT_SQL = "-- DB 조회 생략 (DB 미연결 또는 비활성화)"


def _noop(step: str, payload: dict[str, Any]) -> None:
    return None


def make_run_dir(video_path: str, label: str, output_root: str = "outputs/runs") -> Path:
    run_folder_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{Path(video_path).stem or 'video'}_{label}"
    run_dir = Path(output_root) / run_folder_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def run_pipeline(
    video_path: str,
    mode: str = "storyboard",
    interest: str = "보험/과실비율",
    custom_description: str | None = None,
    event_sec: float | None = None,
    output_root: str = "outputs/runs",
    run_dir: str | Path | None = None,
    judge: ChecklistJudge | None = None,
    engine=None,
    use_db: bool = True,
    on_step: StepCallback | None = None,
    vlm_provider: str = "ollama",
    vlm_model: str | None = None,
    vlm_api_key: str | None = None,
) -> dict[str, Any]:
    """단일 영상 분석을 수행하고 단계별 결과를 dict로 반환합니다.

    - judge: 미리 로드한 ChecklistJudge를 넘기면 재사용(웹 서버), 없으면 새로 로드(CLI)
    - engine/use_db: use_db=False이면 DB 조회를 건너뛰고 Laya 판정까지만 수행
    - on_step: 단계 시작·완료 시 호출되는 콜백(진행 상태 표시용)
    - vlm_provider/vlm_model/vlm_api_key: 1단계 VLM 선택 (기본: ollama + 환경변수 VLM_MODEL)
    """
    notify = on_step or _noop
    label = mode if not custom_description else "custom_text"
    run_path = Path(run_dir) if run_dir else make_run_dir(video_path, label, output_root)
    run_path.mkdir(parents=True, exist_ok=True)

    # [1단계] 영상 -> VLM 입력 이미지 -> 상황 설명
    notify("caption_start", {"mode": label})
    if custom_description:
        caption_output: dict[str, Any] = {
            "mode": "custom_text",
            "description": custom_description,
            "elapsed_sec": 0.0,
            "vlm_calls": 0,
            "frames_used": 0,
            "saved_images": [],
            "meta": {},
        }
    else:
        caption_output = describe_video(
            video_path=video_path,
            mode=mode,
            save_debug_dir=str(run_path),
            event_sec=event_sec,
            provider=vlm_provider,
            api_key=vlm_api_key,
            **({"model_name": vlm_model} if vlm_model else {}),
        )
    notify("caption_done", {"caption": caption_output})

    # [2단계] Laya 체크리스트 판정
    notify("checklist_start", {})
    t0 = time.perf_counter()
    active_judge = judge or ChecklistJudge(preload=True)
    checklist_output = active_judge.evaluate(caption_output["description"])
    checklist_output["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    notify("checklist_done", {"checklist": checklist_output})

    # [3~4단계] 과실비율·법령 DB 조회 (선택)
    if use_db:
        notify("query_start", {"interest": interest})
        query_result = execute_checklist_query(
            checklist_output=checklist_output,
            interest=interest,
            engine=engine,
        )
        query_result["skipped"] = False
    else:
        query_result = {
            "interest_filter": interest,
            "matched_level": None,
            "generated_sql": DB_SKIPPED_RESULT_SQL,
            "matched_records": [],
            "skipped": True,
        }
    notify("query_done", {"query": query_result})

    # [5단계] 리포트 저장
    saved_files = save_pipeline_output(
        video_path=video_path,
        caption_output=caption_output,
        checklist_output=checklist_output,
        query_result=query_result,
        run_dir=str(run_path),
    )
    notify("saved", {"run_dir": str(run_path.resolve()), "saved_files": saved_files})

    return {
        "run_dir": str(run_path.resolve()),
        "caption": caption_output,
        "checklist": checklist_output,
        "query": query_result,
        "saved_files": saved_files,
    }
