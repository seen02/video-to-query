import argparse
import json
import sys
from typing import Any

from src.config import VLM_MODEL
from src.pipeline import run_pipeline as _run_pipeline
from src.stage3_db.models import get_engine, init_db_and_seed


def _print_step(step: str, payload: dict[str, Any]) -> None:
    """CLI용 단계별 콘솔 출력 (기존 main.py 출력 형식 유지)."""
    if step == "caption_start":
        if payload["mode"] == "custom_text":
            print("\n📝 [1단계] 사용자 지정 설명 텍스트 사용")
        else:
            print(f"\n🤖 [1단계] 영상 분석 시작 (모델: {VLM_MODEL}, 샘플링 전략: {payload['mode']})")
    elif step == "caption_done":
        caption_output = payload["caption"]
        if caption_output["mode"] != "custom_text":
            print(
                f"   ⏱️ 소요: {caption_output['elapsed_sec']}초 | "
                f"VLM 호출: {caption_output['vlm_calls']}회 | "
                f"프레임: {caption_output['frames_used']}장 | 메타: {caption_output['meta']}"
            )
            if caption_output.get("saved_images"):
                print("   🖼️ VLM 입력 이미지 저장:")
                for img_p in caption_output["saved_images"]:
                    print(f"      - {img_p}")
        print("-" * 72)
        print(caption_output["description"])
        print("-" * 72)
    elif step == "checklist_start":
        print("\n⚡ [2단계] Laya 2단계 계층형 체크리스트 판정 중...")
    elif step == "checklist_done":
        print(json.dumps(payload["checklist"]["normalized"], indent=2, ensure_ascii=False))
    elif step == "query_start":
        print(f"\n🔍 [3~4단계] 과실비율·법령 DB 동적 쿼리 실행 (관심대상: {payload['interest']})...")
    elif step == "query_done":
        query_result = payload["query"]
        print("\n[생성된 SQL 쿼리]")
        print(query_result["generated_sql"])
        print(f"\n[DB 조회 결과: 총 {len(query_result['matched_records'])}건 매칭 (Level {query_result['matched_level']})]")
        for idx, rec in enumerate(query_result["matched_records"], start=1):
            print(f"  {idx}. [{rec['chart_code']}] {rec['title']}")
            print(f"     ⚖️ 기본 과실비율: {rec['base_fault_ratio']}")
            print(f"     📜 법적 근거: {rec['legal_basis']}")
    elif step == "saved":
        print("\n💾 [실행 폴더 및 결과 파일 저장 완료]")
        print(f"  - 실행 폴더    : {payload['run_dir']}")
        print(f"  - 리포트 (.md) : {payload['saved_files']['md_path']}")
        print(f"  - 데이터 (.json): {payload['saved_files']['json_path']}")
        print("=" * 72)


def run_pipeline(
    video_path: str,
    mode: str = "storyboard",
    interest: str = "보험/과실비율",
    custom_description: str | None = None,
    db_url: str | None = None,
    output_root: str = "outputs/runs",
    event_sec: float | None = None,
):
    print("=" * 72)
    print("🚗 [video-to-query] 교통사고 영상 분석 · 체크리스트 판정 · 과실비율 DB 조회")
    print("=" * 72)

    engine = get_engine(db_url)
    init_db_and_seed(engine)
    print("✅ [0단계] PostgreSQL 교통사고 참조 DB (`traffic_accident_cases`) 준비 완료")

    result = _run_pipeline(
        video_path=video_path,
        mode=mode,
        interest=interest,
        custom_description=custom_description,
        event_sec=event_sec,
        output_root=output_root,
        engine=engine,
        use_db=True,
        on_step=_print_step,
    )
    return {k: result[k] for k in ("caption", "checklist", "query", "saved_files")}


def main():
    parser = argparse.ArgumentParser(
        description="video-to-query: 교통사고 영상 분석 기반 체크리스트 판정 및 과실비율 DB 조회"
    )
    parser.add_argument(
        "--video",
        type=str,
        default="data/eval_videos/01_highway_crash.webm",
        help="분석할 교통 동영상 파일 경로",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["whole", "chunked", "storyboard", "forensic"],
        default="storyboard",
        help="영상 샘플링 전략 (확정 기본값: storyboard — Top-2 피크 2x2 격자)",
    )
    parser.add_argument(
        "--interest",
        type=str,
        default="보험/과실비율",
        help="8번 관심 대상 필터 (예: 보험/과실비율, 형사처벌, 공익신고)",
    )
    parser.add_argument(
        "--description",
        type=str,
        default=None,
        help="VLM을 건너뛰고 테스트할 텍스트 설명 (선택)",
    )
    parser.add_argument(
        "--event-sec",
        type=float,
        default=None,
        help="storyboard 모드에서 자동 피크 탐지 대신 집중 분석할 사고 시점(초)을 수동 지정 (선택)",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="outputs/runs",
        help="실행별 결과 폴더가 생성될 상위 디렉터리 (기본값: outputs/runs)",
    )
    args = parser.parse_args()

    try:
        run_pipeline(
            video_path=args.video,
            mode=args.mode,
            interest=args.interest,
            custom_description=args.description,
            output_root=args.output_root,
            event_sec=args.event_sec,
        )
    except Exception as exc:
        print(f"\n❌ 실행 오류: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
