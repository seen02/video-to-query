from datetime import datetime
import json
from pathlib import Path
from typing import Any

from src.stage1_video.pricing import format_usage_text


def save_pipeline_output(
    video_path: str,
    caption_output: dict[str, Any],
    checklist_output: dict[str, Any],
    query_result: dict[str, Any],
    run_dir: str,
) -> dict[str, str]:
    """실행별 전용 폴더(outputs/runs/<실행명>/)에 report.md와 result.json을 저장합니다."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now()
    mode = caption_output.get("mode", "custom")

    json_path = out_dir / "result.json"
    md_path = out_dir / "report.md"
    saved_images = caption_output.get("saved_images", [])

    payload = {
        "executed_at": now.isoformat(),
        "video_path": video_path,
        "sampling_mode": mode,
        "vlm_input_images": saved_images,
        "caption_metrics": {
            "elapsed_sec": caption_output.get("elapsed_sec", 0.0),
            "vlm_calls": caption_output.get("vlm_calls", 0),
            "frames_used": caption_output.get("frames_used", 0),
            "meta": caption_output.get("meta", {}),
            "usage": caption_output.get("usage"),
        },
        "video_description": caption_output["description"],
        "checklist_normalized": checklist_output["normalized"],
        "checklist_confidences": checklist_output.get("confidences", {}),
        "interest_filter": query_result.get("interest_filter", "보험/과실비율"),
        "matched_level": query_result.get("matched_level", 1),
        "generated_sql": query_result["generated_sql"],
        "matched_count": len(query_result["matched_records"]),
        "matched_records": query_result["matched_records"],
    }

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    norm = checklist_output["normalized"]
    conf = checklist_output.get("confidences", {})

    images_md_lines = []
    for img_p in saved_images:
        fname = Path(img_p).name
        images_md_lines.append(f"- `{fname}`\n\n  ![{fname}](./{fname})\n")
    images_section = "\n".join(images_md_lines) if images_md_lines else "_저장된 입력 이미지가 없습니다._\n"

    cases_md = []
    for idx, rec in enumerate(query_result["matched_records"], start=1):
        cases_md.append(
            f"### {idx}. [{rec['chart_code']}] {rec['title']}\n"
            f"- **기본 과실비율**: `{rec['base_fault_ratio']}`\n"
            f"- **환경 가감 수정요소 (낮/밤·날씨 등)**: {rec['env_modifiers']}\n"
            f"- **도로교통법 / 중과실 근거**: {rec['legal_basis']}\n"
            f"- **형사·보험·신고 실무 가이드**: {rec['criminal_insurance_guide']}\n"
            f"- **핵심 판례 해설**: {rec['precedent_summary']}\n"
        )
    cases_section = "\n".join(cases_md) if cases_md else "_조건에 매칭되는 기준 자료가 없습니다._\n"

    md_content = (
        f"# 🚗 video-to-query 교통사고 분석 및 과실비율 조회 리포트\n\n"
        f"- **실행 일시**: `{now.strftime('%Y-%m-%d %H:%M:%S')}`\n"
        f"- **대상 동영상**: `{video_path}`\n"
        f"- **영상 샘플링 전략**: `{mode}` (VLM 호출: `{caption_output.get('vlm_calls', 0)}회`, 사용 프레임: `{caption_output.get('frames_used', 0)}장`, 소요 시간: `{caption_output.get('elapsed_sec', 0.0)}초`)\n"
        f"- **VLM 토큰 · 예상 비용**: `{format_usage_text(caption_output.get('usage'))}`\n"
        f"- **사용자 관심 대상 (8번)**: `{query_result.get('interest_filter', '보험/과실비율')}`\n\n"
        f"---\n\n"
        f"## 0. VLM에 실제 입력된 이미지 (블랙박스 검수용)\n\n"
        f"- **핵심 구간 탐지 메타데이터**: `{json.dumps(caption_output.get('meta', {}), ensure_ascii=False)}`\n\n"
        f"{images_section}\n"
        f"---\n\n"
        f"## 1. AI 동영상 상황 설명 (VLM - 7번 요약)\n\n"
        f"{caption_output['description']}\n\n"
        f"---\n\n"
        f"## 2. Laya 2단계 계층형 체크리스트 판정 결과\n\n"
        f"| 분류번호 | 체크리스트 항목 | 판정 결과 | 신뢰도 / 확률 |\n"
        f"| :--- | :--- | :--- | :--- |\n"
        f"| 1번 (정적) | 낮 / 밤 (`time_of_day`) | `{norm.get('time_of_day')}` | `{conf.get('time_of_day')}` |\n"
        f"| 2번 (정적) | 날씨 / 도로상태 (`weather_road`) | `{norm.get('weather_road')}` | `{conf.get('weather_road')}` |\n"
        f"| 3번 (정적 1차) | 도로 대분류 (`road_category`) | `{norm.get('road_category')}` | `{conf.get('road_category')}` |\n"
        f"| 3번 (정적 2차) | 도로 세부분류 (`road_detail`) | `{norm.get('road_detail')}` | `{conf.get('road_detail')}` |\n"
        f"| 4번 (객체) | 당사자 관계 (`party_relation`) | `{norm.get('party_relation')}` | `{conf.get('party_relation')}` |\n"
        f"| 5번 (공간) | 사고 장소 (`accident_location`) | `{norm.get('accident_location')}` | `{conf.get('accident_location')}` |\n"
        f"| 6-사 (동적) | 진행 방향 (`ego_maneuver`) | `{norm.get('ego_maneuver')}` | `{conf.get('ego_maneuver')}` |\n"
        f"| 6-가~바 (동적) | 핵심 위반/사고 유형 (`violation_category`) | `{norm.get('violation_category')}` | `{conf.get('violation_category')}` |\n"
        f"| 6번 (2차 확인) | 실제 사고 장면 여부 (`has_accident_scene`) | `{norm.get('has_accident_scene')}` | `{conf.get('has_accident_scene_prob')}` |\n\n"
        f"---\n\n"
        f"## 3. 생성된 DB 탐색 쿼리 (SQL - 매칭 단계 Level {query_result.get('matched_level')})\n\n"
        f"```sql\n{query_result['generated_sql']}\n```\n\n"
        f"---\n\n"
        f"## 4. DB 조회 결과: 표준 과실비율 및 법령·판례 자료 (총 {len(query_result['matched_records'])}건)\n\n"
        f"{cases_section}"
    )

    md_path.write_text(md_content, encoding="utf-8")

    return {
        "json_path": str(json_path.resolve()),
        "md_path": str(md_path.resolve()),
    }
