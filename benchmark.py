"""
Step 3: 영상 샘플링 전략 A/B/C 비교 벤치마크 스크립트
- 방식 A (whole)     : 영상 전체 균등 3프레임 -> VLM 1회 호출
- 방식 B (chunked)   : 고정 시간 구간별 분할 -> 구간별 VLM 순차 호출 후 텍스트 통합
- 방식 C (storyboard): 배경 1프레임 + 프레임 변화량 피크 핵심 구간 2x2 스토리보드 -> VLM 1회 호출

동일한 실사 평가 영상(data/eval_videos/)과 정답지(data/ground_truth.json)를 기준으로
정적(1~3번) vs 동적(4~6번) 정확도(%), 소요 시간(초), VLM 호출 횟수, DB 매칭 결과를 자동 비교합니다.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any

from src.config import FRAME_HEIGHT, FRAME_WIDTH, STORYBOARD_HEIGHT, STORYBOARD_WIDTH, VLM_MODEL
from src.stage1_video.captioner import describe_video
from src.stage1_video.pricing import format_usage_text, summarize_cost
from src.stage2_checklist.judge import ChecklistJudge
from src.stage3_db.models import get_engine, init_db_and_seed
from src.stage3_db.query_builder import execute_checklist_query

STATIC_KEYS = ["time_of_day", "weather_road", "road_category"]
DYNAMIC_KEYS = ["party_relation", "accident_location", "ego_maneuver", "violation_category"]
ALL_KEYS = STATIC_KEYS + DYNAMIC_KEYS
MODES = ["whole", "chunked", "storyboard", "forensic"]
SPLIT_GT_MAP: dict[str, list[str]] = {
    "dev": ["data/ground_truth_dev.json"],
    "holdout": ["data/ground_truth_holdout.json"],
    "all": ["data/ground_truth_dev.json", "data/ground_truth_holdout.json"],
}


def _load_ground_truth(gt_path: str | None = "data/ground_truth.json", split: str | None = None) -> tuple[list[dict[str, Any]], str]:
    """단일 --gt JSON 또는 --split(dev/holdout/all) 정답지 목록을 병합해 반환합니다."""
    if split is not None:
        if split not in SPLIT_GT_MAP:
            raise ValueError(f"지원하지 않는 split입니다: {split} (선택 가능: {list(SPLIT_GT_MAP.keys())})")
        merged: list[dict[str, Any]] = []
        paths = SPLIT_GT_MAP[split]
        for p_str in paths:
            p = Path(p_str)
            if not p.exists():
                raise FileNotFoundError(f"분할 정답지 파일을 찾을 수 없습니다: {p_str}")
            merged.extend(json.loads(p.read_text(encoding="utf-8")))
        return merged, f"split:{split} ({', '.join(paths)})"

    target_path = gt_path or "data/ground_truth.json"
    gt_file = Path(target_path)
    if not gt_file.exists():
        raise FileNotFoundError(f"정답지 파일을 찾을 수 없습니다: {target_path}")
    return json.loads(gt_file.read_text(encoding="utf-8")), target_path


def _matches_truth(actual: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        return actual in expected
    return actual == expected


def _is_truth_accident(truth: dict[str, Any]) -> bool:
    viol = truth.get("violation_category")
    if isinstance(viol, list):
        return "normal_driving" not in viol
    return viol != "normal_driving"


def evaluate_db_kpi(matched_records: list[dict[str, Any]], truth: dict[str, Any]) -> dict[str, Any]:
    """실제 사고 도표 재현율, 정답 부합 사고 도표, 정상 영상 사고 오탐 여부를 자동 산출합니다."""
    is_truth_acc = _is_truth_accident(truth)
    accident_recs = [r for r in matched_records if r.get("is_accident_case", False)]
    has_accident_chart = len(accident_recs) > 0

    aligned_codes: list[str] = []
    if is_truth_acc:
        for r in accident_recs:
            if (
                _matches_truth(r.get("party_relation"), truth.get("party_relation"))
                and _matches_truth(r.get("accident_location"), truth.get("accident_location"))
                and _matches_truth(r.get("violation_category"), truth.get("violation_category"))
            ):
                aligned_codes.append(r["chart_code"])

    return {
        "is_truth_accident": is_truth_acc,
        "has_accident_chart": has_accident_chart,
        "has_aligned_accident_chart": len(aligned_codes) > 0,
        "matched_accident_codes": [r["chart_code"] for r in accident_recs],
        "aligned_accident_codes": aligned_codes,
    }


def score_prediction(pred: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any]:
    static_ok = 0
    dynamic_ok = 0
    details = {}

    for k in ALL_KEYS:
        expected = truth.get(k)
        actual = pred.get(k)
        matched = _matches_truth(actual, expected)
        details[k] = {"expected": expected, "actual": actual, "match": matched}
        if matched:
            if k in STATIC_KEYS:
                static_ok += 1
            else:
                dynamic_ok += 1

    return {
        "static_correct": static_ok,
        "static_total": len(STATIC_KEYS),
        "dynamic_correct": dynamic_ok,
        "dynamic_total": len(DYNAMIC_KEYS),
        "total_correct": static_ok + dynamic_ok,
        "total_items": len(ALL_KEYS),
        "details": details,
    }


def _empty_mode_summary() -> dict[str, Any]:
    return {
        "static_correct": 0,
        "static_total": 0,
        "dynamic_correct": 0,
        "dynamic_total": 0,
        "accident_videos_total": 0,
        "accident_recall_hits": 0,
        "aligned_accident_hits": 0,
        "normal_videos_total": 0,
        "normal_fp_hits": 0,
        "total_elapsed_sec": 0.0,
        "avg_elapsed_sec": 0.0,
        "total_vlm_calls": 0,
        "usage": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "thinking_tokens": 0, "total_tokens": 0, "missing_calls": 0},
        "runs": [],
    }


def _accumulate_mode_summary(
    agg: dict[str, Any],
    sc: dict[str, Any],
    db_kpi: dict[str, Any],
    elapsed_sec: float,
    vlm_calls: int,
    run_entry: dict[str, Any],
) -> None:
    agg["static_correct"] += sc["static_correct"]
    agg["static_total"] += sc["static_total"]
    agg["dynamic_correct"] += sc["dynamic_correct"]
    agg["dynamic_total"] += sc["dynamic_total"]
    if db_kpi["is_truth_accident"]:
        agg["accident_videos_total"] += 1
        if db_kpi["has_accident_chart"]:
            agg["accident_recall_hits"] += 1
        if db_kpi["has_aligned_accident_chart"]:
            agg["aligned_accident_hits"] += 1
    else:
        agg["normal_videos_total"] += 1
        if db_kpi["has_accident_chart"]:
            agg["normal_fp_hits"] += 1
    agg["total_elapsed_sec"] = round(agg["total_elapsed_sec"] + elapsed_sec, 4)
    agg["total_vlm_calls"] += vlm_calls
    agg["runs"].append(run_entry)
    usage = run_entry.get("usage") or {}
    acc = agg.setdefault("usage", {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "thinking_tokens": 0, "total_tokens": 0, "missing_calls": 0})
    for k in acc:
        acc[k] += int(usage.get(k, 0) or 0)
    agg["avg_elapsed_sec"] = round(agg["total_elapsed_sec"] / len(agg["runs"]), 4)


def _compute_mode_kpis(agg: dict[str, Any]) -> dict[str, Any]:
    s_cor = int(agg.get("static_correct", 0))
    s_tot = int(agg.get("static_total", 0))
    d_cor = int(agg.get("dynamic_correct", 0))
    d_tot = int(agg.get("dynamic_total", 0))
    t_cor = s_cor + d_cor
    t_tot = s_tot + d_tot
    return {
        "static_correct": s_cor,
        "static_total": s_tot,
        "static_acc": round((s_cor / s_tot * 100), 1) if s_tot else 0.0,
        "dynamic_correct": d_cor,
        "dynamic_total": d_tot,
        "dynamic_acc": round((d_cor / d_tot * 100), 1) if d_tot else 0.0,
        "total_correct": t_cor,
        "total_items": t_tot,
        "total_acc": round((t_cor / t_tot * 100), 1) if t_tot else 0.0,
        "accident_recall_hits": int(agg.get("accident_recall_hits", 0)),
        "accident_videos_total": int(agg.get("accident_videos_total", 0)),
        "aligned_accident_hits": int(agg.get("aligned_accident_hits", 0)),
        "normal_fp_hits": int(agg.get("normal_fp_hits", 0)),
        "normal_videos_total": int(agg.get("normal_videos_total", 0)),
        "avg_elapsed_sec": float(agg.get("avg_elapsed_sec", 0.0) or 0.0),
        "total_elapsed_sec": float(agg.get("total_elapsed_sec", 0.0) or 0.0),
        "total_vlm_calls": int(agg.get("total_vlm_calls", 0) or 0),
    }


def _append_summary_table(
    lines: list[str],
    active_modes: list[str],
    summary_by_mode: dict[str, dict[str, Any]],
) -> None:
    lines.extend([
        "| 샘플링 전략 | 정적 정확도 | 동적·객체 정확도 | 전체 정확도 | 사고 도표 재현율 | 정답 부합 사고 도표 | 정상 오탐률 | 편당 평균 소요 | 총 소요 시간 | VLM 호출 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for mode in active_modes:
        k = _compute_mode_kpis(summary_by_mode[mode])
        lines.append(
            f"| **`{mode}`** | {k['static_acc']:.1f}% ({k['static_correct']}/{k['static_total']}) "
            f"| {k['dynamic_acc']:.1f}% ({k['dynamic_correct']}/{k['dynamic_total']}) "
            f"| **{k['total_acc']:.1f}% ({k['total_correct']}/{k['total_items']})** "
            f"| **{k['accident_recall_hits']}/{k['accident_videos_total']}** "
            f"| {k['aligned_accident_hits']}/{k['accident_videos_total']} "
            f"| {k['normal_fp_hits']}/{k['normal_videos_total']} "
            f"| {k['avg_elapsed_sec']:.2f}s | {k['total_elapsed_sec']:.1f}s | {k['total_vlm_calls']}회 |"
        )


def _append_video_details(
    lines: list[str],
    items: list[dict[str, Any]],
    active_modes: list[str],
    summary_by_mode: dict[str, dict[str, Any]],
) -> None:
    for idx, item in enumerate(items):
        video_kind = "사고" if _is_truth_accident(item["ground_truth"]) else "정상"
        lines.append(f"### {item['name']} (`{video_kind}`, `{item['video_path']}`)")
        lines.append("")
        header_cols = " | ".join(f"`{m}`" for m in active_modes)
        sep_cols = " | ".join(":---" for _ in active_modes)
        lines.append(f"| 항목 | 정답 (Ground Truth) | {header_cols} |")
        lines.append(f"| :--- | :--- | {sep_cols} |")
        for k in ALL_KEYS:
            gt_val = item["ground_truth"].get(k)
            row = [f"`{k}`", f"`{gt_val}`"]
            for m in active_modes:
                det = summary_by_mode[m]["runs"][idx]["score"]["details"][k]
                mark = "✅" if det["match"] else "❌"
                row.append(f"{mark} `{det['actual']}`")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        for m in active_modes:
            run_info = summary_by_mode[m]["runs"][idx]
            kpi = run_info["db_kpi"]
            if kpi["is_truth_accident"]:
                kpi_note = (
                    f"사고 재현 ✅ (정답부합: `{kpi['aligned_accident_codes']}`)"
                    if kpi["has_accident_chart"]
                    else "사고 재현 ❌"
                )
            else:
                kpi_note = "정상 유지 ✅" if not kpi["has_accident_chart"] else "정상 오탐 ❌"
            lines.append(
                f"- **`{m}`**: 소요 `{run_info['elapsed_sec']}s`, VLM `{run_info['vlm_calls']}회`, "
                f"매칭 DB 도표 `{run_info['matched_codes']}` (Level {run_info.get('matched_level', '-')}, {kpi_note})"
            )
        lines.append("")


def run_benchmark(
    gt_path: str | None = "data/ground_truth.json",
    out_root: str = "outputs/benchmarks",
    modes: list[str] | None = None,
    model_name: str | None = None,
    db_url: str | None = None,
    split: str | None = None,
    provider: str = "ollama",
):
    dataset, gt_source_label = _load_ground_truth(gt_path=gt_path, split=split)

    active_model = model_name or VLM_MODEL
    active_modes = modes or MODES
    engine = get_engine(db_url)
    init_db_and_seed(engine)
    judge = ChecklistJudge(preload=True)

    model_slug = active_model.replace(":", "_").replace("/", "_")
    if provider != "ollama":
        model_slug = f"{provider}_{model_slug}"
    mode_tag = "_".join(active_modes) if len(active_modes) < len(MODES) else "all4"
    split_tag = f"_{split}" if split else ""
    bench_dir = Path(out_root) / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{model_slug}_{mode_tag}{split_tag}_{STORYBOARD_WIDTH}x{STORYBOARD_HEIGHT}"
    bench_dir.mkdir(parents=True, exist_ok=True)
    json_report_path = bench_dir / "benchmark_report.json"
    md_report_path = bench_dir / "benchmark_report.md"

    summary_by_mode: dict[str, dict[str, Any]] = {m: _empty_mode_summary() for m in active_modes}

    print("=" * 76)
    print("📊 [video-to-query] 영상 샘플링 전략 비교 벤치마크 시작")
    print(
        f"   사용 VLM 모델: {active_model} | 전략: {', '.join(active_modes)} | "
        f"해상도: frame={FRAME_WIDTH}x{FRAME_HEIGHT}, storyboard={STORYBOARD_WIDTH}x{STORYBOARD_HEIGHT} | "
        f"평가셋: {gt_source_label} ({len(dataset)}편)"
    )
    print("=" * 76)

    for item in dataset:
        video_path = item["video_path"]
        truth = item["ground_truth"]
        label = item["name"]
        print(f"\n🎬 평가 영상: {label} ({video_path})")

        for mode in active_modes:
            print(f"  ▶ [{mode:10s}] VLM 설명 생성 및 Laya 체크리스트 판정 중...", flush=True)
            img_debug_dir = bench_dir / "inputs" / f"{Path(video_path).stem}_{mode}"
            cap_res = describe_video(
                video_path=video_path,
                mode=mode,
                model_name=active_model,
                save_debug_dir=str(img_debug_dir),
                provider=provider,
            )
            chk_res = judge.evaluate(cap_res["description"])
            qry_res = execute_checklist_query(chk_res, engine=engine)
            sc = score_prediction(chk_res["normalized"], truth)
            db_kpi = evaluate_db_kpi(qry_res["matched_records"], truth)

            agg = summary_by_mode[mode]
            run_entry = {
                "video": label,
                "video_path": video_path,
                "elapsed_sec": cap_res["elapsed_sec"],
                "vlm_calls": cap_res["vlm_calls"],
                "frames_used": cap_res["frames_used"],
                "meta": cap_res["meta"],
                "description": cap_res["description"],
                "normalized": chk_res["normalized"],
                "score": sc,
                "db_kpi": db_kpi,
                "matched_level": qry_res["matched_level"],
                "matched_codes": [r["chart_code"] for r in qry_res["matched_records"]],
                "usage": cap_res.get("usage"),
            }
            _accumulate_mode_summary(agg, sc, db_kpi, cap_res["elapsed_sec"], cap_res["vlm_calls"], run_entry)

            # 매 케이스 완료 시 중간 체크포인트 저장
            json_report_path.write_text(
                json.dumps(
                    {
                        "executed_at": datetime.now().isoformat(),
                        "vlm_provider": provider,
                        "vlm_model": active_model,
                        "frame_size": f"{FRAME_WIDTH}x{FRAME_HEIGHT}",
                        "storyboard_size": f"{STORYBOARD_WIDTH}x{STORYBOARD_HEIGHT}",
                        "videos_evaluated": len(dataset),
                        "summary_by_mode": summary_by_mode,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            print(
                f"     완료 ({cap_res['elapsed_sec']}s, VLM {cap_res['vlm_calls']}회) | "
                f"정적 {sc['static_correct']}/{sc['static_total']} | "
                f"동적 {sc['dynamic_correct']}/{sc['dynamic_total']} | "
                f"DB 매칭: {[r['chart_code'] for r in qry_res['matched_records']]}"
            )

    # 리포트 생성
    now = datetime.now()
    for agg in summary_by_mode.values():
        agg["cost"] = summarize_cost(agg["usage"], provider, active_model)

    json_report_path.write_text(
        json.dumps(
            {
                "executed_at": now.isoformat(),
                "vlm_provider": provider,
                "vlm_model": active_model,
                "frame_size": f"{FRAME_WIDTH}x{FRAME_HEIGHT}",
                "storyboard_size": f"{STORYBOARD_WIDTH}x{STORYBOARD_HEIGHT}",
                "videos_evaluated": len(dataset),
                "summary_by_mode": summary_by_mode,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Markdown 요약표 작성
    lines = [
        "# 영상 샘플링 전략 및 VLM 비교 벤치마크 리포트",
        "",
        f"- **실행 일시**: `{now.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **사용 VLM 모델**: `{active_model}` (provider: `{provider}`)",
        *[f"- **토큰·비용 (`{m}`)**: {format_usage_text(a['cost'])}" for m, a in summary_by_mode.items()],
        f"- **입력 해상도**: `frame={FRAME_WIDTH}x{FRAME_HEIGHT}`, `storyboard={STORYBOARD_WIDTH}x{STORYBOARD_HEIGHT}`",
        f"- **평가 영상 수**: `{len(dataset)}편` (저작권 무료 Public Domain / CC 실사 도로·사고 영상)",
        f"- **평가 항목**: 정적 3개 (`time_of_day`, `weather_road`, `road_category`) + 동적/객체 4개 (`party_relation`, `accident_location`, `ego_maneuver`, `violation_category`)",
        "",
        "## 1. 전략별 종합 성능 및 핵심 KPI 비교표",
        "",
    ]
    _append_summary_table(lines, active_modes, summary_by_mode)
    lines.extend(["", "## 2. 영상별 상세 판정 비교", ""])
    _append_video_details(lines, dataset, active_modes, summary_by_mode)

    md_report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "=" * 76)
    print(f"💾 벤치마크 리포트 저장 완료:")
    print(f"   - Markdown: {md_report_path.resolve()}")
    print(f"   - JSON    : {json_report_path.resolve()}")
    print("=" * 76)


def _build_truth_lookup(dataset: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_path: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for item in dataset:
        if item.get("video_path"):
            by_path[item["video_path"]] = item
        if item.get("name"):
            by_name[item["name"]] = item
    return by_path, by_name


def run_replay_benchmark(
    replay_path: str,
    gt_path: str | None = "data/ground_truth.json",
    out_root: str = "outputs/benchmarks",
    modes: list[str] | None = None,
    db_url: str | None = None,
    split: str | None = None,
) -> dict[str, Any]:
    """기존 benchmark_report.json의 VLM description을 재사용해 Stage 2~4만 오프라인으로 재평가합니다."""
    replay_file = Path(replay_path)
    if not replay_file.exists():
        raise FileNotFoundError(f"Replay 원본 JSON 파일을 찾을 수 없습니다: {replay_path}")

    source_data = json.loads(replay_file.read_text(encoding="utf-8"))
    source_summary = source_data.get("summary_by_mode", {})
    if not source_summary:
        raise ValueError(f"Replay JSON에 summary_by_mode가 비어 있습니다: {replay_path}")

    active_modes = modes or list(source_summary.keys())
    missing_modes = [m for m in active_modes if m not in source_summary]
    if missing_modes:
        raise ValueError(f"Replay JSON에 요청한 모드가 없습니다: {missing_modes}")

    dataset, _ = _load_ground_truth(gt_path=gt_path, split=split)
    by_path, by_name = _build_truth_lookup(dataset)

    effective_db_url = db_url or "sqlite:///:memory:"
    engine = get_engine(effective_db_url)
    init_db_and_seed(engine)
    judge = ChecklistJudge(preload=True)

    active_model = source_data.get("vlm_model", "unknown")
    model_slug = str(active_model).replace(":", "_").replace("/", "_")
    source_tag = (
        replay_file.parent.name
        if replay_file.name == "benchmark_report.json" and replay_file.parent.name
        else replay_file.stem
    )
    now = datetime.now()
    bench_dir = Path(out_root) / f"{now.strftime('%Y%m%d_%H%M%S')}_replay_{model_slug}_{source_tag}"
    bench_dir.mkdir(parents=True, exist_ok=True)
    json_report_path = bench_dir / "benchmark_report.json"
    md_report_path = bench_dir / "benchmark_report.md"

    summary_by_mode: dict[str, dict[str, Any]] = {m: _empty_mode_summary() for m in active_modes}
    comparison_by_mode: dict[str, dict[str, Any]] = {}
    diff_rows: list[dict[str, Any]] = []
    detail_items_by_mode: dict[str, list[dict[str, Any]]] = {}

    print("=" * 76)
    print("🔁 [video-to-query] 오프라인 Replay 벤치마크 시작 (Stage 2~4 재평가)")
    print(f"   원본 리포트 : {replay_file}")
    print(f"   원본 VLM    : {active_model} | 모드: {', '.join(active_modes)} | DB: {effective_db_url}")
    print("=" * 76)

    for mode in active_modes:
        src_agg = source_summary[mode]
        src_runs = src_agg.get("runs", [])
        agg = summary_by_mode[mode]
        mode_items: list[dict[str, Any]] = []

        for run in src_runs:
            video_path = run.get("video_path", "")
            label = run.get("video", video_path)
            gt_item = by_path.get(video_path) or by_name.get(label)
            if gt_item is None:
                raise KeyError(f"정답지에서 영상을 찾을 수 없습니다: video={label}, video_path={video_path}")

            truth = gt_item["ground_truth"]
            mode_items.append({"name": label, "video_path": video_path, "ground_truth": truth})

            t0 = time.perf_counter()
            chk_res = judge.evaluate(run["description"])
            qry_res = execute_checklist_query(chk_res, engine=engine)
            replay_elapsed = round(time.perf_counter() - t0, 4)

            sc = score_prediction(chk_res["normalized"], truth)
            db_kpi = evaluate_db_kpi(qry_res["matched_records"], truth)

            prev_norm = run.get("normalized", {})
            changed_fields = {
                k: {"before": prev_norm.get(k), "after": chk_res["normalized"].get(k)}
                for k in ALL_KEYS
                if prev_norm.get(k) != chk_res["normalized"].get(k)
            }
            prev_codes = list(run.get("matched_codes", []))
            new_codes = [r["chart_code"] for r in qry_res["matched_records"]]

            if changed_fields or prev_codes != new_codes:
                diff_rows.append(
                    {
                        "mode": mode,
                        "video": label,
                        "changed_fields": changed_fields,
                        "codes_before": prev_codes,
                        "codes_after": new_codes,
                        "explicit_normal_guard": chk_res["normalized"].get("explicit_normal_guard", False),
                    }
                )

            run_entry = {
                "video": label,
                "video_path": video_path,
                "elapsed_sec": replay_elapsed,
                "replay_elapsed_sec": replay_elapsed,
                "source_elapsed_sec": run.get("elapsed_sec", 0.0),
                "vlm_calls": 0,
                "source_vlm_calls": run.get("vlm_calls", 0),
                "frames_used": run.get("frames_used", 0),
                "meta": run.get("meta", {}),
                "description": run["description"],
                "normalized": chk_res["normalized"],
                "confidences": chk_res["confidences"],
                "explicit_normal_guard": chk_res["normalized"].get("explicit_normal_guard", False),
                "score": sc,
                "db_kpi": db_kpi,
                "matched_level": qry_res["matched_level"],
                "matched_codes": new_codes,
                "diff": {
                    "changed_fields": changed_fields,
                    "codes_before": prev_codes,
                    "codes_after": new_codes,
                },
            }
            _accumulate_mode_summary(agg, sc, db_kpi, replay_elapsed, 0, run_entry)

        detail_items_by_mode[mode] = mode_items
        before_kpis = _compute_mode_kpis(src_agg)
        after_kpis = _compute_mode_kpis(agg)
        comparison_by_mode[mode] = {"before": before_kpis, "after": after_kpis}

    payload = {
        "mode": "replay",
        "executed_at": now.isoformat(),
        "source_report": str(replay_file),
        "source_executed_at": source_data.get("executed_at"),
        "vlm_model": active_model,
        "frame_size": source_data.get("frame_size"),
        "storyboard_size": source_data.get("storyboard_size"),
        "db_url": effective_db_url,
        "videos_evaluated": len(detail_items_by_mode[active_modes[0]]),
        "comparison_by_mode": comparison_by_mode,
        "summary_by_mode": summary_by_mode,
    }
    json_report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown 리포트 작성
    lines = [
        "# 오프라인 Replay 벤치마크 비교 리포트 (Stage 2~4 재평가)",
        "",
        f"- **실행 일시**: `{now.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **원본 리포트**: `{replay_file}` (`{source_data.get('executed_at', '-')}`)",
        f"- **원본 VLM 모델**: `{active_model}` (`frame={source_data.get('frame_size', '-')}`, `storyboard={source_data.get('storyboard_size', '-')}`)",
        f"- **DB 백엔드**: `{effective_db_url}`",
        "",
        "## 0. 원본 vs Replay(현재 코드) KPI 전후 비교",
        "",
        "| 전략 | 구분 | 정적 정확도 | 동적·객체 정확도 | 전체 정확도 | 사고 도표 재현율 | 정답 부합 사고 도표 | 정상 오탐률 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode in active_modes:
        for stage_label, k in (("원본 (Before)", comparison_by_mode[mode]["before"]), ("Replay (After)", comparison_by_mode[mode]["after"])):
            lines.append(
                f"| **`{mode}`** | {stage_label} "
                f"| {k['static_acc']:.1f}% ({k['static_correct']}/{k['static_total']}) "
                f"| {k['dynamic_acc']:.1f}% ({k['dynamic_correct']}/{k['dynamic_total']}) "
                f"| **{k['total_acc']:.1f}% ({k['total_correct']}/{k['total_items']})** "
                f"| **{k['accident_recall_hits']}/{k['accident_videos_total']}** "
                f"| {k['aligned_accident_hits']}/{k['accident_videos_total']} "
                f"| {k['normal_fp_hits']}/{k['normal_videos_total']} |"
            )

    lines.extend(["", "## 0-1. 변경된 영상 및 항목 요약", ""])
    if diff_rows:
        lines.extend([
            "| 모드 | 영상 | 변경된 체크리스트 항목 | DB 도표 변화 (Before → After) | 무사고 가드 |",
            "| :--- | :--- | :--- | :--- | :---: |",
        ])
        for d in diff_rows:
            field_desc = ", ".join(
                f"`{k}`: `{v['before']}` → `{v['after']}`" for k, v in d["changed_fields"].items()
            ) or "-"
            guard_mark = "✅" if d["explicit_normal_guard"] else "-"
            lines.append(
                f"| `{d['mode']}` | {d['video']} | {field_desc} | `{d['codes_before']}` → `{d['codes_after']}` | {guard_mark} |"
            )
    else:
        lines.append("- 원본 대비 판정 및 DB 매칭 결과 변경 없음")

    lines.extend(["", "## 1. 전략별 종합 성능 및 핵심 KPI 비교표 (Replay)", ""])
    _append_summary_table(lines, active_modes, summary_by_mode)
    lines.extend(["", "## 2. 영상별 상세 판정 비교 (Replay)", ""])
    _append_video_details(lines, detail_items_by_mode[active_modes[0]], active_modes, summary_by_mode)

    md_report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"💾 Replay 리포트 저장 완료:")
    print(f"   - Markdown: {md_report_path.resolve()}")
    print(f"   - JSON    : {json_report_path.resolve()}")
    print("=" * 76)

    return {
        "bench_dir": str(bench_dir),
        "json_path": str(json_report_path),
        "md_path": str(md_report_path),
        "summary_by_mode": summary_by_mode,
        "comparison_by_mode": comparison_by_mode,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="video-to-query 벤치마크 실행기")
    parser.add_argument("--gt", type=str, default="data/ground_truth.json", help="정답지 JSON 경로")
    parser.add_argument(
        "--split",
        type=str,
        choices=["dev", "holdout", "all"],
        default=None,
        help="평가셋 분할 선택 (dev=5편, holdout=12편, all=17편; 미지정 시 --gt 경로 사용)",
    )
    parser.add_argument("--out-root", type=str, default="outputs/benchmarks", help="벤치마크 저장 상위 폴더")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="사용할 VLM 모델명 (미지정 시 .env의 VLM_MODEL 사용, 예: qwen2.5vl:7b, qwen3-vl:8b, gemma3:12b)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["ollama", "gemini", "openai"],
        default="ollama",
        help="VLM 제공자 (ollama=온프레미스, gemini/openai=클라우드 API; 키는 GEMINI_API_KEY 등 환경변수)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=None,
        help="실행할 샘플링 전략 목록 (일반 실행 기본값: storyboard, --replay 시 미지정이면 원본 JSON 전체 모드)",
    )
    parser.add_argument(
        "--replay",
        type=str,
        default=None,
        help="기존 benchmark_report.json의 VLM 설명을 재사용해 Stage 2~4만 오프라인 재평가",
    )
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="DB 연결 URL (미지정 시 일반 실행은 .env DATABASE_URL, --replay는 sqlite:///:memory: 사용)",
    )
    args = parser.parse_args()
    if args.replay:
        run_replay_benchmark(
            replay_path=args.replay,
            gt_path=args.gt,
            out_root=args.out_root,
            modes=args.modes,
            db_url=args.db_url,
            split=args.split,
        )
    else:
        run_benchmark(
            gt_path=args.gt,
            out_root=args.out_root,
            modes=args.modes or ["storyboard"],
            model_name=args.model,
            db_url=args.db_url,
            split=args.split,
            provider=args.provider,
        )
