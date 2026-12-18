import json
from pathlib import Path

from benchmark import evaluate_db_kpi, run_replay_benchmark, score_prediction


def test_score_prediction_scalar_and_list_truth():
    truth = {
        "time_of_day": ["night_dark", "night_lit"],
        "weather_road": "wet_rain",
        "road_category": "highway_rural",
        "party_relation": "car_to_car",
        "accident_location": "straight_general",
        "ego_maneuver": ["straight", "lane_change"],
        "violation_category": ["rear_end_safe_distance", "lane_change_cutin"],
    }
    pred = {
        "time_of_day": "night_lit",
        "weather_road": "wet_rain",
        "road_category": "urban",  # miss
        "party_relation": "car_to_car",
        "accident_location": "straight_general",
        "ego_maneuver": "lane_change",
        "violation_category": "normal_driving",  # miss
    }
    sc = score_prediction(pred, truth)
    assert sc["static_correct"] == 2
    assert sc["static_total"] == 3
    assert sc["dynamic_correct"] == 3
    assert sc["dynamic_total"] == 4
    assert sc["total_correct"] == 5
    assert sc["total_items"] == 7
    assert sc["details"]["time_of_day"]["match"] is True
    assert sc["details"]["road_category"]["match"] is False


def test_evaluate_db_kpi_recall_aligned_and_fp():
    acc_truth = {
        "party_relation": "car_to_car",
        "accident_location": "straight_general",
        "violation_category": "centerline_violation",
    }
    matched_aligned = [
        {
            "chart_code": "차301",
            "is_accident_case": True,
            "party_relation": "car_to_car",
            "accident_location": "straight_general",
            "violation_category": "centerline_violation",
        }
    ]
    kpi_ok = evaluate_db_kpi(matched_aligned, acc_truth)
    assert kpi_ok["is_truth_accident"] is True
    assert kpi_ok["has_accident_chart"] is True
    assert kpi_ok["has_aligned_accident_chart"] is True
    assert kpi_ok["aligned_accident_codes"] == ["차301"]

    matched_misaligned = [
        {
            "chart_code": "차201",
            "is_accident_case": True,
            "party_relation": "car_to_car",
            "accident_location": "intersection_signal",
            "violation_category": "signal_violation",
        }
    ]
    kpi_mis = evaluate_db_kpi(matched_misaligned, acc_truth)
    assert kpi_mis["has_accident_chart"] is True
    assert kpi_mis["has_aligned_accident_chart"] is False

    normal_truth = {
        "party_relation": "car_to_car",
        "accident_location": "intersection_signal",
        "violation_category": "normal_driving",
    }
    kpi_fp = evaluate_db_kpi(matched_misaligned, normal_truth)
    assert kpi_fp["is_truth_accident"] is False
    assert kpi_fp["has_accident_chart"] is True


def test_run_replay_benchmark_end_to_end(tmp_path: Path):
    gt_data = [
        {
            "name": "sample_accident",
            "video_path": "data/eval_videos/sample_acc.webm",
            "ground_truth": {
                "time_of_day": "day",
                "weather_road": "wet_rain",
                "road_category": "highway_rural",
                "party_relation": "car_to_car",
                "accident_location": "straight_general",
                "ego_maneuver": "lane_change",
                "violation_category": "centerline_violation",
            },
        },
        {
            "name": "sample_normal_07",
            "video_path": "data/eval_videos/sample_norm.webm",
            "ground_truth": {
                "time_of_day": "day",
                "weather_road": "clear",
                "road_category": "urban",
                "party_relation": ["car_to_car", "car_to_person"],
                "accident_location": "intersection_signal",
                "ego_maneuver": "straight",
                "violation_category": "normal_driving",
            },
        },
    ]
    gt_file = tmp_path / "gt.json"
    gt_file.write_text(json.dumps(gt_data, ensure_ascii=False), encoding="utf-8")

    src_report = {
        "executed_at": "2026-11-30T17:51:37",
        "vlm_model": "gemma3:12b",
        "frame_size": "512x288",
        "storyboard_size": "768x432",
        "videos_evaluated": 2,
        "summary_by_mode": {
            "storyboard": {
                "static_correct": 6,
                "static_total": 6,
                "dynamic_correct": 6,
                "dynamic_total": 8,
                "accident_videos_total": 1,
                "accident_recall_hits": 1,
                "aligned_accident_hits": 1,
                "normal_videos_total": 1,
                "normal_fp_hits": 1,
                "total_elapsed_sec": 8.0,
                "avg_elapsed_sec": 4.0,
                "total_vlm_calls": 2,
                "runs": [
                    {
                        "video": "sample_accident",
                        "video_path": "data/eval_videos/sample_acc.webm",
                        "elapsed_sec": 4.0,
                        "vlm_calls": 1,
                        "frames_used": 5,
                        "meta": {},
                        "description": (
                            "1) Lighting: Bright daylight\n"
                            "2) Road & Weather: Wet rainy road\n"
                            "3) Road Type: Rural 2-lane road\n"
                            "4) Objects: Cars, SUVs\n"
                            "5) Road Feature: Straight road\n"
                            "6) Sequence & Incident: The camera car crosses the yellow centerline into the oncoming lane to bypass a stopped vehicle."
                        ),
                        "normalized": {
                            "time_of_day": "day",
                            "weather_road": "wet_rain",
                            "road_category": "highway_rural",
                            "party_relation": "car_to_car",
                            "accident_location": "straight_general",
                            "ego_maneuver": "lane_change",
                            "violation_category": "centerline_violation",
                        },
                        "matched_codes": ["차301"],
                    },
                    {
                        "video": "sample_normal_07",
                        "video_path": "data/eval_videos/sample_norm.webm",
                        "elapsed_sec": 4.0,
                        "vlm_calls": 1,
                        "frames_used": 5,
                        "meta": {},
                        "description": (
                            "1) Lighting: Bright daylight\n"
                            "2) Road & Weather: Dry sunny road\n"
                            "3) Road Type: Urban city street\n"
                            "4) Objects: Cars, pedestrians\n"
                            "5) Road Feature: Signalized intersection\n"
                            "6) Sequence & Incident: A pedestrian is entering a pedestrian crosswalk against a red light signal; no collision or violation is visible."
                        ),
                        "normalized": {
                            "time_of_day": "day",
                            "weather_road": "clear",
                            "road_category": "urban",
                            "party_relation": "car_to_person",
                            "accident_location": "intersection_signal",
                            "ego_maneuver": "straight",
                            "violation_category": "signal_violation",
                        },
                        "matched_codes": ["차201", "차205"],
                    },
                ],
            }
        },
    }
    src_file = tmp_path / "src_report.json"
    src_file.write_text(json.dumps(src_report, ensure_ascii=False), encoding="utf-8")

    out_root = tmp_path / "out"
    res = run_replay_benchmark(
        replay_path=str(src_file),
        gt_path=str(gt_file),
        out_root=str(out_root),
    )

    assert Path(res["json_path"]).exists()
    assert Path(res["md_path"]).exists()
    comp = res["comparison_by_mode"]["storyboard"]
    assert comp["before"]["normal_fp_hits"] == 1
    assert comp["after"]["normal_fp_hits"] == 0
    assert comp["after"]["accident_recall_hits"] == 1
    assert comp["after"]["aligned_accident_hits"] == 1
    norm_run = res["summary_by_mode"]["storyboard"]["runs"][1]
    assert norm_run["explicit_normal_guard"] is True
    assert "violation_category" in norm_run["diff"]["changed_fields"]
