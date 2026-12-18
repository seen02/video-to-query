import json
from pathlib import Path

from benchmark import ALL_KEYS, _load_ground_truth
from src.stage2_checklist.judge import STAGE1_QUESTIONS


def test_dev_holdout_split_files_and_no_leakage():
    dev_path = Path("data/ground_truth_dev.json")
    holdout_path = Path("data/ground_truth_holdout.json")
    assert dev_path.exists()
    assert holdout_path.exists()

    dev_items = json.loads(dev_path.read_text(encoding="utf-8"))
    holdout_items = json.loads(holdout_path.read_text(encoding="utf-8"))

    assert len(dev_items) == 5
    assert len(holdout_items) == 12

    dev_videos = {item["video_path"] for item in dev_items}
    holdout_videos = {item["video_path"] for item in holdout_items}
    assert len(dev_videos) == 5
    assert len(holdout_videos) == 12
    assert dev_videos.isdisjoint(holdout_videos), f"Overlap found: {dev_videos & holdout_videos}"


def test_all_eval_videos_previews_and_labels_valid():
    all_items, label = _load_ground_truth(None, split="all")
    assert len(all_items) == 17
    assert "all" in label

    for item in all_items:
        vp = Path(item["video_path"])
        assert vp.exists(), f"Missing video: {vp}"
        assert vp.stat().st_size > 0, f"Empty video: {vp}"

        preview = Path("data/eval_previews") / f"{vp.stem}_preview.jpg"
        assert preview.exists(), f"Missing preview: {preview}"
        assert preview.stat().st_size > 0, f"Empty preview: {preview}"

        gt = item["ground_truth"]
        for key in ALL_KEYS:
            assert key in gt, f"Missing key {key} in {item['name']}"
            valid_choices = set(STAGE1_QUESTIONS[key]["criteria"].keys())
            val = gt[key]
            values = val if isinstance(val, list) else [val]
            assert len(values) >= 1, f"Empty values for {key} in {item['name']}"
            for v in values:
                assert v in valid_choices, f"Invalid choice {v!r} for {key} in {item['name']}"


def test_sources_json_matches_split_counts():
    sources_path = Path("data/eval_videos/sources.json")
    assert sources_path.exists()
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    assert len(sources) == 17

    dev_sources = {s["file"] for s in sources if s.get("split") == "dev"}
    holdout_sources = {s["file"] for s in sources if s.get("split") == "holdout"}
    assert len(dev_sources) == 5
    assert len(holdout_sources) == 12

    dev_items, _ = _load_ground_truth(None, split="dev")
    holdout_items, _ = _load_ground_truth(None, split="holdout")
    assert {i["video_path"] for i in dev_items} == dev_sources
    assert {i["video_path"] for i in holdout_items} == holdout_sources
