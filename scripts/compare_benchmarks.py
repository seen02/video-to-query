"""여러 benchmark_report.json을 모아 모델별 KPI를 dev / holdout / 전체로 나눠 비교표(Markdown)로 출력합니다.

사용 예:
    python scripts/compare_benchmarks.py outputs/benchmarks/2026121*_gemini_* --out outputs/benchmarks/compare.md
    python scripts/compare_benchmarks.py A/benchmark_report.json B --label A=gemma3:12b(B-2)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ITEMS = ["time_of_day", "weather_road", "road_category", "party_relation", "accident_location", "ego_maneuver", "violation_category"]
DEV_IDS = {f"{i:02d}" for i in range(1, 9)}


def _load(path: Path) -> dict[str, Any]:
    if path.is_dir():
        path = path / "benchmark_report.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["_path"] = str(path.parent)
    return data


def _kpi(runs: list[dict[str, Any]]) -> dict[str, Any]:
    k: dict[str, Any] = {"n": len(runs), "s": 0, "st": 0, "d": 0, "dt": 0, "acc": 0, "rec": 0, "ali": 0, "nor": 0, "fp": 0,
                         "sec": 0.0, "cost": 0.0, "cost_known": True, "items": {i: [0, 0] for i in ITEMS}}
    for r in runs:
        sc, db = r["score"], r["db_kpi"]
        k["s"] += sc["static_correct"]; k["st"] += sc["static_total"]
        k["d"] += sc["dynamic_correct"]; k["dt"] += sc["dynamic_total"]
        for item, det in sc.get("details", {}).items():
            if item in k["items"]:
                k["items"][item][0] += int(bool(det["match"])); k["items"][item][1] += 1
        if db["is_truth_accident"]:
            k["acc"] += 1; k["rec"] += int(db["has_accident_chart"]); k["ali"] += int(db["has_aligned_accident_chart"])
        else:
            k["nor"] += 1; k["fp"] += int(db["has_accident_chart"])
        k["sec"] += float(r.get("source_elapsed_sec") or r.get("elapsed_sec") or 0)
        usage = r.get("usage") or {}
        if usage.get("cost_usd") is None:
            if usage.get("provider") not in (None, "ollama"):
                k["cost_known"] = False
        else:
            k["cost"] += usage["cost_usd"]
    return k


def _pct(a: int, b: int) -> str:
    return f"{a / b * 100:.1f}% ({a}/{b})" if b else "-"


def _row(label: str, k: dict[str, Any], provider: str) -> str:
    tot, tt = k["s"] + k["d"], k["st"] + k["dt"]
    if provider == "ollama":
        cost = "로컬"
    elif provider == "?":
        cost = "-"
    elif not k["cost_known"]:
        cost = "단가 미등록"
    else:
        cost = f"${k['cost'] / k['n']:.4f}" if k["n"] else "-"
    return (f"| {label} | {_pct(k['s'], k['st'])} | {_pct(k['d'], k['dt'])} | **{_pct(tot, tt)}** | "
            f"{k['rec']}/{k['acc']} | {k['ali']}/{k['acc']} | {k['fp']}/{k['nor']} | "
            f"{k['sec'] / k['n']:.1f}s | {cost} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+", help="benchmark 폴더 또는 benchmark_report.json")
    ap.add_argument("--label", action="append", default=[], help="폴더명부분=표시이름 (여러 번 지정 가능)")
    ap.add_argument("--mode", default="storyboard")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    labels = dict(x.split("=", 1) for x in args.label)

    entries = []
    for p in args.reports:
        d = _load(Path(p))
        runs = d["summary_by_mode"][args.mode]["runs"]
        name = next((v for k, v in labels.items() if k in d["_path"]), None)
        provider = d.get("vlm_provider") or "?"
        name = name or (f"{d.get('vlm_model')}" + ("" if provider in ("?", "ollama") else f" ({provider})"))
        dev = [r for r in runs if Path(r["video_path"]).name[:2] in DEV_IDS]
        hold = [r for r in runs if Path(r["video_path"]).name[:2] not in DEV_IDS]
        entries.append((name, provider, runs, dev, hold))

    head = ("| 모델 | 정적 | 동적·객체 | 전체 | 사고 도표 재현 | 정답 부합 도표 | 정상 오탐 | 편당 소요 | 편당 비용 |\n"
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    out = [f"# VLM 모델 비교 (`{args.mode}`)", ""]
    for title, idx in (("전체 (dev+holdout)", 2), ("dev 5편", 3), ("holdout 12편", 4)):
        rows = [(e[0], e[1], _kpi(e[idx])) for e in entries if e[idx]]
        if not rows:
            continue
        rows.sort(key=lambda x: -((x[2]["s"] + x[2]["d"]) / max(x[2]["st"] + x[2]["dt"], 1)))
        out += [f"## {title}", "", head] + [_row(n, k, p) for n, p, k in rows] + [""]

    rows = [(e[0], _kpi(e[2])) for e in entries]
    out += ["## 항목별 정확도 (각 리포트의 전체 영상 기준)", "",
            "| 모델 | " + " | ".join(ITEMS) + " |", "| :--- |" + " :---: |" * len(ITEMS)]
    for n, k in rows:
        out.append(f"| {n} | " + " | ".join(f"{c}/{t}" if t else "-" for c, t in (k["items"][i] for i in ITEMS)) + " |")
    text = "\n".join(out) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
