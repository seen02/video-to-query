"""저작권 무료(Public Domain / CC) 실사 교통·사고 평가 영상 수집(dev 5 + holdout 12) 및 프리뷰 생성 스크립트."""
import json
import urllib.parse
import urllib.request
from pathlib import Path
import cv2
import numpy as np

UA = {"User-Agent": "video-to-query-research/1.0 (https://github.com/seen02/video-to-query)"}
OUT_DIR = Path("data/eval_videos")
PREV_DIR = Path("data/eval_previews")


def search_wikimedia_candidates(query: str, limit: int = 15):
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srnamespace": "6",
            "srsearch": query,
            "srlimit": str(limit),
            "format": "json",
        }
    )
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as r:
        titles = [x["title"] for x in json.loads(r.read()).get("query", {}).get("search", [])]
    if not titles:
        return []

    url2 = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
        {
            "action": "query",
            "titles": "|".join(titles[:15]),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "format": "json",
        }
    )
    req2 = urllib.request.Request(url2, headers=UA)
    with urllib.request.urlopen(req2, timeout=20) as r2:
        pages = json.loads(r2.read()).get("query", {}).get("pages", {}).values()

    out = []
    for p in pages:
        ii = p.get("imageinfo", [{}])[0]
        sz = ii.get("size", 0) / (1024 * 1024)
        lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
        title = p.get("title", "")
        dl_url = ii.get("url", "").split("?")[0]
        if 0.6 <= sz <= 11.5 and ("CC" in lic or "Public domain" in lic):
            out.append({"title": title, "size_mb": round(sz, 2), "license": lic, "url": dl_url})
    return out


def make_preview(fpath: Path, prev_path: Path):
    cap = cv2.VideoCapture(str(fpath))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = total / fps if fps > 0 else 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 순차 cap.grab()으로 안정적 6프레임 추출
    targets = sorted({min(max(0, int(p)), max(0, total - 3)) for p in np.linspace(0, max(0, total - 3), 6)})
    tset = set(targets)
    max_t = targets[-1] if targets else 0
    imgs = []
    cur = 0
    while cur <= max_t:
        if not cap.grab():
            break
        if cur in tset:
            ret, frame = cap.retrieve()
            if ret and frame is not None:
                fr = cv2.resize(frame, (320, 180))
                cv2.putText(fr, f"t={cur/fps:.1f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                imgs.append(fr)
        cur += 1
    cap.release()
    while len(imgs) < 6 and imgs:
        imgs.append(imgs[-1])
    if len(imgs) == 6:
        grid = np.vstack([np.hstack(imgs[:3]), np.hstack(imgs[3:6])])
        cv2.imwrite(str(prev_path), grid)
    return {"width": w, "height": h, "fps": round(fps, 1), "frames": total, "duration_sec": round(dur, 2)}


CURATED_VIDEOS: list[dict[str, str]] = [
    # --- dev (5편: 사고 2 + 정상 3) ---
    # 편집 흔적(강조 표시 원·모자이크·중간 확대)이 있는 영상 3편은 2026-12-17 평가셋에서 제외
    {
        "file": "01_highway_crash.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/a/a7/400_SB_Crash.webm",
        "license": "Public domain",
        "split": "dev",
    },
    {
        "file": "02_opposite_lane_accident.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/c/cd/Connect_to_the_opposite_lane_and_bypass_the_traffic_accident_section.webm",
        "license": "Public domain",
        "split": "dev",
    },
    {
        "file": "03_intersection_pedestrian.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/b/b3/Crosswalk_at_San_Jos%C3%A9_International_Airport_Consolidated_Rental_Car_Facility_exit.webm",
        "license": "CC BY-SA 4.0",
        "split": "dev",
    },
    {
        "file": "07_city_intersection_day.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/8/8f/Kruci%C4%9Do_de_stratoj_Respubliko_kaj_Or%C4%9Donikidze_%28Tjumeno%29.webm",
        "license": "CC BY-SA 4.0",
        "split": "dev",
    },
    {
        "file": "08_highway_normal_driving.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/6/68/Avtocesta.webm",
        "license": "CC BY 3.0",
        "split": "dev",
    },
    # --- holdout (신규 12편: 사고 8 + 정상 4) ---
    {
        "file": "09_highway_multi_rearend.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/b/b1/Multiple_cars_rear-end_collision_on_highway.webm",
        "license": "Public domain",
        "split": "holdout",
    },
    {
        "file": "10_roadside_van_rearend.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/3/36/Jilin_Tonghua_car_rear-end_collision_accident%2C_2025-03-11.webm",
        "license": "Public domain",
        "split": "holdout",
    },
    {
        "file": "11_highway_lane_divider_crash.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/1/15/White_cars_hit_the_lane_divider_at_high_speed_on_the_highway.webm",
        "license": "Public domain",
        "split": "holdout",
    },
    {
        "file": "12_teslacam_airborne_crash.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/5/5f/INSANE_Car_Crash_caught_on_TeslaCam-_Kia_Soul_flying_through_air%21.webm",
        "license": "Public domain",
        "split": "holdout",
    },
    {
        "file": "13_pedestrian_hit_and_run_night.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/4/46/Fatal_Hit_and_Run_Traffic_Collision_NR24134dm.webm",
        "license": "Public domain",
        "split": "holdout",
    },
    {
        "file": "14_night_centerline_swerve_crash.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/7/7e/Non-Contact_Hit_and_Run_Leaves_One_Severely_Injured.webm",
        "license": "Public domain",
        "split": "holdout",
    },
    {
        "file": "15_dusk_boulevard_pileup.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/3/37/Las_Vegas_Boulevard_4_Car_Accident_No.2.webm",
        "license": "CC BY-SA 3.0",
        "split": "holdout",
    },
    {
        "file": "16_motorcycle_van_collision.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/8/8f/Speeding_electric_motorcycle_crashes_into_silver-gray_van.webm",
        "license": "Public domain",
        "split": "holdout",
    },
    {
        "file": "17_motorway_fog_normal.mpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/7/7c/Transmission_Gully_Motorway_driving_in_fog_132042.mpg",
        "license": "CC BY-SA 4.0",
        "split": "holdout",
    },
    {
        "file": "18_crosswalk_flashing_normal.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/0/06/Roncesvalles_Ave_crossing_at_Galley_Ave%2C_PXO_Type_A_lights_flashing%2C_July_2026.webm",
        "license": "CC BY-SA 4.0",
        "split": "holdout",
    },
    {
        "file": "19_city_signal_lights_normal.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/2/2c/Tirana_traffic_lights.webm",
        "license": "CC BY 4.0",
        "split": "holdout",
    },
    {
        "file": "20_city_street_traffic_normal.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/d/d9/Traffic_on_Slovenska_street_2.webm",
        "license": "CC BY 3.0",
        "split": "holdout",
    },
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREV_DIR.mkdir(parents=True, exist_ok=True)

    sources = []
    for entry in CURATED_VIDEOS:
        fname = entry["file"]
        dl_url = entry["url"]
        lic = entry["license"]
        split = entry["split"]
        fpath = OUT_DIR / fname
        if not fpath.exists():
            print(f"Downloading [{split}] {fname} ({lic})...", flush=True)
            req = urllib.request.Request(dl_url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as resp:
                fpath.write_bytes(resp.read())

        prev_path = PREV_DIR / f"{fpath.stem}_preview.jpg"
        info = make_preview(fpath, prev_path)
        size_mb = round(fpath.stat().st_size / (1024 * 1024), 2)
        print(
            f"OK [{split:7s}]: {fname} | {size_mb}MB | {info['width']}x{info['height']} | "
            f"{info['duration_sec']}s | frames={info['frames']} | {lic}",
            flush=True,
        )
        sources.append(
            {
                "file": f"data/eval_videos/{fname}",
                "split": split,
                "size_mb": size_mb,
                "license": lic,
                "url": dl_url,
                "duration_sec": info["duration_sec"],
                "preview": f"data/eval_previews/{fpath.stem}_preview.jpg",
            }
        )

    (OUT_DIR / "sources.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTotal {len(sources)} videos verified and saved to data/eval_videos/sources.json")


if __name__ == "__main__":
    main()
