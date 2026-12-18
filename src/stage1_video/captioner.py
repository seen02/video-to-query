import base64
from datetime import datetime
import os
from pathlib import Path
import re
import time
from typing import Any
import cv2
import numpy as np
from openai import OpenAI

from src.stage1_video.pricing import add_response_usage, new_usage, summarize_cost
from src.config import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    OLLAMA_BASE_URL,
    STORYBOARD_HEIGHT,
    STORYBOARD_WIDTH,
    VLM_MODEL,
    VLM_SEED,
    VLM_TEMPERATURE,
    VLM_API_PROVIDERS,
    get_provider_api_key,
)

# Step B-3 개선: 정상 주행 과민 오탐(07·08번)을 차단하면서 5대 사고 유형(보행자·교차로·추돌·스핀·중앙선 우회)을 균형 있게 탐지하는 포렌식 프롬프트
TRAFFIC_PROMPT = (
    "You are a forensic traffic accident analyst inspecting chronological dashcam/CCTV frames.\n"
    "Look closely at EVERY frame and answer using these exact 6 lines (no extra markdown):\n"
    "1) Lighting: State ONLY bright daylight, dawn/dusk twilight, night with streetlights, or pitch dark night.\n"
    "2) Road & Weather: State ONLY the road surface and precipitation (dry sunny road / wet rainy road / snow or ice covered road / dense fog). Do NOT mention overcast sky.\n"
    "3) Road Type: Distinguish carefully: expressway or highway (wide open road, guardrails, overhead green signs, snowbanks/trees), rural 2-lane road (yellow centerline, mountains/countryside), urban city street (dense city buildings, storefronts, streetlights), or parking/facility exit.\n"
    "4) Objects: List ONLY actual visible vehicles and people on or beside the road (cars, SUVs, semi-trucks, buses, motorcycles, actual pedestrians). Do NOT list road signs or crosswalk markings here.\n"
    "5) Road Feature: State ONLY the main road feature visible: straight highway/road, curve, signalized intersection (if overhead/pole traffic lights, red/green signals, or urban junction signals are visible), unsignalized intersection (junction clearly without traffic lights), or pedestrian crosswalk (write 'Pedestrian crosswalk' whenever painted white zebra stripes or a yellow pedestrian crossing sign is visible).\n"
    "6) Sequence & Incident: First decide whether the frames show routine traffic or a clear crash/violation. Routine lane changes, slight vehicle angles, vehicles waiting at signals, or normal pedestrian crossings are NORMAL — in those cases write ONLY: 'Normal unobstructed driving straight'.\n"
    "   Only describe an incident if there is clear visual evidence of one of the following:\n"
    "   - Pedestrian conflict / hit-and-run: a pedestrian actually struck, knocked down, lying on the road, or forced into sudden emergency avoidance by a moving vehicle.\n"
    "   - Intersection collision / signal violation: vehicles colliding, crashing, spinning inside an intersection, or a vehicle clearly running a red light into cross traffic.\n"
    "   - Rear-end / crash blockage: vehicles stopped or damaged blocking active travel lanes (such as semi-trucks or cars stalled/piled up ahead).\n"
    "   - Severe lane-change crash / loss of control: a car or SUV spinning sideways across lanes, veering out of control, or cutting into a collision.\n"
    "   - Centerline bypass / oncoming-lane crossing: a vehicle clearly crossing a painted yellow centerline into the oncoming lane to bypass stopped/damaged vehicles or warning triangles blocking its lane.\n"
    "Keep the full 6-line response under 200 words."
)


def _encode_jpeg_b64(frame: np.ndarray, width: int, height: int, quality: int = 86) -> str:
    resized = cv2.resize(frame, (width, height))
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG 인코딩 실패")
    return base64.b64encode(buf).decode("utf-8")


def _stamp_label(frame: np.ndarray, text: str) -> np.ndarray:
    img = frame.copy()
    cv2.rectangle(img, (0, 0), (155, 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return img


def _get_video_meta(video_path: str) -> tuple[int, float, float]:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"동영상 파일을 찾을 수 없습니다: {video_path}")
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    if total <= 0:
        raise ValueError(f"유효한 프레임을 읽을 수 없습니다: {video_path}")
    duration = total / fps
    return total, fps, duration


def _read_frames_sequential(video_path: str, indices: list[int]) -> list[tuple[int, np.ndarray]]:
    """[Step A 속도 최적화] 1080p .webm 랜덤 시크(cap.set) 병목(24초)을 없애기 위해
    cap.grab() 순차 스킵으로 1패스 디코딩합니다 (~1.5초)."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    clamped = sorted({min(max(0, int(i)), max(0, total - 2)) for i in indices})
    target_set = set(clamped)
    max_target = clamped[-1] if clamped else 0

    found: dict[int, np.ndarray] = {}
    cur = 0
    while cur <= max_target:
        if not cap.grab():
            break
        if cur in target_set:
            ret, frame = cap.retrieve()
            if ret and frame is not None:
                found[cur] = frame
        cur += 1
    cap.release()

    # 요청 순서 유지
    out: list[tuple[int, np.ndarray]] = []
    for raw_idx in indices:
        ci = min(max(0, int(raw_idx)), max(0, total - 2))
        if ci in found:
            out.append((ci, found[ci]))
        elif found:
            nearest = min(found.keys(), key=lambda k: abs(k - ci))
            out.append((nearest, found[nearest]))
    return out


def _detect_top2_peaks(video_path: str, total: int, fps: float) -> tuple[float, float]:
    """[Step A 개선] 1패스 순차 cap.grab()으로 0.5초마다 중앙 도로 ROI를 스캔해
    1) motion_peak: 스핀·급차로변경·급접근 등 순간 움직임 변화가 가장 큰 시점 (예: 01번 t=10.4s SUV 스핀)
    2) density_peak: 대형 트럭 정체·충돌 막힘 등 전경 객체(엣지)가 가장 밀집된 시점 (예: 01번 t=16.5s, 02번 t=23.5s)
    서로 떨어진 2개의 핵심 이벤트 시점을 시간순(early_peak, late_peak)으로 반환합니다."""
    cap = cv2.VideoCapture(video_path)
    step = max(1, int(fps * 0.5))
    prev_roi = None
    times: list[float] = []
    edge_scores: list[float] = []
    motion_scores: list[float] = []

    cur = 0
    while cur < total:
        if not cap.grab():
            break
        if cur % step == 0:
            ret, frame = cap.retrieve()
            if ret and frame is not None:
                small = cv2.resize(frame, (160, 90))
                # 검은 페이드 인/아웃 프레임(평균 밝기 < 8)은 피크 후보에서 제외
                if float(np.mean(small)) < 8.0:
                    cur += 1
                    continue
                # 중앙 도로·차량 코리도 ROI (상단 38% 하늘·표지판, 하단 22% 본넷·자막 제외)
                roi = cv2.cvtColor(small[34:70, 24:136], cv2.COLOR_BGR2GRAY)
                gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
                edge_mag = float(np.mean(np.hypot(gx, gy)))

                if prev_roi is not None:
                    abs_d = cv2.absdiff(roi, prev_roi).astype(np.float32)
                    mot = float(np.percentile(abs_d, 90))
                else:
                    mot = 0.0

                times.append(cur / fps)
                edge_scores.append(edge_mag)
                motion_scores.append(mot)
                prev_roi = roi
        cur += 1
    cap.release()

    duration = total / fps
    if len(times) < 3:
        return round(duration * 0.4, 2), round(duration * 0.75, 2)

    def _zscore(vals: list[float]) -> np.ndarray:
        a = np.array(vals, dtype=np.float32)
        return (a - float(np.mean(a))) / (float(np.std(a)) + 1e-5)

    def _smooth(arr: np.ndarray, k: int = 5) -> np.ndarray:
        w = min(k, len(arr))
        return np.convolve(arr, np.ones(w, dtype=np.float32) / w, mode="same")

    z_edge = _smooth(_zscore(edge_scores), 5)
    z_mot = _smooth(_zscore(motion_scores), 3)
    combined = 0.65 * z_edge + 0.35 * z_mot

    start_i = 0 if duration <= 8.0 else max(1, int(len(times) * 0.30))
    # Peak 1: 전경 객체 밀집 피크 (사고 정체·대형 트럭 충돌·차로 막힘 중심)
    p1_i = start_i + int(np.argmax(z_edge[start_i:]))
    p1_t = float(times[p1_i])

    # Peak 2: Peak 1에서 최소 22% 이상 떨어진 30% 이후 구간 중 움직임/변화량 피크 (사고 직전 SUV 스핀·삼각대·접근 포착)
    min_sep_sec = max(2.5, duration * 0.22)
    edge_delta = np.maximum(0.0, np.gradient(z_edge))
    pre_event_score = 0.55 * z_mot + 0.45 * _zscore(edge_delta.tolist())

    best_p2_score = -1e9
    p2_end_i = len(times) if duration <= 8.0 else max(start_i + 1, int(len(times) * 0.90))
    p2_t = max(duration * 0.35, p1_t - min_sep_sec)
    for i in range(start_i, p2_end_i):
        if abs(times[i] - p1_t) >= min_sep_sec:
            if float(pre_event_score[i]) > best_p2_score:
                best_p2_score = float(pre_event_score[i])
                p2_t = float(times[i])

    early_t, late_t = sorted([p1_t, p2_t])
    return round(early_t, 2), round(late_t, 2)


def _detect_motion_peak_time(video_path: str, total: int, fps: float) -> float:
    """하위 호환용: 주요(후반/밀집) 피크 시점 반환."""
    _, late_t = _detect_top2_peaks(video_path, total, fps)
    return late_t


def _strip_thinking(text: str) -> str:
    """Qwen3 계열 추론 모델이 <think>...</think> 블록을 출력한 경우 제거합니다."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    if "<think>" in cleaned.lower():
        cleaned = re.sub(r"<think>[\s\S]*$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned or text.strip()


def make_vlm_client(provider: str = "ollama", api_key: str | None = None) -> OpenAI:
    """VLM 호출용 OpenAI 호환 클라이언트를 만듭니다.

    - ollama: 로컬 또는 원격 Ollama 서버 (OLLAMA_BASE_URL)
    - gemini / openai: 클라우드 API. api_key가 없으면 서버 환경변수(GEMINI_API_KEY 등)를 사용
    """
    if provider == "ollama":
        return OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama-local")
    spec = VLM_API_PROVIDERS.get(provider)
    if spec is None:
        raise ValueError(f"지원하지 않는 VLM API 제공자입니다: {provider}")
    key = (api_key or "").strip() or get_provider_api_key(provider)
    if not key:
        raise ValueError(
            f"{provider} API 키가 없습니다. 화면에 키를 입력하거나 서버 환경변수({', '.join(spec['key_envs'])})를 설정해 주세요."
        )
    return OpenAI(base_url=spec["base_url"], api_key=key, timeout=120.0, max_retries=0)


def _api_error_message(exc: Exception) -> str:
    """클라우드 API 오류에서 사람이 읽을 메시지를 꺼냅니다.

    Gemini OpenAI 호환 엔드포인트는 오류 본문을 리스트([{"error": {...}}])로 돌려줘
    SDK 기본 메시지가 'Error code: 400'만 남으므로 본문에서 직접 추출합니다.
    """
    body = getattr(exc, "body", None)
    if isinstance(body, list) and body:
        body = body[0]
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    return str(exc)


def _call_vlm(
    client: OpenAI,
    model_name: str,
    prompt: str,
    images_b64: list[str],
    max_tokens: int = 220,
    provider: str = "ollama",
    usage_acc: dict[str, Any] | None = None,
) -> str:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for b64 in images_b64:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            }
        )

    lower_name = model_name.lower()
    is_qwen3 = "qwen3" in lower_name
    is_gemma3 = "gemma3" in lower_name
    # gemma4 계열은 thinking 기본 활성화 -> 추론 토큰이 max_tokens를 모두 소진해 본문이 빈 문자열이 되므로 비활성화
    is_gemma4 = "gemma4" in lower_name
    effective_max_tokens = max(max_tokens, 512) if is_qwen3 else (max(max_tokens, 260) if (is_gemma3 or is_gemma4) else max_tokens)

    is_api = provider != "ollama"
    # 클라우드 Gemini 계열은 thinking 토큰도 max_tokens에 포함되므로 출력 한도를 넉넉히 두고 추론 강도를 낮춤
    is_gemini_thinking = provider == "gemini" and lower_name.startswith("gemini-")
    if is_api:
        effective_max_tokens = max(effective_max_tokens, 4096)

    last_err = None
    use_reasoning_none = is_qwen3 or is_gemma4
    use_reasoning_low = is_gemini_thinking
    # Gemini OpenAI 호환 엔드포인트는 seed 필드를 거부(400)하므로 처음부터 보내지 않음 (분당 요청 한도 낭비 방지)
    use_seed = VLM_SEED is not None and provider != "gemini"
    for attempt in range(3):
        try:
            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": [{"role": "user", "content": content}],
                "temperature": VLM_TEMPERATURE,
                "max_tokens": effective_max_tokens,
            }
            if use_reasoning_none:
                kwargs["reasoning_effort"] = "none"
            elif use_reasoning_low:
                kwargs["reasoning_effort"] = "low"
            if use_seed:
                kwargs["seed"] = VLM_SEED
            response = client.chat.completions.create(**kwargs)
            if usage_acc is not None:
                add_response_usage(usage_acc, response)
            raw_text = (response.choices[0].message.content or "").strip()
            return _strip_thinking(raw_text)
        except Exception as exc:
            err_msg = f"{exc} {_api_error_message(exc)}".lower()
            # 구버전 Ollama 또는 SDK에서 reasoning_effort / seed 파라미터를 거부할 경우 즉시 제거 후 재시도
            if (use_reasoning_none or use_reasoning_low) and ("reasoning" in err_msg or isinstance(exc, TypeError)):
                use_reasoning_none = use_reasoning_low = False
                continue
            if use_seed and ("seed" in err_msg or isinstance(exc, TypeError)):
                use_seed = False
                continue
            last_err = exc
            status = getattr(exc, "status_code", None)
            # API 키 오류·결제(잔액 부족)·권한 없음·모델 없음은 재시도해도 같으므로 바로 실패 처리
            if is_api and status in (400, 401, 402, 403, 404):
                break
            if attempt < 2:
                # 분당 요청 한도(429) 초과 시에는 길게 대기
                time.sleep(15.0 if status == 429 else 2.0)
    if is_api and last_err is not None:
        status = getattr(last_err, "status_code", None)
        raise RuntimeError(
            f"{provider} API 오류{f' ({status})' if status else ''} · 모델 {model_name}: {_api_error_message(last_err)}"
        ) from last_err
    raise last_err


def describe_video(
    video_path: str,
    mode: str = "forensic",
    model_name: str = VLM_MODEL,
    chunk_sec: float = 5.0,
    max_chunks: int = 3,
    save_debug_dir: str | None = None,
    run_prefix: str | None = None,
    event_sec: float | None = None,
    provider: str = "ollama",
    api_key: str | None = None,
) -> dict[str, Any]:
    """[1단계] 4가지 샘플링 전략(whole / chunked / storyboard / forensic)으로 동영상 상황 설명 글을 생성합니다.

    - whole     : 영상 전체 균등 3프레임 -> VLM 1회 호출
    - chunked   : 고정 시간 구간 분할 -> 구간별 VLM 순차 호출
    - storyboard: 배경 1장 + Top-2 피크를 포함한 2x2 스토리보드 1장 -> VLM 1회 호출
    - forensic  : [Step A 추천] 배경 1장 + Top-2 피크 핵심 4프레임을 격자로 뭉개지 않고
                  개별 5장으로 시간순 직접 전달 -> VLM 1회 호출

    provider: "ollama"(온프레미스) / "gemini" / "openai"(클라우드 API, OpenAI 호환 엔드포인트)
    """
    t0 = time.perf_counter()
    total, fps, duration = _get_video_meta(video_path)
    client = make_vlm_client(provider, api_key)
    usage = new_usage()

    vlm_calls = 0
    frames_used = 0
    saved_images: list[str] = []
    extra_meta: dict[str, Any] = {
        "vlm_provider": provider,
        "vlm_model": model_name,
        "duration_sec": round(duration, 2),
        "frame_size": f"{FRAME_WIDTH}x{FRAME_HEIGHT}",
        "storyboard_size": f"{STORYBOARD_WIDTH}x{STORYBOARD_HEIGHT}",
    }

    debug_dir_path: Path | None = None
    if save_debug_dir:
        debug_dir_path = Path(save_debug_dir)
        debug_dir_path.mkdir(parents=True, exist_ok=True)

    def _save_debug_img(img: np.ndarray, filename: str):
        if debug_dir_path is not None:
            out_file = debug_dir_path / f"{filename}.jpg"
            cv2.imwrite(str(out_file), img)
            saved_images.append(str(out_file.resolve()))

    if mode == "whole":
        indices = [int(total * r) for r in (0.12, 0.55, 0.90)]
        frames = _read_frames_sequential(video_path, indices)
        imgs = []
        for i, (idx, f) in enumerate(frames, start=1):
            stamped = _stamp_label(cv2.resize(f, (FRAME_WIDTH, FRAME_HEIGHT)), f"t={idx/fps:.1f}s")
            _save_debug_img(stamped, f"{i:02d}_vlm_input_frame")
            imgs.append(_encode_jpeg_b64(stamped, FRAME_WIDTH, FRAME_HEIGHT))
        description = _call_vlm(client, model_name, TRAFFIC_PROMPT, imgs, provider=provider, usage_acc=usage)
        vlm_calls = 1
        frames_used = len(imgs)

    elif mode == "chunked":
        num_chunks = max(2, min(max_chunks, int(np.ceil(duration / chunk_sec))))
        seg_len = duration / num_chunks
        all_chunk_indices: list[tuple[int, float, float, list[int]]] = []
        flat_indices: list[int] = []
        for c in range(num_chunks):
            start_s = c * seg_len
            end_s = min(duration, (c + 1) * seg_len)
            mid1 = int(((start_s + 0.25 * seg_len) / duration) * (total - 1))
            mid2 = int(((start_s + 0.75 * seg_len) / duration) * (total - 1))
            all_chunk_indices.append((c, start_s, end_s, [mid1, mid2]))
            flat_indices.extend([mid1, mid2])

        all_frames = _read_frames_sequential(video_path, flat_indices)
        segment_texts: list[str] = []
        ptr = 0
        for c, start_s, end_s, _ in all_chunk_indices:
            pair = all_frames[ptr : ptr + 2]
            ptr += 2
            imgs = []
            for j, (idx, f) in enumerate(pair, start=1):
                stamped = _stamp_label(cv2.resize(f, (FRAME_WIDTH, FRAME_HEIGHT)), f"t={idx/fps:.1f}s")
                _save_debug_img(stamped, f"chunk{c+1:02d}_f{j:02d}")
                imgs.append(_encode_jpeg_b64(stamped, FRAME_WIDTH, FRAME_HEIGHT))
            seg_prompt = (
                f"Segment [{start_s:.1f}s - {end_s:.1f}s] of a traffic video. "
                "Report lighting, dry/wet/snowy road surface, vehicles/pedestrians, crosswalk signs, "
                "and specifically whether any crash, spinning car, stopped blockage, or yellow centerline crossing occurs."
            )
            seg_desc = _call_vlm(client, model_name, seg_prompt, imgs, provider=provider, usage_acc=usage)
            segment_texts.append(f"[{start_s:.1f}s~{end_s:.1f}s] {seg_desc}")
            vlm_calls += 1
            frames_used += len(imgs)

        description = "\n".join(segment_texts)
        extra_meta["num_chunks"] = num_chunks

    elif mode in ("storyboard", "forensic"):
        if event_sec is not None:
            p_early = max(0.0, float(event_sec) - 2.5)
            p_late = min(duration - 0.1, float(event_sec) + 1.5)
            extra_meta["peak_source"] = "manual_event_sec"
        else:
            p_early, p_late = _detect_top2_peaks(video_path, total, fps)
            extra_meta["peak_source"] = "auto_top2_roi_peaks"

        extra_meta["detected_peaks_sec"] = [p_early, p_late]

        # 5개 핵심 타임스탬프 선정: 초반 배경(검은 페이드 회피) + Peak 1 전후 2장 + Peak 2 전후 2장 (시간순 정렬)
        bg_t = round(min(duration * 0.20, max(1.0, p_early - 2.0)), 2)
        if duration <= 8.0:
            key_times = [round(float(t), 2) for t in np.linspace(0.2, max(0.5, duration - 0.2), 5)]
        else:
            ev_times = sorted(
                [
                    max(1.0, p_early - 0.5),
                    min(duration - 1.0, p_early + 1.2),
                    max(1.0, p_late - 1.2),
                    min(duration - 0.8, p_late + 0.8),
                ]
            )
            key_times = [bg_t] + [round(t, 2) for t in ev_times]

        extra_meta["sampled_timestamps_sec"] = key_times
        indices = [min(total - 1, max(0, int(t * fps))) for t in key_times]
        frames = _read_frames_sequential(video_path, indices)

        if mode == "storyboard":
            # 배경 1장 + 이벤트 4장 -> 2x2 스토리보드 1장 (총 2장 전달)
            bg_idx, bg_fr = frames[0]
            bg_img = _stamp_label(cv2.resize(bg_fr, (FRAME_WIDTH, FRAME_HEIGHT)), f"BG t={bg_idx/fps:.1f}s")
            _save_debug_img(bg_img, "01_vlm_input_bg")
            bg_b64 = _encode_jpeg_b64(bg_img, FRAME_WIDTH, FRAME_HEIGHT)

            tile_w = STORYBOARD_WIDTH // 2
            tile_h = STORYBOARD_HEIGHT // 2
            tiles = []
            for idx, fr in frames[1:5]:
                tile = _stamp_label(cv2.resize(fr, (tile_w, tile_h)), f"t={idx/fps:.1f}s")
                tiles.append(tile)
            while len(tiles) < 4:
                tiles.append(tiles[-1])

            storyboard_img = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
            _save_debug_img(storyboard_img, "02_vlm_input_storyboard_2x2")
            grid_b64 = _encode_jpeg_b64(storyboard_img, STORYBOARD_WIDTH, STORYBOARD_HEIGHT, quality=88)

            sb_prompt = (
                "Image 1 is the background road overview. Image 2 is a 2x2 chronological storyboard "
                "(top-left -> top-right -> bottom-left -> bottom-right) covering the two key road event moments.\n"
                + TRAFFIC_PROMPT
            )
            description = _call_vlm(client, model_name, sb_prompt, [bg_b64, grid_b64], provider=provider, usage_acc=usage)
            vlm_calls = 1
            frames_used = 5
        else:
            # forensic 모드: 격자 합성으로 디테일을 뭉개지 않고 5장 개별 이미지를 시간순으로 직접 전달
            # (448x252 x 5장 -> 8192 컨텍스트 내 여유롭게 수용, 개별 객체·중앙선·차량 파손 선명 유지)
            fw = min(FRAME_WIDTH, 448)
            fh = min(FRAME_HEIGHT, 252)
            imgs = []
            for i, (idx, fr) in enumerate(frames[:5], start=1):
                stamped = _stamp_label(cv2.resize(fr, (fw, fh)), f"F{i} t={idx/fps:.1f}s")
                _save_debug_img(stamped, f"{i:02d}_forensic_frame")
                imgs.append(_encode_jpeg_b64(stamped, fw, fh, quality=88))

            forensic_prompt = (
                f"You are given {len(imgs)} chronological frames (F1 to F{len(imgs)}) selected from background and Top-2 peak activity windows.\n"
                + TRAFFIC_PROMPT
            )
            description = _call_vlm(client, model_name, forensic_prompt, imgs, provider=provider, usage_acc=usage)
            vlm_calls = 1
            frames_used = len(imgs)

    else:
        raise ValueError(f"지원하지 않는 샘플링 모드입니다: {mode} (whole / chunked / storyboard / forensic 중 선택)")

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "mode": mode,
        "description": description,
        "elapsed_sec": elapsed,
        "vlm_calls": vlm_calls,
        "frames_used": frames_used,
        "saved_images": saved_images,
        "meta": extra_meta,
        "usage": summarize_cost(usage, provider, model_name),
    }
