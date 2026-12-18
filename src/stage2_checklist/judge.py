import re
from typing import Any
from src.config import LAYA_CONFIDENCE_THRESHOLD, LAYA_REVISION

# =============================================================================
# [2단계] 교통사고 분류기준 Phase 1 수직 슬라이스 + 2단계 계층형 Laya 체크리스트
# - 1차(Stage 1): 정적(1~3번) + 객체/공간(4~5번) + 동적(6번) 핵심 7개 항목 판정
# - 2차(Stage 2): 1차 결과에 따라 조건부 세부 분류
# - 주의(ModernBERT 인코더 특성): 선택지 설명에 다른 선택지의 부정어("NO snow" 등)를 넣으면
#   토큰 유사도로 오판하므로, 각 선택지는 순수 긍정 고유 키워드만으로 정의합니다.
# =============================================================================

STAGE1_QUESTIONS: dict[str, dict[str, Any]] = {
    # [정적 1] 낮 / 밤
    "time_of_day": {
        "type": "choice",
        "instructions": "Select the lighting and time of day.",
        "criteria": {
            "day": "Bright daylight, daytime, sunny or overcast day",
            "dusk_dawn": "Dawn, sunrise, sunset, dusk, twilight",
            "night_lit": "Nighttime with streetlights, headlights, and city lights",
            "night_dark": "Pitch dark unlit night",
        },
    },
    # [정적 2] 날씨 / 도로 상태 (부정어 제거 + wet pavement / dry road 경계 명확화)
    "weather_road": {
        "type": "choice",
        "instructions": "Select the road surface wetness or precipitation condition.",
        "criteria": {
            "clear": "Completely dry road surface, sunny dry asphalt",
            "wet_rain": "Wet pavement, wet road, rain, rainy asphalt, puddles, windshield wipers",
            "snow_ice": "Snow, snowy, snow-covered road, icy road, slush, winter snowbanks",
            "fog": "Dense thick fog, heavy mist, very low visibility haze",
        },
    },
    # [정적 3] 도로 종류 (1차 대분류)
    "road_category": {
        "type": "choice",
        "instructions": "Select the road environment type.",
        "criteria": {
            "highway_rural": "Highway, expressway, freeway, rural 2-lane road, country road, national road",
            "urban": "Urban city street, downtown avenue, city boulevard, city alley",
            "other": "Parking lot, apartment complex, rest area, airport rental facility exit",
        },
    },
    # [객체 4] 사고 당사자 관계
    "party_relation": {
        "type": "choice",
        "instructions": "Select the main road users visible.",
        "criteria": {
            "car_to_car": "Cars, SUVs, semi-trucks, trucks, or buses",
            "car_to_person": "Pedestrian or person walking or crossing the road",
            "car_to_two_wheeler": "Motorcycle, scooter, or bicycle rider",
            "single_other": "Animal or fallen debris obstacle alone",
        },
    },
    # [공간 5] 사고 장소
    "accident_location": {
        "type": "choice",
        "instructions": "Select the road location feature.",
        "criteria": {
            "intersection_signal": "Signalized intersection with red/green traffic light",
            "intersection_no_signal": "Unsignalized intersection or roundabout",
            "crosswalk": "Pedestrian crosswalk, zebra crossing stripes, yellow pedestrian crossing sign",
            "straight_general": "Straight road, highway lane, curve, bridge, or tunnel",
        },
    },
    # [동적 6-사] 진행 방향 / 움직임
    "ego_maneuver": {
        "type": "choice",
        "instructions": "Select the main vehicle movement direction.",
        "criteria": {
            "straight": "Driving forward, straight traffic flow, maintaining lane",
            "left_turn": "Turning left or making a U-turn",
            "right_turn": "Turning right",
            "lane_change": "Lane change, swerving, spinning out sideways, or crossing yellow centerline into opposite lane",
            "stop_reverse": "Backing up in reverse or stationary parked car",
        },
    },
    # [동적 6-가~바] 핵심 사고·위반 유형
    "violation_category": {
        "type": "choice",
        "instructions": "Select the driving incident or violation.",
        "criteria": {
            "signal_violation": "Red light violation, signal disobedience, intersection collision, crash inside intersection",
            "centerline_violation": "Crossing yellow centerline, opposite-lane bypass, oncoming lane detour around crash or warning triangle",
            "lane_change_cutin": "Sudden lane change, spinning sideways across lanes, swerving cut-in, loss of control",
            "rear_end_safe_distance": "Rear-end collision, stopped semi-trucks or damaged cars blocking travel lane, crash blockage, pileup",
            "pedestrian_conflict": "Pedestrian collision, pedestrian struck, knocked down, lying on road, crosswalk hit-and-run, jaywalking conflict",
            "normal_driving": "Normal unobstructed smooth traffic flow, routine driving, maintaining lane discipline",
        },
    },
}

# 6줄 구조화 VLM 출력에서 항목별 해당 섹션 텍스트만 추출하기 위한 매핑
# (Gemma3/Qwen3 계열이 **1) Lighting:** 또는 1. Lighting: 형태로 마크다운 강조를 넣더라도 안전하게 분리)
SECTION_PATTERNS: dict[str, list[str]] = {
    "time_of_day": [r"(?:\*{1,2})?\s*1[).]\s*(?:\*{1,2})?\s*Lighting\s*(?:\*{1,2})?\s*:\s*(?:\*{1,2})?(.*)"],
    "weather_road": [r"(?:\*{1,2})?\s*2[).]\s*(?:\*{1,2})?\s*Road\s*&\s*Weather\s*(?:\*{1,2})?\s*:\s*(?:\*{1,2})?(.*)"],
    "road_category": [r"(?:\*{1,2})?\s*3[).]\s*(?:\*{1,2})?\s*Road\s*Type\s*(?:\*{1,2})?\s*:\s*(?:\*{1,2})?(.*)"],
    "party_relation": [r"(?:\*{1,2})?\s*4[).]\s*(?:\*{1,2})?\s*Objects\s*(?:\*{1,2})?\s*:\s*(?:\*{1,2})?(.*)"],
    "accident_location": [r"(?:\*{1,2})?\s*5[).]\s*(?:\*{1,2})?\s*Road\s*Feature\s*(?:\*{1,2})?\s*:\s*(?:\*{1,2})?(.*)"],
    "ego_maneuver": [r"(?:\*{1,2})?\s*6[).]\s*(?:\*{1,2})?\s*Sequence\s*&\s*Incident\s*(?:\*{1,2})?\s*:\s*(?:\*{1,2})?([\s\S]*)"],
    "violation_category": [r"(?:\*{1,2})?\s*6[).]\s*(?:\*{1,2})?\s*Sequence\s*&\s*Incident\s*(?:\*{1,2})?\s*:\s*(?:\*{1,2})?([\s\S]*)"],
}

# 2차 계층형 세부 분류 질문 (Stage 1 결과에 따라 조건부 실행)
STAGE2_ROAD_DETAIL: dict[str, dict[str, Any]] = {
    "highway_rural": {
        "type": "choice",
        "instructions": "Specifically what kind of non-urban road is it?",
        "criteria": {
            "expressway_highway": "Multi-lane highway or expressway with barrier/divider",
            "national_2lane": "2-lane or 4-lane national/local road",
            "rural_unpaved": "Narrow rural road without centerline or unpaved farm road",
        },
    },
    "urban": {
        "type": "choice",
        "instructions": "Specifically how wide is this city road?",
        "criteria": {
            "wide_6plus": "Wide city boulevard (6 or more lanes)",
            "medium_4lane": "4-lane city road",
            "narrow_2lane": "2-lane city road",
            "alley_no_centerline": "Narrow alley or side street with no centerline",
        },
    },
    "other": {
        "type": "choice",
        "instructions": "Specifically what kind of private or special road area is it?",
        "criteria": {
            "parking_apartment": "Parking lot or apartment complex road",
            "rest_campus_factory": "Rest area, gas station, campus, or factory compound",
        },
    },
}

STAGE2_ACCIDENT_SEVERITY: dict[str, Any] = {
    "type": "noul",
    "instructions": "Does the description report an actual collision, crash, overturned vehicle, or blocked accident scene?",
    "criteria": {
        "true": "Yes, a traffic accident, crash, collision, or accident scene is present",
        "false": "No, normal driving without any crash or accident scene",
    },
}


# [Step B-3] ModernBERT 부정문 취약성 보완: 6번 줄에서 VLM이 명시적으로 무사고/정상 흐름을 선언한 경우 정상 주행으로 게이팅
EXPLICIT_NO_INCIDENT_PATTERNS: list[str] = [
    r"\bnormal\s+(?:unobstructed\s+)?(?:driving|traffic\s+flow)\b",
    r"\bno\s+(?:visible\s+)?(?:collision|crash|accident|incident|violation)(?:\s+or\s+(?:violation|obstruction|blockage|collision|crash))?\s*(?:is\s+)?(?:visible|evident|detected|observed|present|occurred)\b",
    r"\bthere\s+(?:is|are)\s+no\s+(?:visible\s+)?(?:collision|crash|accident|incident|violation|evidence\s+of\s+(?:a\s+)?(?:crash|collision|accident|obstruction|violation))\b",
    r"\bno\s+evidence\s+of\s+(?:a\s+)?(?:crash|collision|accident|obstruction|violation)\b",
]


class ChecklistJudge:
    """Laya System 1 모델을 사용해 2단계 계층형(Cascading) 교통사고 체크리스트를 초저지연 판정합니다."""

    def __init__(self, preload: bool = False):
        self._router = None
        if preload:
            self._ensure_loaded()

    def _ensure_loaded(self):
        if self._router is None:
            from laya import Router
            rev = LAYA_REVISION.strip() if LAYA_REVISION and LAYA_REVISION.strip().lower() != "latest" else None
            self._router = Router(preload=True, revision=rev)

    @staticmethod
    def _is_explicit_no_incident(section6_text: str) -> bool:
        """6번 줄(Sequence & Incident)이 명시적으로 정상 주행 또는 무사고·무위반을 결론 내린 경우 True."""
        return any(re.search(pat, section6_text, flags=re.IGNORECASE) for pat in EXPLICIT_NO_INCIDENT_PATTERNS)

    @staticmethod
    def _extract_choice(item: Any) -> tuple[str | None, float]:
        if isinstance(item, dict):
            choice = item.get("choice")
            conf = float(item.get("answer_confidence") or item.get("confidence") or 0.0)
            return choice, round(conf, 4)
        return None, 0.0

    @staticmethod
    def _extract_noul(item: Any) -> float:
        if isinstance(item, dict) and isinstance(item.get("noul"), (int, float)):
            return round(float(item["noul"]), 4)
        return 0.0

    @staticmethod
    def _extract_scoped_text(video_description: str, key: str) -> str:
        """VLM이 6줄 구조화 포맷으로 출력한 경우 해당 항목의 문장만 추출해 타 항목 문맥 간섭을 차단합니다."""
        patterns = SECTION_PATTERNS.get(key, [])
        for pat in patterns:
            m = re.search(pat, video_description, flags=re.IGNORECASE)
            if m:
                extracted = re.sub(r"\s+", " ", m.group(1)).strip().strip("*").strip()
                if extracted:
                    return extracted
        return video_description

    def evaluate(
        self,
        video_description: str,
        threshold: float = LAYA_CONFIDENCE_THRESHOLD,
    ) -> dict[str, Any]:
        """1단계(핵심 7개 항목 — 섹션 분리 스코핑 지원) + 2단계(조건부 세부 분류) 계층형 체크리스트 판정을 수행합니다."""
        self._ensure_loaded()
        full_state = {"traffic_video_description": video_description}

        # Stage 1: 각 질문에 해당하는 섹션 텍스트가 파싱되면 해당 텍스트만 주입(타 섹션 단어 간섭 원천 차단)
        normalized: dict[str, Any] = {}
        confidences: dict[str, float] = {}
        raw_stage1_answers: dict[str, Any] = {}

        for key, qdef in STAGE1_QUESTIONS.items():
            scoped_text = self._extract_scoped_text(video_description, key)
            res = self._router.predict(state={"observation": scoped_text}, questions={key: qdef})
            ans = res.get("answers", {}) if isinstance(res, dict) else {}
            raw_stage1_answers[key] = ans.get(key)
            val, conf = self._extract_choice(ans.get(key))
            normalized[key] = val
            confidences[key] = conf

        # [Step B-3] 6번 줄 명시적 무사고/정상 주행 선언 가드 (ModernBERT 부정문 오판 차단)
        sec6_text = self._extract_scoped_text(video_description, "violation_category")
        explicit_normal_guard = self._is_explicit_no_incident(sec6_text)
        if explicit_normal_guard:
            normalized["violation_category"] = "normal_driving"

        # Stage 2: 1단계 도로 대분류 결과에 따른 2단계 세부 분류 + 사고 발생 여부(noul, 6번 줄 스코핑)
        stage2_questions: dict[str, dict[str, Any]] = {
            "has_accident_scene": STAGE2_ACCIDENT_SEVERITY,
        }
        road_cat = normalized.get("road_category")
        if road_cat in STAGE2_ROAD_DETAIL:
            stage2_questions["road_detail"] = STAGE2_ROAD_DETAIL[road_cat]

        stage2_state = {"observation": sec6_text} if len(stage2_questions) == 1 else full_state
        raw_stage2 = self._router.predict(state=stage2_state, questions=stage2_questions)
        ans2 = raw_stage2.get("answers", {}) if isinstance(raw_stage2, dict) else {}

        if "road_detail" in ans2:
            rd_val, rd_conf = self._extract_choice(ans2.get("road_detail"))
            normalized["road_detail"] = rd_val
            confidences["road_detail"] = rd_conf
        else:
            normalized["road_detail"] = None
            confidences["road_detail"] = 0.0

        acc_prob = self._extract_noul(ans2.get("has_accident_scene"))
        normalized["has_accident_scene"] = False if explicit_normal_guard else (acc_prob >= threshold)
        confidences["has_accident_scene_prob"] = acc_prob
        normalized["explicit_normal_guard"] = explicit_normal_guard

        return {
            "normalized": normalized,
            "confidences": confidences,
            "raw": {
                "stage1": {"answers": raw_stage1_answers},
                "stage2": raw_stage2,
            },
        }
