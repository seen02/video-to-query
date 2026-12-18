# Holdout 평가셋 12편 정답지 검수 가이드

> **목적:** Phase 3(데스크탑 `gemma3:12b` 최종 평가)와 Phase 4(Laya 파인튜닝 검증)에 사용할 **`holdout` 12편**의 정답지 초안([ground_truth_holdout.json](../ground_truth_holdout.json)) 검수 문서입니다.  
> **상태:** `draft` (프리뷰 시각 확인 기반 초안 생성 완료 → **사용자 최종 확인 후 `review_status`를 `verified`로 변경**)

---

## 1. 한눈에 보는 Holdout 12편 구성 요약

| 번호 | 구분 | 영상명 (라이선스 · 길이) | 핵심 환경 | 초안 당사자 · 장소 · 위반유형 | 집중 검수 포인트 |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **09** | 사고 | `09_highway_multi_rearend.webm` (`PD`, `30.1s`) | 낮 · 맑음 · 고속도로 | `car_to_car` · `straight_general` · `rear_end_safe_distance` | 24초경 좌측 다중 추돌 정체; 자차 방향(`straight` vs `lane_change`) |
| **10** | 사고 | `10_roadside_van_rearend.webm` (`PD`, `42.6s`) | 낮 · 맑음 · 시내 | `car_to_car` · `straight_general` · `rear_end_safe_distance` | 5.5초경 흰색 승합차 도로변 추돌(주변 보행자는 비당사자) |
| **11** | 사고 | `11_highway_lane_divider_crash.webm` (`PD`, `21.4s`) | 낮 · 맑음 · 고속도로 | `car_to_car`/`single_other` · `straight_general` · `lane_change_cutin` | 4.2초경 분기점 분리대 고속 충돌; 당사자 유형 |
| **12** | 사고 | `12_teslacam_airborne_crash.webm` (`PD`, `29.0s`) | 낮 · 맑음 · 고속도로 | `car_to_car` · `straight_general` · `lane_change_cutin`/`rear_end` | 17.3초경 공중 전복 및 타이어 이탈; 위반유형 |
| **13** | 사고 | `13_pedestrian_hit_and_run_night.webm` (`PD`, `7.7s`) | 야간(등) · 맑음 · 시내 | `car_to_person` · `straight_general` · `pedestrian_conflict` | 1.5~2.9초경 보행자 직접 충격(흑백 야간 CCTV) |
| **14** | 사고 | `14_night_centerline_swerve_crash.webm` (`PD`, `11.3s`) | 야간(등) · 맑음 · 시내 | `car_to_car` · `straight_general` · `centerline_violation`/`lane_change` | 2.2초경 황색 중앙선 침범; 하단 Nest UI 오버레이 |
| **15** | 사고 | `15_dusk_boulevard_pileup.webm` (`CC BY-SA 3.0`, `14.3s`) | 황혼 · 맑음 · 시내/시외 | `car_to_car` · `straight_general` · `rear_end_safe_distance` | 해질녘 4중 추돌; 도로종류(`urban` vs `highway_rural`) |
| **16** | 사고 | `16_motorcycle_van_collision.webm` (`PD`, `37.8s`) | 낮 · 맑음 · 시내 | `car_to_two_wheeler` · `intersection_signal`/`crosswalk` · `lane_change`/`signal` | 1.5~3.0초경 이륜차-승합차 측면 충돌; 위반유형 |
| **17** | 정상 | `17_motorway_fog_normal.mpg` (`CC BY-SA 4.0`, `5.0s`) | 낮 · **안개** · 고속도로 | `car_to_car` · `straight_general` · `normal_driving` | `fog` 날씨 유일 표본 (352×288 저해상도 5초 클립) |
| **18** | 정상 | `18_crosswalk_flashing_normal.webm` (`CC BY-SA 4.0`, `13.1s`) | 낮 · 맑음 · 시내 | `car_to_person`/`car_to_car` · `crosswalk` · `normal_driving` | 점멸 횡단보도 앞 정상 정지·보행자 횡단 대기 |
| **19** | 정상 | `19_city_signal_lights_normal.webm` (`CC BY 4.0`, `12.8s`) | 황혼/낮 · 맑음/젖음 · 시내 | `car_to_car`/`car_to_person` · `intersection_signal` · `normal_driving` | 신호등 LED(녹→황→적) 변화, 시간대·노면 상태 확인 |
| **20** | 정상 | `20_city_street_traffic_normal.webm` (`CC BY 3.0`, `18.7s`) | 낮 · 맑음 · 시내 | `car_to_car`/`person`/`two_wheeler` · `straight_general` · `normal_driving` | 시내 버스·보행자·자전거 통행 (시작/끝 페이드 흑백 프레임) |

---

## 2. 영상별 3×2 프리뷰 및 초안 라벨

### 09. 고속도로 다중 추돌 정체 (`사고`)
![09_preview](./09_highway_multi_rearend_preview.jpg)
- `time_of_day`: `day` | `weather_road`: `clear` | `road_category`: `highway_rural`
- `party_relation`: `car_to_car` | `accident_location`: `straight_general` | `ego_maneuver`: `["straight", "lane_change"]` | `violation_category`: `rear_end_safe_distance`

### 10. 시내 도로변 승합차 후미 추돌 (`사고`)
![10_preview](./10_roadside_van_rearend_preview.jpg)
- `time_of_day`: `day` | `weather_road`: `clear` | `road_category`: `urban`
- `party_relation`: `car_to_car` | `accident_location`: `straight_general` | `ego_maneuver`: `straight` | `violation_category`: `rear_end_safe_distance`

### 11. 고속도로 차로 분리대 고속 충돌 (`사고`)
![11_preview](./11_highway_lane_divider_crash_preview.jpg)
- `time_of_day`: `day` | `weather_road`: `clear` | `road_category`: `highway_rural`
- `party_relation`: `["car_to_car", "single_other"]` | `accident_location`: `straight_general` | `ego_maneuver`: `["lane_change", "straight"]` | `violation_category`: `lane_change_cutin`

### 12. 고속도로 타이어 이탈 차량 전복 (`사고`)
![12_preview](./12_teslacam_airborne_crash_preview.jpg)
- `time_of_day`: `day` | `weather_road`: `clear` | `road_category`: `highway_rural`
- `party_relation`: `car_to_car` | `accident_location`: `straight_general` | `ego_maneuver`: `["lane_change", "straight"]` | `violation_category`: `["lane_change_cutin", "rear_end_safe_distance"]`

### 13. 야간 시내도로 보행자 뺑소니 충격 (`사고`)
![13_preview](./13_pedestrian_hit_and_run_night_preview.jpg)
- `time_of_day`: `night_lit` | `weather_road`: `clear` | `road_category`: `urban`
- `party_relation`: `car_to_person` | `accident_location`: `straight_general` | `ego_maneuver`: `straight` | `violation_category`: `pedestrian_conflict`

### 14. 야간 시내 2차로 중앙선 침범 급회피 충돌 (`사고`)
![14_preview](./14_night_centerline_swerve_crash_preview.jpg)
- `time_of_day`: `night_lit` | `weather_road`: `clear` | `road_category`: `urban`
- `party_relation`: `car_to_car` | `accident_location`: `straight_general` | `ego_maneuver`: `lane_change` | `violation_category`: `["centerline_violation", "lane_change_cutin"]`

### 15. 황혼 간선대로 4중 추돌 현장 (`사고`)
![15_preview](./15_dusk_boulevard_pileup_preview.jpg)
- `time_of_day`: `dusk_dawn` | `weather_road`: `clear` | `road_category`: `["urban", "highway_rural"]`
- `party_relation`: `car_to_car` | `accident_location`: `straight_general` | `ego_maneuver`: `straight` | `violation_category`: `rear_end_safe_distance`

### 16. 주간 교차로 이륜차-승합차 충돌 (`사고`)
![16_preview](./16_motorcycle_van_collision_preview.jpg)
- `time_of_day`: `day` | `weather_road`: `clear` | `road_category`: `urban`
- `party_relation`: `car_to_two_wheeler` | `accident_location`: `["intersection_signal", "crosswalk"]` | `ego_maneuver`: `["straight", "lane_change"]` | `violation_category`: `["lane_change_cutin", "signal_violation"]`

### 17. 안개 고속도로 정상 주행 (`정상`)
![17_preview](./17_motorway_fog_normal_preview.jpg)
- `time_of_day`: `day` | `weather_road`: `fog` | `road_category`: `highway_rural`
- `party_relation`: `car_to_car` | `accident_location`: `straight_general` | `ego_maneuver`: `straight` | `violation_category`: `normal_driving`

### 18. 주간 시내 점멸 횡단보도 정상 정지 (`정상`)
![18_preview](./18_crosswalk_flashing_normal_preview.jpg)
- `time_of_day`: `day` | `weather_road`: `clear` | `road_category`: `urban`
- `party_relation`: `["car_to_person", "car_to_car"]` | `accident_location`: `crosswalk` | `ego_maneuver`: `["straight", "stop_reverse"]` | `violation_category`: `normal_driving`

### 19. 시내 신호 교차로 정상 통행 (`정상`)
![19_preview](./19_city_signal_lights_normal_preview.jpg)
- `time_of_day`: `["dusk_dawn", "day"]` | `weather_road`: `["clear", "wet_rain"]` | `road_category`: `urban`
- `party_relation`: `["car_to_car", "car_to_person"]` | `accident_location`: `intersection_signal` | `ego_maneuver`: `straight` | `violation_category`: `normal_driving`

### 20. 주간 시내도로 대중교통 정상 통행 (`정상`)
![20_preview](./20_city_street_traffic_normal_preview.jpg)
- `time_of_day`: `day` | `weather_road`: `clear` | `road_category`: `urban`
- `party_relation`: `["car_to_car", "car_to_person", "car_to_two_wheeler"]` | `accident_location`: `straight_general` | `ego_maneuver`: `straight` | `violation_category`: `normal_driving`
