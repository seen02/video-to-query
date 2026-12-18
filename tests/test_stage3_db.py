from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from src.stage3_db.models import TrafficAccidentCase, get_engine, init_db_and_seed
from src.stage3_db.query_builder import execute_checklist_query


def test_seed_count_and_idempotency():
    engine = get_engine("sqlite:///:memory:")
    init_db_and_seed(engine)
    init_db_and_seed(engine)

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as session:
        total = session.scalar(select(func.count(TrafficAccidentCase.id)))
        accident_count = session.scalar(
            select(func.count(TrafficAccidentCase.id)).where(TrafficAccidentCase.is_accident_case.is_(True))
        )
        normal_count = session.scalar(
            select(func.count(TrafficAccidentCase.id)).where(TrafficAccidentCase.is_accident_case.is_(False))
        )
    assert total == 14
    assert accident_count == 12
    assert normal_count == 2


def test_normal_driving_gating_excludes_accident_charts(db_engine):
    chk = {
        "normalized": {
            "party_relation": "car_to_car",
            "road_category": "urban",
            "accident_location": "intersection_signal",
            "violation_category": "normal_driving",
        }
    }
    res = execute_checklist_query(chk, engine=db_engine)
    assert len(res["matched_records"]) >= 1
    assert all(not r["is_accident_case"] for r in res["matched_records"])
    assert all(r["chart_code"].startswith("정상") for r in res["matched_records"])


def test_level1_exact_matches(db_engine):
    cases = [
        (
            {
                "party_relation": "car_to_car",
                "road_category": "highway_rural",
                "accident_location": "straight_general",
                "violation_category": "centerline_violation",
            },
            "차301",
        ),
        (
            {
                "party_relation": "car_to_car",
                "road_category": "highway_rural",
                "accident_location": "straight_general",
                "violation_category": "rear_end_safe_distance",
            },
            "차501",
        ),
        (
            {
                "party_relation": "car_to_car",
                "road_category": "urban",
                "accident_location": "intersection_signal",
                "violation_category": "signal_violation",
            },
            "차201",
        ),
    ]
    for norm, expected_code in cases:
        res = execute_checklist_query({"normalized": norm}, engine=db_engine)
        assert res["matched_level"] == 1
        assert expected_code in [r["chart_code"] for r in res["matched_records"]]


def test_fallback_levels_preserve_violation_category(db_engine):
    # Level 2: road_category 완화 (highway_rural 대신 urban으로 요청해도 intersection_signal + signal_violation 유지)
    res_lvl2 = execute_checklist_query(
        {
            "normalized": {
                "party_relation": "car_to_car",
                "road_category": "highway_rural",
                "accident_location": "intersection_signal",
                "violation_category": "signal_violation",
            }
        },
        engine=db_engine,
    )
    assert res_lvl2["matched_level"] == 2
    assert all(r["violation_category"] == "signal_violation" for r in res_lvl2["matched_records"])

    # Level 3: accident_location 완화 (intersection_signal 대신 crosswalk -> road_category=urban + car_to_car + rear_end_safe_distance -> 차502)
    res_lvl3 = execute_checklist_query(
        {
            "normalized": {
                "party_relation": "car_to_car",
                "road_category": "urban",
                "accident_location": "crosswalk",
                "violation_category": "rear_end_safe_distance",
            }
        },
        engine=db_engine,
    )
    assert res_lvl3["matched_level"] == 3
    assert [r["chart_code"] for r in res_lvl3["matched_records"]] == ["차502"]

    # Level 5: party_relation 불일치 시에도 violation_category 단독 보존 (차301만 반환, 보122 차단)
    res_lvl5 = execute_checklist_query(
        {
            "normalized": {
                "party_relation": "car_to_person",
                "road_category": "urban",
                "accident_location": "straight_general",
                "violation_category": "centerline_violation",
            }
        },
        engine=db_engine,
    )
    assert res_lvl5["matched_level"] == 5
    assert [r["chart_code"] for r in res_lvl5["matched_records"]] == ["차301"]
