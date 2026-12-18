import pytest

from src.stage2_checklist.judge import ChecklistJudge
from src.stage3_db.query_builder import execute_checklist_query


def test_extract_scoped_text_variants():
    plain = (
        "1) Lighting: Bright daylight.\n"
        "2) Road & Weather: Wet rainy road.\n"
        "3) Road Type: Rural 2-lane road.\n"
        "4) Objects: Cars, SUVs.\n"
        "5) Road Feature: Curve.\n"
        "6) Sequence & Incident: First sentence.\nSecond sentence."
    )
    assert ChecklistJudge._extract_scoped_text(plain, "time_of_day") == "Bright daylight."
    assert ChecklistJudge._extract_scoped_text(plain, "weather_road") == "Wet rainy road."
    assert ChecklistJudge._extract_scoped_text(plain, "violation_category") == "First sentence. Second sentence."

    markdown_and_dots = (
        "**1. Lighting:** Night with streetlights.\n"
        "**2) Road & Weather**: Snow or ice covered road.\n"
        "3. **Road Type:** Expressway or highway.\n"
        "4) **Objects:** Semi-trucks.\n"
        "5. Road Feature: Straight highway/road.\n"
        "**6) Sequence & Incident:** Normal unobstructed driving straight."
    )
    assert ChecklistJudge._extract_scoped_text(markdown_and_dots, "time_of_day") == "Night with streetlights."
    assert ChecklistJudge._extract_scoped_text(markdown_and_dots, "weather_road") == "Snow or ice covered road."
    assert ChecklistJudge._extract_scoped_text(markdown_and_dots, "road_category") == "Expressway or highway."
    assert ChecklistJudge._extract_scoped_text(markdown_and_dots, "party_relation") == "Semi-trucks."
    assert ChecklistJudge._extract_scoped_text(markdown_and_dots, "accident_location") == "Straight highway/road."
    assert ChecklistJudge._extract_scoped_text(markdown_and_dots, "ego_maneuver") == "Normal unobstructed driving straight."


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Normal unobstructed driving straight", True),
        ("A pedestrian is entering a pedestrian crosswalk against a red light signal; no collision or violation is visible.", True),
        ("There is no evidence of a crash.", True),
        ("normal traffic flow", True),
        ("At t=12.2s, an SUV spins out, blocking the right lane.", False),
        ("A pickup truck runs a red light and enters the intersection.", False),
        ("At t=14.8s, a car swerves abruptly, exhibiting sudden lane change/loss of control.", False),
    ],
)
def test_explicit_no_incident_guard(text: str, expected: bool):
    assert ChecklistJudge._is_explicit_no_incident(text) is expected


def test_laya_regression_case1_wet_pavement_centerline(judge, db_engine):
    desc = (
        "1) Lighting: Bright daylight.\n"
        "2) Road & Weather: Wet pavement, overcast sky.\n"
        "3) Road Type: Rural 2-lane road.\n"
        "4) Objects: Cars, motorcycles, bus.\n"
        "5) Road Feature: Straight road.\n"
        "6) Sequence & Incident: Damaged cars block the right lane and the camera car crosses the yellow centerline into the oncoming lane."
    )
    chk = judge.evaluate(desc)
    qry = execute_checklist_query(chk, engine=db_engine)
    n = chk["normalized"]
    codes = [r["chart_code"] for r in qry["matched_records"]]
    assert n["weather_road"] == "wet_rain"
    assert n["violation_category"] == "centerline_violation"
    assert "차301" in codes


def test_laya_regression_case2_maintaining_lane_discipline(judge, db_engine):
    desc = (
        "1) Lighting: Bright daylight.\n"
        "2) Road & Weather: Snow-covered road with visible tire tracks.\n"
        "3) Road Type: Expressway highway.\n"
        "4) Objects: Semi-trucks, cars.\n"
        "5) Road Feature: Straight highway.\n"
        "6) Sequence & Incident: Normal traffic flow, vehicles maintaining lane discipline."
    )
    chk = judge.evaluate(desc)
    qry = execute_checklist_query(chk, engine=db_engine)
    n = chk["normalized"]
    assert n["ego_maneuver"] == "straight"
    assert n["violation_category"] == "normal_driving"
    assert all(not r["is_accident_case"] for r in qry["matched_records"])


def test_laya_regression_case3_suv_spin_and_truck_blockage(judge, db_engine):
    desc = (
        "1) Lighting: Bright daylight.\n"
        "2) Road & Weather: Snow and ice covered highway.\n"
        "3) Road Type: Multi-lane expressway highway.\n"
        "4) Objects: Black SUV and stopped semi-trucks.\n"
        "5) Road Feature: Straight highway.\n"
        "6) Sequence & Incident: A black SUV spins sideways across the snowy lanes and stopped semi-trucks block the highway causing a rear-end collision hazard."
    )
    chk = judge.evaluate(desc)
    qry = execute_checklist_query(chk, engine=db_engine)
    n = chk["normalized"]
    codes = [r["chart_code"] for r in qry["matched_records"]]
    assert n["violation_category"] in ("rear_end_safe_distance", "lane_change_cutin")
    assert any(c in ("차501", "차252") for c in codes)


def test_laya_regression_case4_crosswalk_normal_no_cha229(judge, db_engine):
    desc = (
        "1) Lighting: Night with streetlights.\n"
        "2) Road & Weather: Dry sunny road.\n"
        "3) Road Type: Urban city street.\n"
        "4) Objects: Cars, pedestrians.\n"
        "5) Road Feature: Pedestrian crosswalk with yellow pedestrian crossing sign.\n"
        "6) Sequence & Incident: Normal unobstructed driving straight."
    )
    chk = judge.evaluate(desc)
    qry = execute_checklist_query(chk, engine=db_engine)
    n = chk["normalized"]
    codes = [r["chart_code"] for r in qry["matched_records"]]
    assert n["accident_location"] == "crosswalk"
    assert n["violation_category"] == "normal_driving"
    assert "차229" not in codes
    assert all(not r["is_accident_case"] for r in qry["matched_records"])


def test_laya_regression_case5_pedestrian_struck(judge, db_engine):
    desc = (
        "1) Lighting: Night with streetlights.\n"
        "2) Road & Weather: Wet rainy road.\n"
        "3) Road Type: Urban city street.\n"
        "4) Objects: Cars, SUVs, pedestrians.\n"
        "5) Road Feature: Pedestrian crosswalk.\n"
        "6) Sequence & Incident: A pedestrian is struck and knocked down by an SUV at the crosswalk."
    )
    chk = judge.evaluate(desc)
    qry = execute_checklist_query(chk, engine=db_engine)
    n = chk["normalized"]
    codes = [r["chart_code"] for r in qry["matched_records"]]
    assert n["violation_category"] == "pedestrian_conflict"
    assert any(c.startswith("보") for c in codes)


def test_laya_regression_case6_fallback_preserves_violation(judge, db_engine):
    desc = (
        "1) Lighting: Bright daylight.\n"
        "2) Road & Weather: Dry sunny road.\n"
        "3) Road Type: Urban city street.\n"
        "4) Objects: Pedestrian walking beside the road.\n"
        "5) Road Feature: Straight highway/road.\n"
        "6) Sequence & Incident: A vehicle crosses the yellow centerline into the oncoming lane."
    )
    chk = judge.evaluate(desc)
    qry = execute_checklist_query(chk, engine=db_engine)
    n = chk["normalized"]
    codes = [r["chart_code"] for r in qry["matched_records"]]
    assert n["party_relation"] == "car_to_person"
    assert n["violation_category"] == "centerline_violation"
    assert qry["matched_level"] == 5
    assert codes == ["차301"]


def test_laya_regression_case7_explicit_normal_guard_07(judge, db_engine):
    desc = (
        "1) Lighting: Bright daylight.\n"
        "2) Road & Weather: Dry sunny road.\n"
        "3) Road Type: Urban city street.\n"
        "4) Objects: Cars, SUVs, pedestrians.\n"
        "5) Road Feature: Signalized intersection.\n"
        "6) Sequence & Incident: A pedestrian is entering a pedestrian crosswalk against a red light signal; no collision or violation is visible."
    )
    chk = judge.evaluate(desc)
    qry = execute_checklist_query(chk, engine=db_engine)
    n = chk["normalized"]
    assert n["violation_category"] == "normal_driving"
    assert n["explicit_normal_guard"] is True
    assert n["has_accident_scene"] is False
    assert all(not r["is_accident_case"] for r in qry["matched_records"])
