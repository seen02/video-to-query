from typing import Any
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from src.stage3_db.models import TrafficAccidentCase, get_engine


def build_traffic_query(normalized: dict[str, Any], level: int = 1):
    """[3단계] Laya 체크리스트 판정 결과를 바탕으로 단계별 SQLAlchemy 동적 SELECT 쿼리를 조립합니다.

    [Step B-2 정합성 보강] 모든 완화 단계에서 violation_category 조건을 유지하여,
    예측된 위반 유형과 무관한 도표가 우연히 매칭되는 서술-조회 불일치를 차단합니다.
    - 사고 여부 게이팅: violation_category == 'normal_driving'이면 정상 주행 참고 자료(is_accident_case=False)만 조회.
    - level 1 (완전 정밀): is_accident_case + party_relation + road_category + accident_location + violation_category
    - level 2 (도로종류 완화): is_accident_case + party_relation + accident_location + violation_category
    - level 3 (장소 완화, 도로종류·위반 유지): is_accident_case + party_relation + road_category + violation_category
    - level 4 (핵심 매칭): is_accident_case + party_relation + violation_category
    - level 5 (위반 단독 보존): is_accident_case + violation_category
    """
    stmt = select(TrafficAccidentCase)

    party = normalized.get("party_relation")
    loc = normalized.get("accident_location")
    viol = normalized.get("violation_category")
    road = normalized.get("road_category")

    is_normal_only = viol == "normal_driving"
    stmt = stmt.where(TrafficAccidentCase.is_accident_case.is_(not is_normal_only))

    if viol:
        stmt = stmt.where(TrafficAccidentCase.violation_category == viol)

    if level <= 4 and party:
        stmt = stmt.where(TrafficAccidentCase.party_relation == party)

    if level == 1:
        if road:
            stmt = stmt.where(TrafficAccidentCase.road_category == road)
        if loc:
            stmt = stmt.where(TrafficAccidentCase.accident_location == loc)
    elif level == 2:
        if loc:
            stmt = stmt.where(TrafficAccidentCase.accident_location == loc)
    elif level == 3:
        if road:
            stmt = stmt.where(TrafficAccidentCase.road_category == road)

    return stmt


def compile_sql_string(stmt, engine=None) -> str:
    engine = engine or get_engine()
    compiled = stmt.compile(
        dialect=engine.dialect,
        compile_kwargs={"literal_binds": True},
    )
    return str(compiled)


def execute_checklist_query(
    checklist_output: dict[str, Any],
    interest: str = "보험/과실비율",
    engine=None,
) -> dict[str, Any]:
    """[4단계] PostgreSQL 교통사고 참조 DB(`traffic_accident_cases`)에서 최적의 과실비율·법령·판례 자료를 조회합니다."""
    engine = engine or get_engine()
    normalized = checklist_output["normalized"]

    sql_history: list[str] = []
    matched_records: list[TrafficAccidentCase] = []
    matched_level = 1

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as session:
        for lvl in (1, 2, 3, 4, 5):
            stmt = build_traffic_query(normalized, level=lvl)
            sql_str = compile_sql_string(stmt, engine=engine)
            if lvl == 1:
                sql_history.append(sql_str)
            else:
                sql_history.append(f"-- [Fallback Level {lvl}]\n{sql_str}")

            records = list(session.scalars(stmt).all())
            if records:
                matched_records = records
                matched_level = lvl
                break

        result_list = [
            {
                "id": r.id,
                "chart_code": r.chart_code,
                "title": r.title,
                "is_accident_case": bool(r.is_accident_case),
                "party_relation": r.party_relation,
                "road_category": r.road_category,
                "accident_location": r.accident_location,
                "ego_maneuver": r.ego_maneuver,
                "violation_category": r.violation_category,
                "base_fault_ratio": r.base_fault_ratio,
                "env_modifiers": r.env_modifiers,
                "legal_basis": r.legal_basis,
                "criminal_insurance_guide": r.criminal_insurance_guide,
                "precedent_summary": r.precedent_summary,
            }
            for r in matched_records
        ]

    return {
        "interest_filter": interest,
        "matched_level": matched_level,
        "generated_sql": "\n\n".join(sql_history),
        "matched_records": result_list,
    }
