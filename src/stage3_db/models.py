from sqlalchemy import (
    Boolean,
    Column,
    Integer,
    String,
    Text,
    create_engine,
    inspect,
    select,
    text,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from src.config import DATABASE_URL

Base = declarative_base()


class TrafficAccidentCase(Base):
    """손해보험협회 과실비율 인정기준 및 도로교통법 기반 교통사고 참조 자료 저장소 (조회 전용)."""

    __tablename__ = "traffic_accident_cases"

    id = Column(Integer, primary_key=True, autoincrement=True)
    chart_code = Column(String(40), unique=True, nullable=False)       # 예: 차201, 차252, 보101 등
    title = Column(String(200), nullable=False)
    is_accident_case = Column(Boolean, nullable=False, default=True)   # True: 실제 사고 과실비율 도표 / False: 정상 주행 참고 기준
    party_relation = Column(String(50), nullable=False)                # car_to_car, car_to_person, car_to_two_wheeler, single_other
    road_category = Column(String(50), nullable=False)                 # highway_rural, urban, other, any
    accident_location = Column(String(50), nullable=False)             # intersection_signal, intersection_no_signal, crosswalk, straight_general
    ego_maneuver = Column(String(50), nullable=False)                  # straight, left_turn, right_turn, lane_change, stop_reverse, any
    violation_category = Column(String(60), nullable=False)            # signal_violation, centerline_violation, lane_change_cutin, rear_end_safe_distance, pedestrian_conflict, intersection_priority, normal_driving
    base_fault_ratio = Column(String(100), nullable=False)             # 기본 과실비율 (예: 질문자 0 : 상대방 100)
    env_modifiers = Column(Text, nullable=False)                       # 낮/밤·우천·결빙 등에 따른 가감 수정요소
    legal_basis = Column(Text, nullable=False)                         # 도로교통법 / 12대 중과실 근거 조항
    criminal_insurance_guide = Column(Text, nullable=False)            # 형사처벌·보험·공익신고 대응 가이드
    precedent_summary = Column(Text, nullable=False)                   # 핵심 판례 및 실무 해설


def get_engine(db_url: str | None = None):
    return create_engine(db_url or DATABASE_URL, echo=False)


def init_db_and_seed(engine=None, force_reseed: bool = False):
    """교통사고 참조 DB 테이블을 생성하고 대표 과실비율·법령 기준 데이터를 적재합니다."""
    engine = engine or get_engine()

    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS video_analysis_logs"))
        conn.execute(text("DROP TABLE IF EXISTS target_records"))
        if force_reseed:
            conn.execute(text("DROP TABLE IF EXISTS traffic_accident_cases"))
        else:
            # 기존 테이블에 is_accident_case 컬럼이 없으면 스키마 업그레이드를 위해 재생성 (PostgreSQL/SQLite 겸용)
            inspector = inspect(conn)
            if inspector.has_table("traffic_accident_cases"):
                col_names = {c["name"] for c in inspector.get_columns("traffic_accident_cases")}
                if "is_accident_case" not in col_names:
                    conn.execute(text("DROP TABLE traffic_accident_cases"))

    Base.metadata.create_all(engine)

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as session:
        existing = session.scalar(select(TrafficAccidentCase.id).limit(1))
        if existing is not None:
            return

        cases = [
            TrafficAccidentCase(
                chart_code="차201",
                title="신호기 있는 교차로: 녹색 직진 vs 적색 신호위반 충돌",
                party_relation="car_to_car",
                road_category="urban",
                accident_location="intersection_signal",
                ego_maneuver="straight",
                violation_category="signal_violation",
                base_fault_ratio="질문자(녹색 직진) 0 : 상대방(신호위반) 100",
                env_modifiers="야간/악천후 시 시야 불량으로 전방주시 현저한 과실이 명백할 경우 예외적으로 10% 가산 가능",
                legal_basis="도로교통법 제5조(신호 준수 의무), 교통사고처리특례법 제3조 제2항 제1호 (12대 중과실 - 신호위반)",
                criminal_insurance_guide="[형사] 인피 발생 시 종합보험 가입 여부와 무관하게 형사처벌 대상(형사합의 필요) / [보험] 100% 상대방 대물·대인 배상 / [공익신고] 안전신문고 신호위반 신고 가능",
                precedent_summary="신호를 신뢰하고 정상 진입한 직진 차량은 타 차량의 적색 신호위반 진입까지 예견·회피할 주의의무가 없다는 것이 확립된 판례입니다.",
            ),
            TrafficAccidentCase(
                chart_code="차205",
                title="신호기 있는 교차로: 직진 vs 비보호/신호위반 좌회전 충돌",
                party_relation="car_to_car",
                road_category="urban",
                accident_location="intersection_signal",
                ego_maneuver="left_turn",
                violation_category="signal_violation",
                base_fault_ratio="좌회전 차량 80~100 : 맞은편 직진 차량 0~20",
                env_modifiers="야간(가로등 없음)·빗길 시 직진차 전조등 미점등 또는 과속(20km/h 초과) 시 직진차 10~20% 가산",
                legal_basis="도로교통법 제25조(교차로 통행방법), 제5조(신호 준수)",
                criminal_insurance_guide="[보험] 비보호 좌회전은 녹색 신호 시에도 직진 차량 통행을 방해하면 안 됨(기본 80:20, 적색 신호 시 100:0 중과실)",
                precedent_summary="녹색 신호 비보호 좌회전 중 맞은편 직진 차량과 충돌 시 좌회전 차량의 우선순위 양보 의무 위반을 중하게 봅니다.",
            ),
            TrafficAccidentCase(
                chart_code="차229",
                title="신호기 없는 교차로: 동일 폭 도로 직진 대 직진 충돌",
                is_accident_case=True,
                party_relation="car_to_car",
                road_category="urban",
                accident_location="intersection_no_signal",
                ego_maneuver="straight",
                violation_category="intersection_priority",
                base_fault_ratio="좌측 진입차 60 : 우측 진입차 40 (선진입 시 변동)",
                env_modifiers="교차로 서행 불이행(10%), 야간/안개/빗길 시 전방주시 태만(10%) 가감 적용",
                legal_basis="도로교통법 제26조(교통정리가 없는 교차로에서의 양보운전)",
                criminal_insurance_guide="[보험] 선진입 여부 및 대로/소로 구분이 핵심 쟁점. 분쟁심의위원회 심의 시 진입 시점 0.5초 단위 블랙박스 분석 필수",
                precedent_summary="신호 없는 동폭 교차로에서는 우측 도로 진입 차량에게 우선권이 있으며, 명백히 먼저 진입한 차량이 우선합니다.",
            ),
            TrafficAccidentCase(
                chart_code="차252",
                title="일반도로·고속도로: 선행/후행 급차로 변경(진로변경) 충돌",
                party_relation="car_to_car",
                road_category="highway_rural",
                accident_location="straight_general",
                ego_maneuver="lane_change",
                violation_category="lane_change_cutin",
                base_fault_ratio="차로변경 차량 70 : 직진 차량 30 (실선/급차로변경 시 80~100)",
                env_modifiers="방향지시등(깜빡이) 미점등(+10%), 백색 실선 구간 차로변경(+10~20%), 고속도로·빗길 급차로변경 시 중과실 가산",
                legal_basis="도로교통법 제19조 제3항(진로변경 금지), 제38조(신호 의무), 실선 침범 시 제14조 제5항",
                criminal_insurance_guide="[보험] 차로변경 직전 30m 전 깜빡이 점등 여부 및 상대방 방어운전 가능 거리가 과실 10~20%를 좌우 / [공익신고] 칼치기·실선 위반 신고 대상",
                precedent_summary="직진 주행 차량의 바로 앞으로 급격히 끼어들어 회피가 불가능한 경우(칼치기/실선 변경) 차로변경 측 100% 과실이 인정됩니다.",
            ),
            TrafficAccidentCase(
                chart_code="차252-U",
                title="시내 다차로 도로: 차로 변경 및 합류 구간 측면 접촉 사고",
                party_relation="car_to_car",
                road_category="urban",
                accident_location="straight_general",
                ego_maneuver="lane_change",
                violation_category="lane_change_cutin",
                base_fault_ratio="차로변경 차량 70 : 직진 차량 30",
                env_modifiers="정체 구간 끼어들기, 방향지시등 불이행(+10%), 야간/우천 시야 불량 수정요소 검토",
                legal_basis="도로교통법 제19조 제3항(진로변경 방법)",
                criminal_insurance_guide="[보험] 측면 추돌 위치(앞범퍼 vs 뒷바퀴)에 따라 선행 변경 완료 여부 판단. 구상금 분쟁 빈발 유형",
                precedent_summary="시내 정체 도로에서 안전거리 확보 없이 대각선으로 무리하게 진입한 경우 차로변경 차량의 과실이 80% 이상으로 상향됩니다.",
            ),
            TrafficAccidentCase(
                chart_code="차301",
                title="중앙선 침범·역주행·반대차로 진입 정면/측면 충돌 사고",
                party_relation="car_to_car",
                road_category="highway_rural",
                accident_location="straight_general",
                ego_maneuver="straight",
                violation_category="centerline_violation",
                base_fault_ratio="정상 주행 차량 0 : 중앙선 침범/반대차로 진입 차량 100",
                env_modifiers="사고 현장 우회를 위한 경찰/안전요원 통제 하 반대차로 통행은 예외. 일반 주행 중 침범·역주행은 100% 과실",
                legal_basis="도로교통법 제13조 제3항(중앙선 침범 금지), 교통사고처리특례법 제3조 제2항 제2호 (12대 중과실 - 중앙선 침범)",
                criminal_insurance_guide="[형사] 인명 피해 시 12대 중과실 형사처벌 대상(면허 벌점 30점) / [보험] 피해 차량 무과실 원칙 / [특이사항] 전방 사고 우회 목적의 임시 역주행 시 서행·유도 준수 여부 확인",
                precedent_summary="황색 실선 중앙선을 넘어 반대 차로로 진입해 발생한 충돌은 불가항력적 장애물 회피가 아닌 한 침범 차량 100% 책임입니다.",
            ),
            TrafficAccidentCase(
                chart_code="차501",
                title="고속도로·자동차전용도로: 안전거리 미확보 및 전방주시 태만 후미 추돌",
                party_relation="car_to_car",
                road_category="highway_rural",
                accident_location="straight_general",
                ego_maneuver="straight",
                violation_category="rear_end_safe_distance",
                base_fault_ratio="선행 차량 0 : 후행 추돌 차량 100 (이유 없는 급제동 시 30:70)",
                env_modifiers="고속도로 야간·빗길·안개·블랙아이스 구간 감속 불이행 시 후행차 중과실, 선행차 2차 사고 시 비상등/삼각대 미설치 과실(20~40%) 가산",
                legal_basis="도로교통법 제19조 제1항(안전거리 확보), 제17조(감속 의무), 제66조(고장 등의 조치)",
                criminal_insurance_guide="[보험] 고속도로 다중 추돌 시 선행 정차 원인(정상 정체 vs 고장 방치 vs 급제동)에 따라 과실 분담 결정. 블랙박스 후방 영상 확보 필수",
                precedent_summary="고속도로 주행 중 전방 정체나 사고 차량을 뒤늦게 발견하고 추돌한 경우 후행 차량의 안전거리 미확보 및 전방주시 태만 책임을 무겁게 묻습니다.",
            ),
            TrafficAccidentCase(
                chart_code="차502",
                title="시내 일반도로: 정차·서행 중인 선행 차량 후미 추돌 사고",
                party_relation="car_to_car",
                road_category="urban",
                accident_location="straight_general",
                ego_maneuver="straight",
                violation_category="rear_end_safe_distance",
                base_fault_ratio="선행 차량 0 : 후행 추돌 차량 100",
                env_modifiers="선행 차량이 이유 없이 급제동한 경우 선행 30 : 후행 70, 빗길/눈길 제동거리 미확보 시 후행차 과실 유지",
                legal_basis="도로교통법 제19조 제1항(안전거리 확보 의무), 제48조(안전운전 의무)",
                criminal_insurance_guide="[보험] 경미 사고 시 대인 접수 및 과잉 보상 분쟁이 잦은 유형(마디모 프로그램 분석 신청 가능)",
                precedent_summary="정당한 이유(신호 대기, 보행자 회피 등)로 정차한 선행 차량을 추돌한 경우 후행 차량 100% 과실이 원칙입니다.",
            ),
            TrafficAccidentCase(
                chart_code="보101",
                title="신호기 있는 횡단보도: 보행자 녹색 신호 횡단 중 차량 충격",
                party_relation="car_to_person",
                road_category="urban",
                accident_location="crosswalk",
                ego_maneuver="straight",
                violation_category="pedestrian_conflict",
                base_fault_ratio="차량 100 : 보행자 0",
                env_modifiers="어린이·노인 보호구역(민식이법) 해당 시 가중 처벌, 야간/우천 시에도 차량 전방주시 의무 엄격 적용",
                legal_basis="도로교통법 제27조(보행자의 보호), 교통사고처리특례법 제3조 제2항 제6호 (12대 중과실 - 횡단보도 보행자 보호의무 위반)",
                criminal_insurance_guide="[형사] 12대 중과실로 종합보험 가입 여부와 무관하게 형사 입건(형사합의·공탁 검토 필수) / [보험] 차량 100% 배상",
                precedent_summary="신호등 있는 횡단보도에서 보행 신호에 따라 횡단하는 보행자를 충격한 경우 운전자의 일방 과실(100%) 및 형사책임이 성립합니다.",
            ),
            TrafficAccidentCase(
                chart_code="보115",
                title="신호기 없는 횡단보도 또는 우회전 횡단보도 보행자 사고",
                party_relation="car_to_person",
                road_category="urban",
                accident_location="crosswalk",
                ego_maneuver="right_turn",
                violation_category="pedestrian_conflict",
                base_fault_ratio="차량 100 : 보행자 0 (야간·급횡단 시 보행자 10% 예외)",
                env_modifiers="우회전 일시정지 의무 위반(개정 도로교통법 적용), 야간/빗길 어두운 복장 보행자 돌출 시 5~10% 참작 가능",
                legal_basis="도로교통법 제27조 제1항(보행자가 통행하려고 하는 때에도 일시정지 의무)",
                criminal_insurance_guide="[형사] 횡단보도 보행자 보호의무 위반 12대 중과실 적용 대상 / [공익신고] 우회전 일시정지 위반 범칙금·벌점 부과 대상",
                precedent_summary="교차로 우회전 시 횡단보도를 건너거나 건너려는 보행자가 있을 때 일시정지하지 않아 발생한 사고는 운전자 중과실입니다.",
            ),
            TrafficAccidentCase(
                chart_code="보122",
                title="횡단보도 외 일반도로: 보행자 무단횡단 충격 사고",
                party_relation="car_to_person",
                road_category="urban",
                accident_location="straight_general",
                ego_maneuver="straight",
                violation_category="pedestrian_conflict",
                base_fault_ratio="차량 70~80 : 보행자 20~30 (야간·간선도로·돌출 시 보행자 40~60% 이상)",
                env_modifiers="야간(가로등 없음) +10~15%, 빗길/폭우 +5%, 간선도로(왕복 6차로 이상) 무단횡단 +10%, 회피 불가능한 급돌출 시 차량 무과실 가능",
                legal_basis="도로교통법 제10조(도로의 횡단), 제48조(안전운전의무)",
                criminal_insurance_guide="[형사] 중상해/사망이 아닌 일반 상해 시 종합보험 가입으로 공소권 없음 처리 가능(무단횡단 회피불가 입증 시 무혐의)",
                precedent_summary="야간 왕복 다차로 도로에서 어두운 옷을 입은 보행자가 정차 차량 사이에서 갑자기 튀어나와 제동이 불가능했다면 운전자 무과실을 인정한 판례가 다수 있습니다.",
            ),
            TrafficAccidentCase(
                chart_code="특401",
                title="아파트 단지 내·주차장: 통로 직진 차량 vs 주차구획 출차 차량 충돌",
                party_relation="car_to_car",
                road_category="other",
                accident_location="straight_general",
                ego_maneuver="stop_reverse",
                violation_category="rear_end_safe_distance",
                base_fault_ratio="출차(후진) 차량 70~75 : 통로 직진 차량 25~30",
                env_modifiers="주차장 내 과속·전방주시 태만(+10%), 경적·비상등 미작동(+5%)",
                legal_basis="도로교통법 제18조(횡단 등의 금지), 제48조(안전운전 의무) — 사유지 내 교통사고 민사 과실비율 준용",
                criminal_insurance_guide="[형사] 차단기 있는 아파트 단지·주차장은 도로교통법상 도로 외 구역으로 판단되는 경우가 많아 일반 민사·보험 과실비율로 처리",
                precedent_summary="주차 구획에서 후진으로 나오는 차량은 통로 진행 차량의 동태를 살필 주의의무가 더 크므로 기본 75:25 과실을 적용합니다.",
            ),
            TrafficAccidentCase(
                chart_code="정상001",
                title="정상 주행 참고 자료: 일반 도로·고속도로 안전운전 및 예방 기준",
                is_accident_case=False,
                party_relation="car_to_car",
                road_category="highway_rural",
                accident_location="straight_general",
                ego_maneuver="straight",
                violation_category="normal_driving",
                base_fault_ratio="해당 없음 (직접 사고·중대 위반 미감지)",
                env_modifiers="야간·우천·결빙·고속도로 구간에서는 법정 제한속도의 20~50% 감속 운행 의무 적용",
                legal_basis="도로교통법 제17조(자동차등의 속도), 제19조(안전거리 확보)",
                criminal_insurance_guide="[참고] 직접 충돌이나 중대 법규 위반이 없는 일반 주행 영상입니다. 특정 시점 위반(신호·차로변경) 분석이 필요하면 사고 구간 클립을 입력해 주세요.",
                precedent_summary="정상 주행 구간으로 판정되어 사고 과실비율 대신 도로 환경(시외/고속도로·날씨)에 따른 안전운전 법령 기준을 제공합니다.",
            ),
            TrafficAccidentCase(
                chart_code="정상002",
                title="정상 주행 참고 자료: 시내 교차로·횡단보도 통행 및 보행자 주의 기준",
                is_accident_case=False,
                party_relation="car_to_car",
                road_category="urban",
                accident_location="intersection_signal",
                ego_maneuver="straight",
                violation_category="normal_driving",
                base_fault_ratio="해당 없음 (직접 사고·중대 위반 미감지)",
                env_modifiers="시내 교차로 황색등 딜레마존 진입 금지, 우회전 시 횡단보도 앞 일시정지 필수",
                legal_basis="도로교통법 제25조(교차로 통행방법), 제27조(보행자 보호)",
                criminal_insurance_guide="[참고] 시내 교차로·횡단보도 일반 통행 영상으로, 위반 행위가 확인될 경우 안전신문고 공익신고 또는 과실비율 정밀 분석으로 전환할 수 있습니다.",
                precedent_summary="시내 교차로 주행 시 신호 변경(황색등) 및 보행자 출현에 대비한 방어운전 기준 안내 자료입니다.",
            ),
        ]

        session.add_all(cases)
        session.commit()
