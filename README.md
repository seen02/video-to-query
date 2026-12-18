# video-to-query

**블랙박스 교통사고 영상을 넣으면 사고 상황을 체크리스트로 판정하고, 비슷한 과실비율 기준을 찾아 주는 분석 파이프라인**

<img src="./docs/images/overview.png" width="100%" alt="웹 화면에서 평가 영상을 고르고 분석한 결과. 영상 정보, 자동으로 찾은 사고 시점, VLM에 들어간 배경 프레임과 2×2 스토리보드 이미지">

<sub>평가 영상은 Wikimedia Commons의 퍼블릭 도메인·CC 라이선스 영상입니다. [출처 목록](data/eval_videos/sources.json)</sub>

## Service Overview

교통사고 영상의 과실을 따지려면 먼저 "낮이었는지, 비가 왔는지, 어떤 도로였는지, 누가 어떻게 움직였는지"를 정리해야 합니다. video-to-query는 이 정리를 자동으로 해 주는 파이프라인입니다.

1. **사고 시점 찾기** · 영상 전체를 훑어 움직임이 가장 크게 변한 순간과 차량이 가장 몰린 순간, 두 시점을 찾습니다.
2. **이미지 2장 만들기** · 도로 환경을 보여 주는 배경 프레임 1장과, 사고 전후 4장면을 이어 붙인 2×2 스토리보드 1장을 만듭니다.
3. **VLM 상황 설명** · 비전 언어 모델(VLM)이 두 이미지를 보고 조명, 날씨, 도로 종류, 등장 객체, 도로 특징, 사고 경과를 **정해진 6줄 형식**으로 씁니다.
4. **체크리스트 판정** · 분류 모델 [Laya](https://huggingface.co/convaiinnovations/laya)가 6줄 설명을 읽고 사고 체크리스트 8개 항목의 답을 확률과 함께 고릅니다.
5. **과실비율 기준 조회** · 판정 결과로 SQL을 만들어 과실비율 인정기준 DB에서 가장 비슷한 사고 도표와 법적 근거를 찾습니다.

VLM은 **클라우드 API(Gemini 등)** 와 **내 PC에 설치한 Ollama 모델** 중에서 고를 수 있습니다. 결과는 웹 화면에서 단계별로 확인할 수 있고, 실행마다 Markdown 리포트와 JSON으로 저장됩니다.

## Tech Stack

| Area | Stack |
| --- | --- |
| 웹 서버 · 화면 | Python 3.12, FastAPI, Uvicorn, Vanilla JS |
| 영상 처리 | OpenCV (ROI 움직임·밀집도 피크 탐지, 스토리보드 합성) |
| 상황 설명 (VLM) | Gemini API (OpenAI 호환 엔드포인트) · Ollama (`gemma3:12b` 등) |
| 체크리스트 판정 | Laya 0.5.7 (PyTorch, CPU 실행, 체크포인트 리비전 고정) |
| 과실비율 DB | PostgreSQL 16 · SQLite, SQLAlchemy |
| 실행 · 테스트 | Docker Compose, pytest |

## Key Features

[사고 시점 탐지](#사고-시점-탐지와-vlm-입력-이미지) · [6줄 설명과 체크리스트 판정](#6줄-상황-설명과-체크리스트-판정) · [과실비율 기준 조회](#과실비율-기준-조회) · [VLM 선택](#클라우드-api와-로컬-ai-중-선택) · [벤치마크](#벤치마크)

---

### 사고 시점 탐지와 VLM 입력 이미지

영상을 0.5초 간격으로 훑으면서 도로 영역(하늘과 보닛, 자막을 뺀 중앙부)만 봅니다. 프레임 사이 움직임이 가장 큰 순간(급차로 변경, 스핀 등)과 화면에 물체가 가장 몰린 순간(정체, 충돌 후 막힘)을 사고 시점 후보로 잡습니다. 이 두 시점 앞뒤로 4장면을 골라 2×2 스토리보드를 만들고, 도로 환경을 보여 주는 배경 프레임 1장과 함께 **VLM을 한 번만 호출**합니다.

화면의 타임라인에는 찾은 피크(빨강), 배경 프레임(파랑), 스토리보드 프레임(회색)이 표시되어 어떤 장면이 모델에 들어갔는지 바로 확인할 수 있습니다. 사고 시점을 알고 있으면 직접 지정할 수도 있습니다.

---

### 6줄 상황 설명과 체크리스트 판정

VLM은 자유 서술 대신 `1) Lighting` ~ `6) Sequence & Incident` 형식의 6줄로 답합니다. Laya는 이 설명을 읽고 **2단계 체크리스트**를 판정합니다. 1단계에서는 낮/밤, 날씨·노면, 도로 종류, 당사자 관계, 사고 장소, 진행 방향, 사고·위반 유형을 고릅니다. 2단계에서는 1단계 결과에 따라 도로 세부 분류와 사고 장면 여부를 다시 판정합니다.

각 항목에는 신뢰도가 함께 표시되고, 기준(0.55)보다 낮으면 **신뢰도 낮음**이 붙습니다. 행을 누르면 선택지별 확률을 볼 수 있습니다. VLM이 6번 줄에 정상 주행을 명시했으면, 다른 항목이 애매해도 사고가 아닌 것으로 확정합니다.

<img src="./docs/images/checklist-and-db.png" width="640" alt="6줄 상황 설명, 사고 장면 있음 판정, 항목별 신뢰도 막대와 당사자 관계 확률 펼침, 과실비율 DB 조회 결과 차252 도표">

<sub>12번 평가 영상(고속도로 타이어 이탈·전복)에 대해 `gemini-4-carbon`이 벤치마크에서 생성한 6줄 설명을 입력한 화면입니다.</sub>

---

### 과실비율 기준 조회

체크리스트 판정 결과를 조건으로 SQL을 만들어 과실비율 인정기준 DB를 조회합니다. 조건을 모두 만족하는 도표가 없으면 덜 중요한 조건부터 하나씩 풀어 가며 다시 찾고(Level 1~5), 이때도 **사고·위반 유형은 끝까지 유지**해 엉뚱한 유형의 도표가 나오지 않게 했습니다. 화면에는 도표 번호, 기본 과실비율, 법적 근거와 실행된 SQL이 표시됩니다.

> DB에는 손해보험협회 과실비율 인정기준과 도로교통법 조항을 요약한 대표 도표 14건(사고 12건, 정상 주행 2건)이 들어 있습니다. 실제 보험·법률 판단에 쓰려면 전체 기준으로 확장해야 합니다.

---

### 클라우드 API와 로컬 AI 중 선택

웹 화면의 **VLM 모델** 패널에서 탭으로 고릅니다.

| 방식 | 장점 | 고려할 점 |
| --- | --- | --- |
| **API** (Gemini, OpenAI 호환) | GPU가 필요 없고, 사고 인식률이 가장 높음 | 영상 프레임이 외부로 전송되고 호출 비용이 듦 (편당 약 $0.001~0.02) |
| **온프레미스** (Ollama) | 영상이 PC 밖으로 나가지 않음 | 사고 인식에는 12B급 모델과 VRAM 12GB 이상이 필요 |

API 키는 `.env`에 두거나 화면에 직접 입력합니다. 화면에 입력한 키는 작업 조회 API에 노출되지 않고 사용 후 바로 폐기됩니다. 호출마다 입력·출력 토큰과 예상 비용이 리포트에 기록됩니다.

---

### 벤치마크

같은 입력 이미지와 프롬프트로 VLM별 성능을 비교합니다. 평가 영상 17편(사고 10편 · 정상 7편)의 체크리스트 119항목을 정답지와 대조했습니다. [전체 결과](docs/BENCHMARK.md)

| VLM | 체크리스트 정확도 | 사고 영상에서 맞는 도표 조회 | 정상 영상 오탐 | 편당 시간 | 편당 비용 |
| --- | :---: | :---: | :---: | :---: | :---: |
| gemini-4-carbon (API) | 89.1% | **8/10** | 0/7 | 7.7초 | $0.0133 |
| gemini-4-neon (API) | **92.4%** | 6/10 | 0/7 | 13.4초 | $0.0187 |
| gemini-3.5-flash-lite (API) | 86.6% | 6/10 | 1/7 | 6.6초 | $0.0010 |
| gemma3:12b (로컬, dev 5편만) | 82.9% | 1/2 | 1/3 | 5.6초 | 무료 |
| gemma4:e4b (로컬) | 65.5% | 0/10 | 3/7 | 23.5초 | 무료 |

```bash
python benchmark.py --split all --modes storyboard --provider gemini --model gemini-4-carbon
python benchmark.py --replay outputs/benchmarks/<폴더>/benchmark_report.json   # VLM 없이 2~4단계만 재채점
```

## System Architecture

```mermaid
flowchart LR
    U["브라우저"] -->|"영상 업로드 · 1초 폴링"| API["FastAPI<br/>작업 큐 1개"]
    API --> S1["1. 사고 시점 탐지<br/>OpenCV ROI 피크"]
    S1 -->|"배경 1장 + 2×2 스토리보드"| VLM{"VLM"}
    VLM -->|"API"| G["Gemini / OpenAI 호환"]
    VLM -->|"온프레미스"| O["Ollama<br/>(내 PC)"]
    G --> T["6줄 상황 설명"]
    O --> T
    T --> L["2. Laya 체크리스트<br/>(CPU)"]
    L --> Q["3. 동적 SQL<br/>단계별 조건 완화"]
    Q --> DB[("PostgreSQL<br/>과실비율 기준")]
    Q --> R["4. 리포트<br/>report.md · result.json"]
```

분석 요청은 작업 큐에 쌓이고 워커 하나가 순서대로 처리합니다. 한 GPU에 요청이 몰리지 않게 하기 위해서입니다. 브라우저는 작업 ID로 진행 상황을 1초마다 조회하고, 단계가 끝나는 대로 화면에 채워 넣습니다. CLI(`main.py`)와 웹은 같은 파이프라인 모듈(`src/pipeline.py`)을 씁니다.

## Challenges & Solutions

### 1. 작은 VLM은 사고 장면을 "정상 주행"이라고 쓴다

2~8B급 로컬 VLM 5종(qwen2.5vl 3b·7b, qwen3-vl 8b, gemma4 e2b·e4b)은 같은 입력에서도 사고 영상 대부분을 정상 주행으로 묘사했습니다. 아래는 차량이 공중으로 튀어 오르는 12번 영상을 `gemma4:e2b`로 분석한 결과입니다. 프롬프트 탓인지 확인하려고 "이 프레임에 충돌이 있나?"만 묻는 중립 질문도 따로 던졌지만, 8편 모두 "없다"고 답했습니다. **프롬프트가 아니라 모델의 시각 인식 한계**라고 보고, 구조를 VLM 교체가 가능한 형태로 바꿨습니다. 그 결과 API 모델로 바꿨을 때 정답에 맞는 사고 도표 조회가 8/10까지 올라갔습니다.

<img src="./docs/images/small-model-miss.png" width="640" alt="gemma4:e2b가 전복 사고 영상을 Normal unobstructed driving straight로 설명해 사고 장면 없음으로 판정된 화면">

### 2. 설명 형식이 흔들리면 체크리스트 판정도 흔들린다

자유 서술을 그대로 Laya에 넣었더니 "Wet pavement, overcast sky" 같은 문장을 비로 판정하거나, "maintaining lane discipline"을 직진으로 단정하는 오판이 나왔습니다. VLM 출력을 6줄 고정 형식으로 바꾸고, 항목마다 Laya가 읽는 줄을 제한했습니다. 6번 줄에 정상 주행이 명시되면 사고로 판정하지 않는 가드도 넣었습니다. 또한 Laya 체크포인트를 리비전 단위로 고정해, 모델 업데이트로 결과가 바뀌지 않게 했습니다. [회귀 테스트](tests/test_stage2_judge.py)

### 3. 공정한 비교를 위해 평가셋과 입력을 고정했다

모델끼리 비교할 때 프롬프트나 입력 이미지가 조금만 달라도 결론이 뒤집혔습니다. 실행마다 VLM에 들어간 이미지를 저장해 픽셀 단위로 같은지 확인하고, 튜닝용 `dev`와 검증용 `holdout`으로 평가셋을 나눴습니다. 편집 흔적(강조 원, 모자이크, 중간 확대)이 있는 영상 3편은 원본 블랙박스 영상이 아니어서 평가셋에서 뺐습니다. 저장된 VLM 설명만으로 2~4단계를 다시 채점하는 `--replay` 모드를 만들어, GPU 없이도 판정 로직 변경의 효과를 확인할 수 있습니다. [데이터셋 검증 테스트](tests/test_dataset_integrity.py)

## Getting Started

### 1. 준비

```bash
git clone https://github.com/seen02/video-to-query.git
cd video-to-query
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

### 2. VLM 연결 (둘 중 하나)

**A. 클라우드 API**

[Google AI Studio](https://aistudio.google.com/)에서 API 키를 발급해 `.env`의 `GEMINI_API_KEY=`에 넣습니다. 화면에 직접 입력해도 됩니다. 영상 프레임이 외부로 전송되므로, 결제가 연결된 유료 키를 권장합니다.

**B. 로컬 AI (Ollama)**

[Ollama](https://ollama.com/download)를 설치하고 모델을 받습니다.

```bash
ollama pull gemma3:12b      # VRAM 12GB 이상 권장
# ollama pull qwen2.5vl:3b  # VRAM 4GB급 (가볍지만 사고 인식률 낮음)
```

`.env`의 `VLM_MODEL`을 받은 모델로 맞춥니다. Linux에서 Docker로 웹을 띄우면 컨테이너가 접속할 수 있도록 Ollama를 `OLLAMA_HOST=0.0.0.0`으로 실행합니다.

### 3. 실행

```bash
docker compose up -d --build
```

브라우저에서 http://127.0.0.1:8000 을 엽니다. 첫 실행 때 Laya 모델을 내려받습니다(약 1분). 상단에 `Laya 준비됨`, `DB 연결됨`이 뜨면 **평가 영상 선택** 탭에서 영상을 골라 **분석 시작**을 누릅니다.

<details>
<summary>Docker 없이 Python으로 실행하기 · CLI · 테스트</summary>

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
docker compose up -d postgres      # DB만 Docker로 (없으면 웹은 체크리스트 판정까지만 표시)

uvicorn src.web.app:app --host 127.0.0.1 --port 8000

# 영상 1편 분석 (outputs/runs/에 리포트 저장)
python main.py --video data/eval_videos/12_teslacam_airborne_crash.webm --mode storyboard

# 테스트 (VLM·GPU 없이 실행)
pytest -q
```
</details>

## Repository Guide

| 경로 | 내용 |
| --- | --- |
| [src/stage1_video/](src/stage1_video/) | 사고 시점 탐지, 스토리보드 합성, VLM 호출, 토큰 비용 계산 |
| [src/stage2_checklist/](src/stage2_checklist/) | Laya 2단계 체크리스트 판정, 무사고 가드 |
| [src/stage3_db/](src/stage3_db/) | 과실비율 DB 스키마·시드, 단계별 조건 완화 SQL |
| [src/stage4_report/](src/stage4_report/) | 실행별 Markdown·JSON 리포트 |
| [src/web/](src/web/) | FastAPI 서버와 웹 화면 |
| [src/pipeline.py](src/pipeline.py) | CLI와 웹이 함께 쓰는 파이프라인 |
| [benchmark.py](benchmark.py) | 모델별 벤치마크, `--replay` 재채점 |
| [data/](data/) | 평가 영상 17편, 정답지(dev 5 · holdout 12), 검수용 프리뷰 |
| [tests/](tests/) | 판정·DB·데이터셋·웹 API 회귀 테스트 |

## License & Attribution

이 저장소는 포트폴리오 열람용으로 공개합니다. 코드를 복사·수정·재배포하려면 작성자의 허락이 필요합니다.

- 평가 영상은 Wikimedia Commons의 퍼블릭 도메인, CC BY 3.0/4.0, CC BY-SA 3.0/4.0 영상이며 각 원저작자의 라이선스를 따릅니다. 파일별 출처와 라이선스는 [data/eval_videos/sources.json](data/eval_videos/sources.json)에 있습니다.
- 체크리스트 판정 모델 [Laya](https://huggingface.co/convaiinnovations/laya)는 해당 모델의 라이선스를 따릅니다.
- 과실비율 DB는 손해보험협회 「자동차사고 과실비율 인정기준」과 도로교통법 조항을 학습·시연 목적으로 요약한 것이며, 법률 자문이나 보험 판정을 대신하지 않습니다.
