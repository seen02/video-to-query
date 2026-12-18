"""FastAPI 웹 서버 회귀 테스트 (Laya·VLM·DB 없이 실행: lifespan을 띄우지 않는 TestClient 사용)."""

from fastapi.testclient import TestClient

from src.web.app import _parse_description, _shape_checklist, app

client = TestClient(app)


def test_index_and_static_served():
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_samples_lists_eval_videos():
    names = [s["name"] for s in client.get("/api/samples").json()]
    assert "01_highway_crash.webm" in names
    assert all(not n.endswith(".json") for n in names)


def test_analyze_rejects_bad_input():
    assert client.post("/api/analyze", data={"mode": "storyboard"}).status_code == 400
    assert client.post("/api/analyze", data={"sample": "01_highway_crash.webm", "mode": "bogus"}).status_code == 400
    # 경로 탈출 차단
    assert client.post("/api/analyze", data={"sample": "../../main.py"}).status_code == 400
    # 영상이 아닌 확장자 차단
    r = client.post("/api/analyze", files={"file": ("notes.md", b"hello", "text/markdown")})
    assert r.status_code == 400


def test_unknown_job_404():
    assert client.get("/api/jobs/doesnotexist").status_code == 404


def test_parse_description_six_lines_with_markdown():
    text = (
        "**1) Lighting:** bright daylight\n"
        "2) Road & Weather: dry sunny road\n"
        "3. Road Type: urban city street\n"
        "4) Objects: cars\n"
        "5) Road Feature: signalized intersection\n"
        "6) Sequence & Incident: A red car runs the light\n   and hits a white SUV."
    )
    sections = _parse_description(text)
    assert [s["no"] for s in sections] == ["1", "2", "3", "4", "5", "6"]
    assert sections[0]["text"] == "bright daylight"
    assert sections[5]["text"].endswith("hits a white SUV.")


def test_parse_description_unstructured_returns_empty():
    assert _parse_description("The video shows a car driving.") == []


def test_shape_checklist_includes_probabilities():
    checklist = {
        "normalized": {"time_of_day": "day", "road_detail": "wide_6plus"},
        "confidences": {"time_of_day": 0.9, "road_detail": 0.4},
        "raw": {
            "stage1": {"answers": {"time_of_day": {"choice": "day", "probabilities": {"day": 0.9, "night_lit": 0.1}}}},
            "stage2": {"answers": {"road_detail": {"choice": "wide_6plus", "probabilities": {"wide_6plus": 0.4}}}},
        },
    }
    items = {i["key"]: i for i in _shape_checklist(checklist)}
    assert items["time_of_day"]["probabilities"] == {"day": 0.9, "night_lit": 0.1}
    assert items["road_detail"]["stage"] == 2
    assert items["weather_road"]["choice"] is None


# ---------------------------------------------------------------------------
# VLM 선택 (온프레미스 / 클라우드 API)
# ---------------------------------------------------------------------------
def _clear_api_key_env(monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_analyze_onprem_defaults_and_custom_model():
    r = client.post("/api/analyze", data={"sample": "01_highway_crash.webm", "vlm_kind": "onprem", "vlm_model": "gemma4:e2b"})
    assert r.status_code == 200
    job = client.get(f"/api/jobs/{r.json()['job_id']}").json()
    assert job["params"]["vlm"] == {"kind": "onprem", "provider": "ollama", "model": "gemma4:e2b"}


def test_analyze_api_requires_supported_provider_model_and_key(monkeypatch):
    _clear_api_key_env(monkeypatch)
    base = {"sample": "01_highway_crash.webm", "vlm_kind": "api"}
    # 미연동 제공자
    assert client.post("/api/analyze", data={**base, "vlm_provider": "anthropic", "vlm_model": "x"}).status_code == 400
    # 모델 누락
    assert client.post("/api/analyze", data={**base, "vlm_provider": "gemini"}).status_code == 400
    # 잘못된 모델 ID 형식
    assert client.post("/api/analyze", data={**base, "vlm_provider": "gemini", "vlm_model": "a b;c"}).status_code == 400
    # 키 없음 (화면 입력도, 서버 환경변수도 없음)
    r = client.post("/api/analyze", data={**base, "vlm_provider": "gemini", "vlm_model": "gemini-4-hydrogen"})
    assert r.status_code == 400 and "GEMINI_API_KEY" in r.json()["detail"]


def test_analyze_api_key_from_form_is_not_exposed(monkeypatch):
    _clear_api_key_env(monkeypatch)
    secret = "test-secret-key-123"
    r = client.post(
        "/api/analyze",
        data={
            "sample": "01_highway_crash.webm",
            "vlm_kind": "api",
            "vlm_provider": "gemini",
            "vlm_model": "gemini-4-hydrogen",
            "vlm_api_key": secret,
        },
    )
    assert r.status_code == 200
    resp = client.get(f"/api/jobs/{r.json()['job_id']}")
    assert secret not in resp.text
    assert resp.json()["params"]["vlm"] == {
        "kind": "api", "provider": "gemini", "model": "gemini-4-hydrogen", "key_source": "form"
    }


def test_analyze_api_uses_server_env_key(monkeypatch):
    _clear_api_key_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    r = client.post(
        "/api/analyze",
        data={"sample": "01_highway_crash.webm", "vlm_kind": "api", "vlm_provider": "gemini", "vlm_model": "gemma-4-31b-it"},
    )
    assert r.status_code == 200
    assert client.get("/api/health").json()["vlm_api_keys"]["gemini"] is True


def test_make_vlm_client_endpoints(monkeypatch):
    from src.stage1_video.captioner import make_vlm_client

    _clear_api_key_env(monkeypatch)
    import pytest

    with pytest.raises(ValueError):
        make_vlm_client("gemini")
    with pytest.raises(ValueError):
        make_vlm_client("anthropic", "k")
    c = make_vlm_client("gemini", "k")
    assert str(c.base_url).startswith("https://generativelanguage.googleapis.com/v1beta/openai")


def test_api_error_message_handles_gemini_list_body():
    from src.stage1_video.captioner import _api_error_message

    class FakeErr(Exception):
        body = [{"error": {"code": 400, "message": "Please pass a valid API key", "status": "INVALID_ARGUMENT"}}]

    assert _api_error_message(FakeErr("Error code: 400")) == "Please pass a valid API key"
    assert _api_error_message(ValueError("plain")) == "plain"


def test_ui_files_are_not_heuristically_cached():
    assert client.get("/").headers["cache-control"] == "no-cache"
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"
    assert "cache-control" not in client.get("/api/samples").headers


def test_collect_run_images_lists_saved_jpgs(tmp_path):
    from src.web.app import _collect_run_images

    run = tmp_path / "20261217_run"
    run.mkdir()
    (run / "02_vlm_input_storyboard_2x2.jpg").write_bytes(b"x")
    (run / "01_vlm_input_bg.jpg").write_bytes(b"x")
    (run / "result.json").write_text("{}")
    assert _collect_run_images(str(run)) == [
        {"name": "01_vlm_input_bg", "url": "/runs/20261217_run/01_vlm_input_bg.jpg"},
        {"name": "02_vlm_input_storyboard_2x2", "url": "/runs/20261217_run/02_vlm_input_storyboard_2x2.jpg"},
    ]
    assert _collect_run_images(None) == []
    assert _collect_run_images(str(tmp_path / "missing")) == []


def test_api_billing_error_is_not_retried(monkeypatch):
    import pytest

    from src.stage1_video import captioner

    class BillingErr(Exception):
        status_code = 402
        body = [{"error": {"code": 402, "message": "Your prepayment credits are depleted."}}]

    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            raise BillingErr("Error code: 402")

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(captioner.time, "sleep", lambda s: pytest.fail("should not sleep/retry"))
    with pytest.raises(RuntimeError, match="402.*prepayment credits are depleted"):
        captioner._call_vlm(FakeClient(), "gemini-4-hydrogen", "p", [], provider="gemini")
    assert len(calls) == 1
    assert "seed" not in calls[0] and calls[0]["reasoning_effort"] == "low"


# ---------------------------------------------------------------------------
# 공용 배포 정책 (WEB_VLM_API_ENABLED=false, WEB_ONPREM_MODELS)
# ---------------------------------------------------------------------------
def test_api_vlm_blocked_when_disabled(monkeypatch):
    monkeypatch.setenv("WEB_VLM_API_ENABLED", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    r = client.post(
        "/api/analyze",
        data={"sample": "01_highway_crash.webm", "vlm_kind": "api", "vlm_provider": "gemini",
              "vlm_model": "gemini-4-hydrogen", "vlm_api_key": "form-key"},
    )
    assert r.status_code == 400 and "API" in r.json()["detail"]
    h = client.get("/api/health").json()
    assert h["vlm_api_enabled"] is False
    assert not any(h["vlm_api_keys"].values())


def test_onprem_model_allowlist(monkeypatch):
    monkeypatch.setenv("WEB_ONPREM_MODELS", "gemma4:e2b")
    base = {"sample": "01_highway_crash.webm", "vlm_kind": "onprem"}
    assert client.post("/api/analyze", data={**base, "vlm_model": "gemma3:12b"}).status_code == 400
    assert client.post("/api/analyze", data={**base, "vlm_model": "gemma4:e2b"}).status_code == 200
    assert client.get("/api/health").json()["onprem_models"] == ["gemma4:e2b"]
