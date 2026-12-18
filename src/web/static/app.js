// video-to-query web UI (vanilla JS)

const ITEM_LABELS = {
  time_of_day: ["1. 낮 / 밤", "정적"],
  weather_road: ["2. 날씨 · 노면", "정적"],
  road_category: ["3. 도로 대분류", "정적"],
  road_detail: ["3-2. 도로 세부분류", "2차 판정"],
  party_relation: ["4. 당사자 관계", "객체"],
  accident_location: ["5. 사고 장소", "공간"],
  ego_maneuver: ["6. 진행 방향", "동적"],
  violation_category: ["6. 사고 · 위반 유형", "동적"],
};
const ITEM_ORDER = ["time_of_day", "weather_road", "road_category", "road_detail", "party_relation",
  "accident_location", "ego_maneuver", "violation_category"];

const CHOICE_LABELS = {
  day: "낮", dusk_dawn: "새벽 · 해질녘", night_lit: "밤 (조명 있음)", night_dark: "밤 (어두움)",
  clear: "맑음 · 건조", wet_rain: "비 · 젖은 노면", snow_ice: "눈 · 빙판", fog: "안개",
  highway_rural: "고속도로 · 지방도", urban: "도심 도로", other: "주차장 · 단지 등 기타",
  expressway_highway: "고속도로 (중앙분리대)", national_2lane: "국도 · 지방도 (2~4차로)", rural_unpaved: "농로 · 비포장",
  wide_6plus: "6차로 이상", medium_4lane: "4차로", narrow_2lane: "2차로", alley_no_centerline: "골목 (중앙선 없음)",
  parking_apartment: "주차장 · 아파트 단지", rest_campus_factory: "휴게소 · 캠퍼스 · 공장",
  car_to_car: "차 대 차", car_to_person: "차 대 사람", car_to_two_wheeler: "차 대 이륜차", single_other: "단독 · 기타",
  intersection_signal: "신호 교차로", intersection_no_signal: "비신호 교차로", crosswalk: "횡단보도", straight_general: "일반 도로 (직선 · 곡선)",
  straight: "직진", left_turn: "좌회전 · 유턴", right_turn: "우회전", lane_change: "차로 변경 · 이탈", stop_reverse: "정지 · 후진",
  signal_violation: "신호 위반 · 교차로 충돌", centerline_violation: "중앙선 침범", lane_change_cutin: "급차로 변경 · 끼어들기",
  rear_end_safe_distance: "추돌 · 안전거리 미확보", pedestrian_conflict: "보행자 사고", normal_driving: "정상 주행",
};

const SECTION_LABELS = {
  "1": "조명", "2": "도로 · 날씨", "3": "도로 종류", "4": "등장 객체", "5": "도로 특징", "6": "상황 · 사고",
};
const IMAGE_LABELS = {
  "01_vlm_input_bg": "이미지 1 · 배경 프레임 (도로 환경 파악용)",
  "02_vlm_input_storyboard_2x2": "이미지 2 · 2×2 스토리보드 (사고 전후 4장, 시간순 ↗↙↘)",
};

const $ = (s) => document.querySelector(s);
const fmt = (n, d = 2) => (n === null || n === undefined ? "-" : Number(n).toFixed(d));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const choiceLabel = (c) => (c ? CHOICE_LABELS[c] || c : "판정 없음");

let threshold = 0.55;
let source = "upload";
let pollTimer = null;
let rendered = {};

// ---------------- 상태 표시 ----------------
async function refreshHealth() {
  try {
    const h = await (await fetch("/api/health")).json();
    threshold = h.laya_threshold ?? threshold;
    serverApiKeys = h.vlm_api_keys || {};
    updateApiKeyHint();
    applyServerVlmPolicy(h);
    const vlm = $("#chip-vlm");
    if (h.ollama.reachable && h.ollama.model_available) setChip(vlm, "ok", `VLM ${h.vlm_model} 연결됨`);
    else if (h.ollama.reachable) setChip(vlm, "warn", `VLM 서버 연결됨 · ${h.vlm_model} 없음`);
    else setChip(vlm, "bad", `VLM 서버 연결 안 됨 (${h.vlm_model})`);

    const laya = $("#chip-laya");
    if (h.laya.status === "ready") setChip(laya, "ok", "Laya 준비됨");
    else if (h.laya.status === "loading") setChip(laya, "warn", "Laya 불러오는 중");
    else setChip(laya, "bad", "Laya 오류");

    const db = $("#chip-db");
    if (h.db.status === "ready") setChip(db, "ok", "DB 연결됨");
    else if (h.db.status === "checking") setChip(db, "", "DB 확인 중");
    else if (h.db.status === "disabled") setChip(db, "", "DB 미사용 (Laya까지만)");
    else setChip(db, "bad", "DB 오류");
    db.title = h.db.error || "";
    return h;
  } catch {
    setChip($("#chip-vlm"), "bad", "서버 응답 없음");
  }
}
function setChip(el, cls, text) { el.className = "chip " + cls; el.textContent = text; }

async function loadSamples() {
  const list = await (await fetch("/api/samples")).json();
  $("#sample").innerHTML = list.map((s) => `<option value="${esc(s.name)}">${esc(s.name)}</option>`).join("");
}

// ---------------- 입력 폼 ----------------
document.querySelectorAll(".tab[data-src]").forEach((t) => t.addEventListener("click", () => {
  source = t.dataset.src;
  document.querySelectorAll(".tab[data-src]").forEach((x) => x.classList.toggle("active", x === t));
  document.querySelectorAll(".src-pane").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== source));
}));

// ---------------- VLM 모델 선택 (분석 요청 시 /api/analyze 로 함께 전송) ----------------
const CUSTOM = "__custom__";
const VLM_ONPREM_MODELS = [
  { id: "gemma3:12b", note: "현재 기준 모델 (Step B-2)" },
  { id: "gemma4:e4b-it-q8_0", note: "Phase 4 테스트" },
  { id: "gemma4:e2b", note: "Phase 4 테스트 · 경량" },
  { id: "qwen2.5vl:7b", note: "" },
  { id: "qwen2.5vl:3b", note: "경량" },
];
const VLM_API_PROVIDERS = {
  // Gemini API(유료 키) · 이미지 입력 가능한 generateContent 모델만 (Live/TTS/생성 모델 제외)
  gemini: {
    label: "Google Gemini",
    models: [
      { id: "gemini-4-hydrogen", note: "추천 · 속도/효율" },
      { id: "gemini-4-neon", note: "고성능" },
      { id: "gemini-4-carbon", note: "최고 성능 · Ultra 전용일 수 있음" },
      { id: "gemini-3.8-flash", note: "이전 세대 비교용" },
      { id: "gemini-3.5-flash-lite", note: "최저가 · 최고속" },
      { id: "gemma-4-31b-it", note: "로컬 gemma4 비교용" },
      { id: "gemma-4-26b-a4b-it", note: "로컬 gemma4 비교용 · MoE" },
    ],
  },
  openai: { label: "OpenAI", models: ["gpt-4.1", "gpt-4.1-mini", "gpt-4o"] },
  anthropic: { label: "Anthropic Claude (미연동)", models: ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"] },
};
let vlmKind = "onprem";
let serverApiKeys = {};

function updateApiKeyHint() {
  const has = serverApiKeys[$("#vlm-api-provider").value];
  $("#vlm-api-key").placeholder = has ? "서버 설정값 사용" : "서버에 키 없음 · 입력 필요";
}

function fillSelect(sel, items) {
  sel.innerHTML = items.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
}

function initVlmSelect() {
  fillSelect($("#vlm-onprem-model"), [...VLM_ONPREM_MODELS.map((m) => [m.id, m.id]), [CUSTOM, "직접 입력..."]]);
  fillSelect($("#vlm-api-provider"), Object.entries(VLM_API_PROVIDERS).map(([k, p]) => [k, p.label]));
  fillApiModels();

  document.querySelectorAll(".tab[data-vlm-kind]").forEach((t) => t.addEventListener("click", () => {
    vlmKind = t.dataset.vlmKind;
    document.querySelectorAll(".tab[data-vlm-kind]").forEach((x) => x.classList.toggle("active", x === t));
    document.querySelectorAll(".vlm-pane").forEach((p) => p.classList.toggle("hidden", p.dataset.vlmPane !== vlmKind));
    updateVlmSummary();
  }));
  $("#vlm-api-provider").addEventListener("change", () => { fillApiModels(); updateApiKeyHint(); });
  ["#vlm-onprem-model", "#vlm-api-model"].forEach((s) => $(s).addEventListener("change", updateVlmSummary));
  ["#vlm-onprem-custom", "#vlm-api-custom"].forEach((s) => $(s).addEventListener("input", updateVlmSummary));
  updateVlmSummary();
}

function fillApiModels() {
  const p = VLM_API_PROVIDERS[$("#vlm-api-provider").value];
  const opts = p.models.map((m) => (typeof m === "string" ? [m, m] : [m.id, m.note ? `${m.id} — ${m.note}` : m.id]));
  fillSelect($("#vlm-api-model"), [...opts, [CUSTOM, "직접 입력..."]]);
  updateVlmSummary();
}

// 현재 화면에서 선택된 VLM 설정 (/api/analyze 전송용)
function getVlmSelection() {
  if (vlmKind === "onprem") {
    const v = $("#vlm-onprem-model").value;
    return { kind: "onprem", provider: "ollama", model: v === CUSTOM ? $("#vlm-onprem-custom").value.trim() : v };
  }
  const v = $("#vlm-api-model").value;
  return {
    kind: "api", provider: $("#vlm-api-provider").value,
    model: v === CUSTOM ? $("#vlm-api-custom").value.trim() : v,
    has_key: !!$("#vlm-api-key").value,
  };
}

function updateVlmSummary() {
  $("#vlm-onprem-custom-wrap").classList.toggle("hidden", $("#vlm-onprem-model").value !== CUSTOM);
  $("#vlm-api-custom-wrap").classList.toggle("hidden", $("#vlm-api-model").value !== CUSTOM);
  const m = VLM_ONPREM_MODELS.find((x) => x.id === $("#vlm-onprem-model").value);
  $("#vlm-onprem-hint").textContent = m ? m.note : "";
  const s = getVlmSelection();
  $("#vlm-summary").textContent = `${s.kind === "onprem" ? "온프레미스 · ollama" : "API · " + VLM_API_PROVIDERS[s.provider].label} / ${s.model || "(모델 미입력)"}`;
}
initVlmSelect();

// 서버 정책 반영 (공용 배포: API 탭 숨김 · 허용된 온프레미스 모델만 표시). 최초 1회만 적용
let vlmPolicyApplied = false;
function applyServerVlmPolicy(h) {
  if (vlmPolicyApplied) return;
  vlmPolicyApplied = true;
  if (h.vlm_api_enabled === false) {
    $('.tab[data-vlm-kind="api"]').classList.add("hidden");
    $('.tab[data-vlm-kind="onprem"]').click();
  }
  const allowed = h.onprem_models || [];
  if (allowed.length) {
    fillSelect($("#vlm-onprem-model"), allowed.map((id) => [id, id]));
    updateVlmSummary();
  }
}

const drop = $("#drop");
const fileInput = $("#file");
fileInput.addEventListener("change", () => showFile());
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("dragover"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("dragover"); }));
drop.addEventListener("drop", (ev) => { if (ev.dataTransfer.files.length) { fileInput.files = ev.dataTransfer.files; showFile(); } });
function showFile() {
  const f = fileInput.files[0];
  drop.classList.toggle("has-file", !!f);
  $("#drop-text").textContent = f ? `${f.name} (${(f.size / 1048576).toFixed(1)}MB)` : "영상 파일을 끌어다 놓거나 클릭해서 선택";
}

$("#form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("#form-error").textContent = "";
  const fd = new FormData();
  if (source === "upload") {
    if (!fileInput.files[0]) { $("#form-error").textContent = "영상 파일을 선택해 주세요."; return; }
    fd.append("file", fileInput.files[0]);
  } else {
    fd.append("sample", $("#sample").value);
  }
  fd.append("mode", $("#mode").value);
  if ($("#event_sec").value) fd.append("event_sec", $("#event_sec").value);
  if ($("#description").value.trim()) fd.append("description", $("#description").value.trim());
  const vlm = getVlmSelection();
  if (!vlm.model) { $("#form-error").textContent = "VLM 모델 ID를 입력해 주세요."; return; }
  fd.append("vlm_kind", vlm.kind);
  fd.append("vlm_model", vlm.model);
  if (vlm.kind === "api") {
    fd.append("vlm_provider", vlm.provider);
    const key = $("#vlm-api-key").value.trim();
    if (key) fd.append("vlm_api_key", key);
  }

  $("#submit").disabled = true;
  $("#submit").textContent = "업로드 중...";
  try {
    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "요청 실패");
    startJob(data.job_id);
  } catch (e) {
    $("#form-error").textContent = e.message;
    $("#submit").disabled = false;
    $("#submit").textContent = "분석 시작";
  }
});

// ---------------- 작업 진행 ----------------
function startJob(jobId) {
  rendered = {};
  $("#empty").classList.add("hidden");
  ["#step-images", "#step-caption", "#step-checklist", "#step-query", "#links"].forEach((s) => $(s).classList.add("hidden"));
  $("#images").innerHTML = ""; $("#caption").innerHTML = ""; $("#checklist").innerHTML = ""; $("#query").innerHTML = "";
  $("#video-meta").innerHTML = "";
  $("#submit").textContent = "분석 중...";
  clearInterval(pollTimer);
  poll(jobId);
  pollTimer = setInterval(() => poll(jobId), 1000);
}

async function poll(jobId) {
  let job;
  try { job = await (await fetch(`/api/jobs/${jobId}`)).json(); } catch { return; }
  renderJob(job);
  if (job.status === "done" || job.status === "error") {
    clearInterval(pollTimer);
    $("#submit").disabled = false;
    $("#submit").textContent = "분석 시작";
    refreshHealth();
  }
}

function badge(name, text, cls) {
  const el = document.querySelector(`[data-badge="${name}"]`);
  if (el) { el.className = "badge " + (cls || ""); el.textContent = text; }
}
function stepBadge(name, info, doneText) {
  const st = info?.status;
  if (st === "running") badge(name, "진행 중", "running");
  else if (st === "done") badge(name, doneText || "완료", "done");
  else if (st === "skipped") badge(name, "생략", "");
  else if (st === "error") badge(name, "오류", "error");
  else badge(name, "대기", "");
}

function renderJob(job) {
  const st = job.steps;
  const r = job.result;

  // 1. 영상
  const stepVideo = $("#step-video");
  stepVideo.classList.remove("hidden");
  if (!rendered.video) {
    const v = $("#video");
    v.src = job.video_url;
    rendered.video = true;
  }
  badge("video", job.status === "queued" ? "대기열" : esc(job.source_name), job.status === "queued" ? "running" : "done");
  if (r && !rendered.videoMeta) { renderVideoMeta(r.caption.meta, job); rendered.videoMeta = true; }
  else if (!r && !rendered.videoMeta) $("#video-meta").innerHTML = `<dt>파일</dt><dd>${esc(job.source_name)}</dd><dt>전략</dt><dd>${esc(job.params.mode)}</dd>`;

  // 2·3. 이미지 + 설명
  $("#step-images").classList.remove("hidden");
  $("#step-caption").classList.remove("hidden");
  const capInfo = st.caption;
  stepBadge("caption", capInfo, capInfo?.elapsed_sec != null ? `완료 · ${fmt(capInfo.elapsed_sec, 1)}초` : "완료");
  stepBadge("caption2", capInfo, capInfo?.elapsed_sec != null ? `완료 · ${fmt(capInfo.elapsed_sec, 1)}초` : "완료");
  if (job.status === "error" && job.partial_images?.length) badge("caption", "생성됨", "done");
  if (capInfo?.status === "running" && !rendered.capWait) {
    $("#images").innerHTML = `<p class="note">영상에서 사고 구간을 찾고 VLM에 보낼 이미지를 만드는 중입니다...</p>`;
    $("#caption").innerHTML = `<p class="note">VLM이 이미지를 보고 상황을 설명하는 중입니다...</p>`;
    rendered.capWait = true;
  }

  // 4. Laya
  $("#step-checklist").classList.remove("hidden");
  stepBadge("checklist", st.checklist, st.checklist?.elapsed_sec != null ? `완료 · ${fmt(st.checklist.elapsed_sec, 1)}초` : "완료");
  if (st.checklist?.status === "running" && !rendered.clWait) {
    $("#checklist").innerHTML = `<p class="note">Laya가 설명문을 읽고 체크리스트를 판정하는 중입니다...</p>`;
    rendered.clWait = true;
  }
  if (st.checklist?.status === "pending" && !rendered.clPending) {
    $("#checklist").innerHTML = `<p class="note">VLM 설명이 나오면 판정을 시작합니다.</p>`;
    rendered.clPending = true;
  }

  if (r && !rendered.result) {
    renderImages(r.caption);
    renderCaption(r.caption);
    renderChecklist(r.checklist);
    renderQuery(r.query, st.query);
    $("#links").innerHTML = `결과 파일: <a href="${r.report_url}" target="_blank">report.md</a><a href="${r.json_url}" target="_blank">result.json</a> · 전체 ${fmt(job.elapsed_sec, 1)}초`;
    $("#links").classList.remove("hidden");
    rendered.result = true;
  }

  if (job.status === "error" && !rendered.error) {
    const target = st.checklist?.status === "error" ? "#checklist" : "#caption";
    $(target).innerHTML = `<div class="error-box">분석 중 오류가 발생했습니다.\n${esc(job.error)}</div>`;
    // VLM 호출 전에 만들어진 입력 이미지는 실패해도 보여줌
    if (!r) {
      if (job.partial_images?.length) {
        renderImages({ images: job.partial_images });
      } else {
        $("#images").innerHTML = `<p class="note">입력 이미지를 만들기 전에 오류가 발생했습니다.</p>`;
      }
    }
    rendered.error = true;
  }
}

function usageText(u) {
  if (!u || !u.calls) return "-";
  let t = `입력 ${u.prompt_tokens.toLocaleString()} · 출력 ${u.completion_tokens.toLocaleString()}`;
  if (u.thinking_tokens) t += ` (+추론 ${u.thinking_tokens.toLocaleString()})`;
  t += " 토큰";
  if (u.provider === "ollama") return `${t} · 과금 없음 (로컬)`;
  if (u.cost_usd == null) return `${t} · ${esc(u.cost_note || "비용 미산정")}`;
  return `${t} · 약 $${u.cost_usd.toFixed(4)} (₩${Math.round(u.cost_krw).toLocaleString()})`;
}

function renderVideoMeta(meta, job) {
  const rows = [
    ["파일", esc(job.source_name)],
    ["길이", meta.duration_sec != null ? `${fmt(meta.duration_sec, 1)}초` : "-"],
    ["전략", esc(job.params.mode)],
    ["사고 시점 탐지", meta.peak_source === "manual_event_sec" ? "수동 지정" : meta.peak_source ? "자동 (움직임 피크 Top-2)" : "-"],
    ["피크 시점", (meta.detected_peaks_sec || []).map((t) => `${fmt(t, 1)}초`).join(", ") || "-"],
    ["추출 프레임", (meta.sampled_timestamps_sec || []).map((t) => `${fmt(t, 1)}초`).join(", ") || "-"],
    ["VLM", meta.vlm_model ? `${esc(meta.vlm_provider)} / ${esc(meta.vlm_model)}` : "-"],
    ["토큰 · 비용", usageText(job.result?.caption?.usage)],
  ];
  let html = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  const dur = meta.duration_sec;
  if (dur && (meta.sampled_timestamps_sec || []).length) {
    const marks = [];
    (meta.detected_peaks_sec || []).forEach((t) => marks.push(`<span class="mark peak" style="left:${(t / dur) * 100}%" data-t="${t}" title="피크 ${fmt(t, 1)}초"></span>`));
    meta.sampled_timestamps_sec.forEach((t, i) => marks.push(`<span class="mark ${i === 0 && job.params.mode === "storyboard" ? "bg" : ""}" style="left:${(t / dur) * 100}%" data-t="${t}" title="추출 ${fmt(t, 1)}초"></span>`));
    html += `<div class="timeline" title="표시를 누르면 영상이 해당 시점으로 이동합니다"><div class="timeline-bar">${marks.join("")}</div>
      <div class="timeline-legend"><span><i style="background:var(--bad)"></i>움직임 피크</span><span><i style="background:var(--accent)"></i>배경 프레임</span><span><i style="background:var(--ink-3)"></i>스토리보드 프레임</span></div></div>`;
  }
  $("#video-meta").innerHTML = html;
  $("#video-meta").querySelectorAll(".mark").forEach((m) => m.addEventListener("click", () => { const v = $("#video"); v.currentTime = Number(m.dataset.t); v.pause(); }));
}

function renderImages(cap) {
  if (!cap.images.length) {
    $("#images").innerHTML = `<p class="note">VLM을 거치지 않았습니다 (설명을 직접 입력함).</p>`;
    return;
  }
  $("#images").innerHTML = cap.images.map((im) => `
    <figure><img src="${im.url}" alt="${esc(im.name)}"><figcaption>${esc(IMAGE_LABELS[im.name] || im.name)}</figcaption></figure>`).join("");
  $("#images").querySelectorAll("img").forEach((img) => img.addEventListener("click", () => {
    const lb = document.createElement("div");
    lb.className = "lightbox";
    lb.innerHTML = `<img src="${img.src}">`;
    lb.addEventListener("click", () => lb.remove());
    document.body.appendChild(lb);
  }));
}

function renderCaption(cap) {
  let html;
  if (cap.sections.length >= 4) {
    html = `<div class="desc">` + cap.sections.map((s) => {
      const incident = s.no === "6" && !/normal unobstructed/i.test(s.text);
      return `<div class="k"><b>${s.no}</b>${esc(SECTION_LABELS[s.no] || s.label)}</div><div class="v ${incident ? "incident" : ""}">${esc(s.text)}</div>`;
    }).join("") + `</div>`;
  } else {
    html = `<pre class="raw">${esc(cap.description || "(빈 응답)")}</pre><p class="note warn">VLM 응답이 6줄 형식이 아니어서 원문 그대로 표시합니다.</p>`;
  }
  if (cap.mode !== "custom_text") html += `<p class="note">VLM 호출 ${cap.vlm_calls}회 · 사용 프레임 ${cap.frames_used}장 · ${fmt(cap.elapsed_sec, 1)}초</p>`;
  $("#caption").innerHTML = html;
}

function renderChecklist(cl) {
  const items = Object.fromEntries(cl.items.map((i) => [i.key, i]));
  const acc = cl.has_accident_scene;
  let html = `<div class="verdict ${acc ? "accident" : "normal"}">
      <strong>${acc ? "사고 장면 있음" : "사고 장면 없음 (정상 주행)"}</strong>
      <span>사고 확률 ${fmt(cl.has_accident_scene_prob)} · 기준 ${fmt(threshold)}${cl.explicit_normal_guard ? " · VLM이 6번 줄에서 정상 주행을 명시해 무사고로 확정" : ""}</span>
    </div>
    <div class="cl-hint">
      <span>각 항목을 누르면 <b>다른 선택지들의 확률</b>까지 펼쳐서 볼 수 있습니다.</span>
      <button type="button" class="cl-toggle-all" aria-expanded="false">모두 펼치기</button>
    </div>
    <table class="cl"><thead><tr><th>항목</th><th>판정</th><th>신뢰도</th><th class="chev-col"><span class="sr-only">선택지 확률</span></th></tr></thead><tbody>`;
  ITEM_ORDER.forEach((key) => {
    const it = items[key];
    if (!it) return;
    const [label, kind] = ITEM_LABELS[key];
    const conf = it.confidence ?? 0;
    const low = it.choice && conf < threshold;
    const probs = Object.entries(it.probabilities || {}).sort((a, b) => b[1] - a[1]);
    const expandable = probs.length > 0;
    html += `<tr class="row${expandable ? " expandable" : ""}" data-key="${key}"${expandable ? ` tabindex="0" aria-expanded="false" title="눌러서 선택지별 확률 보기"` : ""}>
        <td class="item">${label}<small>${kind}</small></td>
        <td class="answer">${esc(choiceLabel(it.choice))}${low ? `<span class="lowconf">신뢰도 낮음</span>` : ""}<small>${esc(it.choice || "-")}</small></td>
        <td><div class="confbar"><div class="track"><div class="fill ${low ? "low" : ""}" style="width:${conf * 100}%"></div></div><span>${fmt(conf)}</span></div></td>
        <td class="chev-col">${expandable ? `<span class="chev" aria-hidden="true">선택지 ${probs.length}개 <i>▾</i></span>` : ""}</td>
      </tr>`;
    if (expandable) {
      html += `<tr class="probs hidden" data-probs="${key}"><td colspan="4">` + probs.map(([c, p]) => `
          <div class="prob ${c === it.choice ? "picked" : ""}"><span>${esc(choiceLabel(c))}</span><div class="track"><div class="fill" style="width:${p * 100}%"></div></div><span class="pv">${fmt(p)}</span></div>`).join("") + `</td></tr>`;
    }
  });
  html += `</tbody></table><p class="note">판정 ${fmt(cl.elapsed_sec, 1)}초</p>`;
  const box = $("#checklist");
  box.innerHTML = html;
  const rows = [...box.querySelectorAll("tr.row.expandable")];
  const allBtn = box.querySelector(".cl-toggle-all");
  const setOpen = (row, open) => {
    box.querySelector(`tr[data-probs="${row.dataset.key}"]`).classList.toggle("hidden", !open);
    row.classList.toggle("open", open);
    row.setAttribute("aria-expanded", String(open));
  };
  const syncAllBtn = () => {
    const allOpen = rows.length > 0 && rows.every((r) => r.classList.contains("open"));
    allBtn.textContent = allOpen ? "모두 접기" : "모두 펼치기";
    allBtn.setAttribute("aria-expanded", String(allOpen));
  };
  rows.forEach((row) => {
    const toggle = () => { setOpen(row, !row.classList.contains("open")); syncAllBtn(); };
    row.addEventListener("click", toggle);
    row.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
  });
  allBtn.classList.toggle("hidden", rows.length === 0);
  allBtn.addEventListener("click", () => {
    const open = allBtn.getAttribute("aria-expanded") !== "true";
    rows.forEach((r) => setOpen(r, open));
    syncAllBtn();
  });
}

function renderQuery(q, info) {
  const box = $("#step-query");
  box.classList.remove("hidden");
  if (q.skipped) {
    badge("query", "생략", "");
    $("#query").innerHTML = `<p class="note">DB가 연결되지 않아 과실비율 조회는 건너뛰었습니다.</p>`;
    return;
  }
  badge("query", `${q.records.length}건 · Level ${q.matched_level}`, "done");
  $("#query").innerHTML = q.records.map((r) => `
      <div class="case"><h4>[${esc(r.chart_code)}] ${esc(r.title)}</h4>
        <p><b>기본 과실비율</b> ${esc(r.base_fault_ratio)}</p>
        <p><b>법적 근거</b> ${esc(r.legal_basis)}</p></div>`).join("")
    + `<details style="margin-top:10px"><summary class="note">생성된 SQL 보기</summary><pre class="sql">${esc(q.generated_sql)}</pre></details>`;
}

// ---------------- 시작 ----------------
refreshHealth();
loadSamples();
setInterval(refreshHealth, 15000);
