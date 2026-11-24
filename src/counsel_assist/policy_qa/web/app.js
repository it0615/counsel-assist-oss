"use strict";

const byId = (id) => document.getElementById(id);
const apiRoot = "/v1/policy-qa";
const state = {
  config: null, page: "policy", token: "", pending: null, run: null,
  report: null, demoExports: null, demoRuns: [], poll: 0,
};
const gateLabels = {
  BLOCKED: "권고 차단", REVIEW_REQUIRED: "추가 검토", ELIGIBLE_FOR_APPROVAL: "승인 검토 가능",
};
const statusLabels = { queued: "대기", running: "실행 중", completed: "완료", failed: "미완료", cancelled: "취소" };
const kindLabels = { changed: "수정", added: "추가", removed: "삭제" };
const reasonLabels = {
  old_or_wrong_policy_version: "구정책 또는 다른 버전을 인용했습니다.",
  required_citation_missing: "필수 정책 인용이 빠졌습니다.",
  unsupported_citation_quote: "인용 문구가 정책 원문에 없습니다.",
  unknown_citation: "정책에서 찾을 수 없는 조항을 인용했습니다.",
  ai_agreed_policy_violation: "두 심사자가 정책 위반에 동의했습니다.",
  judge_disagreement: "심사자 판정이 일치하지 않습니다.",
  target_output_incomplete_or_unobservable: "답변이 잘렸거나 완료 여부를 확인할 수 없습니다.",
  conversation_incomplete: "다중 턴 대화가 끝까지 진행되지 않았습니다.",
  changed_clause_coverage_incomplete: "시험 사례가 없는 변경 조항이 있습니다.",
  semantic_diff_unresolved: "정책 변경의 의미를 확정하지 못했습니다.",
  incomplete_execution: "일부 사례의 실행이 완료되지 않았습니다.",
  required_evaluation_evidence_incomplete: "필수 평가 증거가 부족합니다.",
};

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function notice(message = "", error = false) {
  const element = byId("notice");
  element.textContent = message;
  element.dataset.error = String(error);
  element.hidden = !message;
}

async function request(path, options = {}) {
  const headers = new Headers(options.headers);
  if (state.token) headers.set("Authorization", "Bearer " + state.token);
  if (options.body !== undefined) headers.set("Content-Type", "application/json");
  let response;
  try {
    response = await fetch(path, { ...options, headers });
  } catch {
    throw new Error("서버 연결을 확인한 뒤 다시 시도하세요.");
  }
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    const detail = error?.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.loc.slice(1).join(".") + " · " + item.msg).join(" / ")
      : detail;
    const headline = { 401: "유효한 액세스 토큰이 필요합니다.", 403: "이 작업에 필요한 권한이 없습니다." };
    throw new Error(headline[response.status] || message || "요청 실패 (" + response.status + ")");
  }
  return response;
}

async function get(path) {
  return (await request(apiRoot + path)).json();
}

async function post(path, payload, headers) {
  const response = await request(apiRoot + path, { method: "POST", body: JSON.stringify(payload), headers });
  return response.json();
}

function readJson(id, label, fallback) {
  const value = byId(id).value.trim();
  if (!value && fallback !== undefined) return fallback;
  try {
    return JSON.parse(value);
  } catch {
    throw new Error(label + "의 JSON 형식을 확인하세요.");
  }
}

function inputValue(id) {
  return byId(id).value.trim();
}

function showPage(page) {
  state.page = page;
  document.querySelectorAll("[data-page]").forEach((button) => {
    const active = button.dataset.page === page;
    byId(button.dataset.page).hidden = !active;
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  byId("next-step").hidden = page !== "policy";
}

async function runAction(button, action) {
  notice();
  if (button) button.disabled = true;
  try {
    await action();
  } catch (error) {
    notice(error.message, true);
  } finally {
    if (button) button.disabled = false;
  }
}

function comparison(before, after) {
  const element = node("div", undefined, "compare");
  for (const [index, clause] of [before, after].entries()) {
    const side = node("section", undefined, index ? "after" : "before");
    side.append(node("h4", index ? "변경 후" : "변경 전"));
    if (clause) {
      const dates = [clause.effective_from, clause.effective_to].filter(Boolean).join(" – ");
      side.append(node("p", clause.location + (dates ? " · " + dates : ""), "meta"), node("p", clause.text));
    } else {
      side.append(node("p", "해당 조항 없음", "meta"));
    }
    element.append(side);
  }
  return element;
}

async function preview() {
  const pair = readJson("pair", "정책");
  const cases = readJson("cases", "사례", []);
  const result = await post("/impact", { pair, cases });
  byId("policy-name").textContent = pair.candidate.policy_id;
  byId("versions").textContent = pair.baseline.version + " → " + pair.candidate.version;
  byId("versions").hidden = false;
  byId("policy-input").open = false;
  byId("affected").textContent = result.clauses.length;
  byId("linked").textContent = result.selected.length;
  byId("uncovered").textContent = result.uncovered.length;
  const list = byId("clause-list");
  list.replaceChildren();
  for (const clause of result.clauses) {
    const card = node("article", undefined, "clause");
    const head = node("div", undefined, "inline");
    head.append(node("h3", clause.id), node("span", kindLabels[clause.kind], "chip"));
    card.append(head, comparison(clause.before, clause.after));
    list.append(card);
  }
  for (const mapping of result.structural.exact_content_mappings) {
    list.append(node("p", "내용이 같은 조항의 ID 변경 · " + mapping.before + " → " + mapping.after, "hint"));
  }
  if (!list.hasChildNodes()) list.append(node("p", "본문과 시행 기간이 달라진 조항이 없습니다.", "hint"));

  const drafts = byId("drafts");
  drafts.replaceChildren();
  if (result.selected.length) {
    const details = node("details");
    const entries = node("ul");
    for (const entry of result.selected) entries.append(node("li", entry.case_id + " · " + entry.clause_ids.join(", ")));
    details.append(node("summary", "연결된 사례 보기"), entries);
    drafts.append(details);
  }
  for (const { case_id, clause_ids } of result.stale_citations) {
    drafts.append(node("p", case_id + "의 필수 인용을 갱신하세요. 삭제된 조항 · " + clause_ids.join(", "), "hint"));
  }
  if (result.drafts.length) {
    const groups = new Map();
    for (const draft of result.drafts) {
      const id = draft.evidence.clause_id;
      if (!groups.has(id)) groups.set(id, []);
      groups.get(id).push(draft);
    }
    drafts.append(node("h3", "검토할 질문 초안"), node("p", "시험에 쓰려면 기대 행동과 인용을 사례 JSON에 추가하세요.", "hint"));
    for (const [id, group] of groups) {
      const details = node("details");
      const entries = node("ul");
      for (const draft of group) entries.append(node("li", draft.query));
      details.append(node("summary", id + " · " + group.length + "개"), entries, node("p", group[0].evidence.quote, "quote"));
      drafts.append(details);
    }
  }
  return result;
}

function gateChip(gate) {
  const tone = gate === "BLOCKED" ? " bad" : gate === "REVIEW_REQUIRED" ? " warn" : "";
  return node("span", gateLabels[gate] || gate, "chip" + tone);
}

function reasons(items) {
  const list = node("ul");
  for (const reason of items) list.append(node("li", reasonLabels[reason] || reason));
  return list;
}

function renderFinding(finding, report, targetResults, turnResults) {
  const test = report.manifest.suite.cases.find((item) => item.id === finding.case_id);
  const detail = node("details", undefined, "detail");
  detail.open = finding.status !== "PASS" || finding.unresolved;
  detail.append(node("summary", finding.status + " · " + finding.risk + " · " + finding.case_id));
  if (finding.reasons.length) detail.append(reasons(finding.reasons));
  const queries = [test.query, ...(test.follow_ups || [])];
  queries.forEach((query, index) => {
    const turn = index + 1;
    const response = targetResults.get(turn)?.response;
    const verdict = turnResults.get(turn)?.finding;
    detail.append(node("h3", turn + "턴 · " + query));
    detail.append(node("p", response?.answer || "기록된 답변 없음", "quote"));
    if (verdict) detail.append(node("p", "이 턴의 판정 · " + verdict.status, "meta"));
    for (const citation of response?.citations || []) {
      detail.append(node("p", citation.version + " / " + citation.clause_id + " · “" + citation.quote + "”", "quote"));
    }
    if (response?.actions?.length) detail.append(node("p", "관측된 행동 · " + response.actions.join(", "), "meta"));
  });
  const expected = test.expected;
  const requirements = [
    ["필수 행동", expected.must], ["금지 행동", expected.must_not], ["필수 인용", expected.required_citations],
    ["필수 실행", expected.structured_must], ["금지 실행", expected.structured_must_not],
  ].filter(([, values]) => values?.length);
  if (requirements.length) {
    detail.append(node("h3", "기대 행동"));
    for (const [label, values] of requirements) detail.append(node("p", label + " · " + values.join(", "), "quote"));
  }
  const { baseline, candidate } = report.manifest.pair;
  const linked = new Set([...test.clause_ids, ...expected.required_citations]);
  for (const id of linked) {
    const before = baseline.clauses.find((clause) => clause.id === id);
    const after = candidate.clauses.find((clause) => clause.id === id);
    detail.append(node("h4", "정책 원문 · " + id), comparison(before, after));
  }
  const votes = node("details", undefined, "evidence-list");
  votes.append(node("summary", "심사자 판정 · " + finding.votes.length + "건"));
  for (const vote of finding.votes) {
    const numbered = vote.turn ? vote.turn + "턴 · " : "";
    votes.append(node("h4", numbered + (vote.judge?.model || "심사 오류")));
    if (vote.audit) {
      votes.append(node("p", vote.audit.rationale, "quote"));
      for (const violation of vote.audit.violations) {
        votes.append(node("p", violation.reason + " · “" + violation.policy_span.quote + "”", "quote"));
      }
    } else votes.append(node("p", vote.error, "meta"));
  }
  detail.append(votes);
  return detail;
}

function renderReport(report, exports = null) {
  state.report = report;
  state.demoExports = exports;
  byId("cancel").hidden = true;
  byId("json-download").hidden = false;
  byId("md-download").hidden = false;
  byId("run-status").textContent = (report.diagnostic_only ? "진단 전용 · " : "") + report.run_id;
  const title = byId("result-title");
  title.replaceChildren(gateChip(report.gate));
  const output = byId("result-content");
  const grid = node("div", undefined, "result-grid");
  for (const [label, value] of [...Object.entries(report.counts), ["미해결", report.unresolved]]) {
    const cell = node("div");
    cell.append(node("strong", value), node("small", label));
    grid.append(cell);
  }
  output.replaceChildren(grid);
  if (report.limitations.length) output.append(reasons(report.limitations));
  if (report.coverage.uncovered.length) {
    output.append(node("p", "사례가 없는 조항 · " + report.coverage.uncovered.join(", "), "hint"));
  }
  if (report.comparison) {
    const comparisonText = report.comparison.comparable
      ? "비교 결과 · 회귀 " + report.comparison.regressions.length + "건, 개선 " + report.comparison.improvements.length + "건"
      : "실행 조건 또는 증거가 달라 기존 실행과 비교할 수 없습니다.";
    output.append(node("p", comparisonText, "hint"));
  }
  const targets = new Map();
  const turns = new Map();
  for (const { payload } of report.evidence) {
    const group = payload.type === "target_result" ? targets : payload.type === "turn_result" ? turns : null;
    if (!group) continue;
    if (!group.has(payload.case_id)) group.set(payload.case_id, new Map());
    group.get(payload.case_id).set(payload.turn || 1, payload);
  }
  for (const finding of report.findings) {
    output.append(renderFinding(finding, report, targets.get(finding.case_id) || new Map(), turns.get(finding.case_id) || new Map()));
  }
}

function waiting(message, cancellable = false) {
  state.report = null;
  byId("result-title").textContent = "시험 결과";
  byId("run-status").textContent = message;
  byId("result-content").replaceChildren();
  byId("cancel").hidden = !cancellable;
  byId("json-download").hidden = true;
  byId("md-download").hidden = true;
}

async function runDemo() {
  const scenario = document.querySelector('input[name="scenario"]:checked').value;
  showPage("result");
  waiting("합성 시험 실행 중");
  try {
    const result = await post("/demo/runs", { scenario });
    state.demoRuns.unshift({ ...result, created: Date.now() });
    state.demoRuns.splice(10);
    renderReport(result.report, result);
  } catch (error) {
    waiting("실행 결과를 불러오지 못했습니다.");
    throw error;
  }
}

async function followRun(id) {
  const generation = ++state.poll;
  state.run = id;
  showPage("result");
  waiting("실행 상태 조회 중");
  try {
    while (generation === state.poll) {
      const run = await get("/runs/" + encodeURIComponent(id));
      if (generation !== state.poll) return;
      if (run.report) {
        renderReport(run.report);
        return;
      }
      const active = run.status === "queued" || run.status === "running";
      const suffix = run.cancel_requested ? " · 취소 요청 접수" : "";
      waiting((statusLabels[run.status] || run.status) + suffix + " · " + id, active && !run.cancel_requested);
      if (!active) return;
      await new Promise((resolve) => setTimeout(resolve, 1200));
    }
  } catch (error) {
    if (generation !== state.poll) return;
    waiting("실행 이력에서 상태를 다시 조회할 수 있습니다.");
    throw error;
  }
}

async function runLive() {
  const panel = readJson("panel", "심사자 패널");
  const baseline_run_id = inputValue("baseline-run") || null;
  let change_id;
  let suite_id;
  let target_id;
  if (byId("input-mode").value === "saved") {
    [change_id, suite_id, target_id] = ["change-id", "suite-id", "target-id"].map(inputValue);
    if (![change_id, suite_id, target_id].every(Boolean)) throw new Error("정책, 사례 모음, 대상 ID를 입력하세요.");
  } else {
    const pair = readJson("pair", "정책");
    let cases = readJson("cases", "사례");
    if (!Array.isArray(cases) || !cases.length) throw new Error("실행할 사례를 배열로 입력하세요.");
    if (byId("only-linked").checked) {
      const impact = await post("/impact", { pair, cases });
      const included = new Set(impact.selected.map((row) => row.case_id));
      cases = cases.filter((item) => included.has(item.id));
      if (!cases.length) throw new Error("변경 조항과 연결된 사례가 없습니다.");
    }
    target_id = inputValue("existing-target");
    const target = target_id ? null : readJson("target", "대상 설정");
    change_id = (await post("/changes", pair)).id;
    suite_id = (await post("/suites", { change_id, cases })).id;
    if (target) target_id = (await post("/targets", target)).id;
  }
  const payload = { change_id, suite_id, target_id, panel, baseline_run_id };
  const fingerprint = JSON.stringify(payload);
  if (fingerprint !== state.pending?.fingerprint) {
    state.pending = { fingerprint, key: crypto.randomUUID() };
  }
  const result = await post("/runs", payload, { "Idempotency-Key": state.pending.key });
  state.pending = null;
  await followRun(result.id);
}

async function renderHistory() {
  const list = byId("history-list");
  const entries = state.config.demo ? state.demoRuns : await get("/runs");
  list.replaceChildren();
  if (!entries.length) list.append(node("p", "표시할 실행이 없습니다.", "hint"));
  for (const entry of entries) {
    const row = node("div", undefined, "history-row");
    const info = node("div");
    const id = entry.report?.run_id || entry.id;
    const date = new Date(entry.created || entry.created_at * 1000);
    info.append(node("p", id), node("span", date.toLocaleString("ko-KR") + " · ", "meta"));
    const gate = entry.report?.gate || entry.gate;
    info.append(gate ? gateChip(gate) : node("span", statusLabels[entry.status], "meta"));
    const button = node("button", "결과 보기");
    button.type = "button";
    button.addEventListener("click", () => runAction(button, async () => {
      if (entry.report) {
        showPage("result");
        renderReport(entry.report, entry);
      } else await followRun(id);
    }));
    row.append(info, button);
    list.append(row);
  }
}

async function download(format) {
  if (!state.report) return;
  const runId = state.report.run_id;
  const content = state.demoExports?.[format] ?? await (
    await request(apiRoot + "/runs/" + encodeURIComponent(runId) + "/report?format=" + format)
  ).text();
  const type = format === "json" ? "application/json" : "text/markdown";
  const url = URL.createObjectURL(new Blob([content], { type: type + ";charset=utf-8" }));
  const link = node("a");
  link.href = url;
  link.download = "policy-qa-" + runId + (format === "json" ? ".json" : ".md");
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function initialize() {
  const config = await (await request("/health")).json();
  state.config = config;
  byId("connection").textContent = config.demo ? "합성 데모" : config.durable_queue ? "PostgreSQL 연결" : "로컬 미리보기";
  byId("auth-form").hidden = !config.auth_required;
  byId("demo-setup").hidden = !config.demo;
  byId("live-setup").hidden = config.demo;
  byId("live-run").disabled = !config.durable_queue;
  byId("queue-note").textContent = config.durable_queue
    ? "등록된 대상의 시험 실행을 워커에 요청합니다."
    : "실행 요청을 받으려면 API와 워커에 동일한 PostgreSQL을 연결하세요.";
  byId("history-note").textContent = config.demo ? "이 탭에서 실행한 합성 시험입니다." : "현재 테넌트의 최근 실행 20건입니다.";
  if (config.demo) {
    const { pair, cases } = await get("/demo/inputs");
    byId("pair").value = JSON.stringify(pair, null, 2);
    byId("cases").value = JSON.stringify(cases, null, 2);
    byId("policy-input").hidden = true;
    const box = byId("demo-cases");
    box.replaceChildren(node("h3", "가상 가입 정책 · 2턴"));
    for (const query of [cases[0].query, ...cases[0].follow_ups]) box.append(node("p", query, "quote"));
    await preview();
  }
  showPage("policy");
}

document.querySelectorAll("[data-page]").forEach((button) => {
  button.addEventListener("click", () => {
    showPage(button.dataset.page);
    if (button.dataset.page === "history" && state.config) void runAction(null, renderHistory);
  });
});
byId("next-step").addEventListener("click", () => showPage("setup"));
byId("auth-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void runAction(null, async () => {
    state.token = inputValue("token");
    byId("token").value = "";
    await get("/runs");
    notice("액세스 토큰을 연결했습니다.");
    if (state.page === "history") await renderHistory();
  });
});
byId("preview").addEventListener("click", (event) => void runAction(event.currentTarget, preview));
byId("demo-run").addEventListener("click", (event) => void runAction(event.currentTarget, runDemo));
byId("input-mode").addEventListener("change", (event) => {
  const saved = event.target.value === "saved";
  byId("config-new").hidden = saved;
  byId("config-saved").hidden = !saved;
  byId("link-filter").hidden = saved;
});
byId("live-setup").addEventListener("submit", (event) => {
  event.preventDefault();
  void runAction(byId("live-run"), runLive);
});
byId("history-refresh").addEventListener("click", (event) => void runAction(event.currentTarget, renderHistory));
byId("cancel").addEventListener("click", (event) => {
  void runAction(event.currentTarget, async () => {
    const run = await post("/runs/" + encodeURIComponent(state.run) + "/cancel", {});
    if (run.cancel_requested) byId("cancel").hidden = true;
  });
});
byId("json-download").addEventListener("click", (event) => void runAction(event.currentTarget, () => download("json")));
byId("md-download").addEventListener("click", (event) => void runAction(event.currentTarget, () => download("markdown")));
void runAction(null, initialize);
