"use strict";
// app.js içindeki yardımcıları (h, tr, api, card, tag, select, citation, route, runLink, main, state) kullanır.

const JSON_HEADERS = {"Content-Type": "application/json"};
const AGENT_NAMES = {
  web: ["Web", "Web"], academic: ["Akademik", "Academic"], technical: ["Teknik", "Technical"],
  evidence: ["Kanıt", "Evidence"],
};
const agentName = key => AGENT_NAMES[key] ? tr(...AGENT_NAMES[key]) : key;
const providerOptions = () => [["evren", tr("EVREN (Uzak API)", "EVREN (Remote API)")], ["local_llm", tr("Okul LLM (OpenAI uyumlu)", "School LLM (OpenAI compatible)")]];
const postJson = (path, body) => api(path, {method: "POST", headers: JSON_HEADERS, body: JSON.stringify(body)});

// ---------- Gezinme ----------
function mainNav() {
  const items = [["/", "Yeni araştırma", "New research"], ["/settings", "Ayarlar", "Settings"]];
  return `<nav class="main-nav" aria-label="${tr("Ana gezinme", "Main navigation")}">${items.map(([path, t, e]) =>
    `<a href="#${path}" data-nav="${path}">${tr(t, e)}</a>`).join("")}</nav>`;
}
function updateNav() {
  const path = route().split("?")[0];
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === path) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("hashchange", updateNav);
setTimeout(updateNav, 0);

function routeExtra(here, revision) {
  const path = here.split("?")[0];
  setTimeout(updateNav, 0);
  if (path === "/plan") { renderPlanPage(); return true; }
  return false;
}

// ---------- HITL: araştırma planı ----------
function openPlanReview(payload) {
  state.planDraft = {payload, plan: null, info: null, error: null, loading: false};
  if (route() === "/plan") renderPlanPage();
  else location.hash = "#/plan";
}

async function loadPlan() {
  const pd = state.planDraft;
  pd.loading = true;
  pd.error = null;
  renderPlanPage();
  const p = pd.payload;
  try {
    const result = await postJson("/api/research/plan", {
      question: p.question, mode: p.mode, depth: p.depth, language: p.language,
      llm_provider: p.llm_provider, preset_key: p.preset_key, options: p.options || {},
    });
    pd.info = result;
    pd.plan = JSON.parse(JSON.stringify(result.plan));
  } catch (error) { pd.error = error.message; }
  pd.loading = false;
  if (route() === "/plan" && state.planDraft === pd) renderPlanPage();
}

function collectPlan() {
  const pd = state.planDraft;
  const form = document.querySelector("#plan-form");
  if (!pd?.plan || !form) return;
  const data = new FormData(form);
  pd.plan.plan_summary = String(data.get("plan_summary") || "");
  pd.plan.initial_queries = String(data.get("initial_queries") || "").split("\n").map(x => x.trim()).filter(Boolean);
  pd.plan.sub_questions = pd.plan.sub_questions.map((sq, i) => ({
    ...sq, text: String(data.get("sq_text_" + i) || ""), scope_note: String(data.get("sq_scope_" + i) || ""),
  }));
}

function renderPlanPage() {
  const pd = state.planDraft;
  document.title = tr("Araştırma planı", "Research plan") + " · " + name();
  if (!pd) {
    main.innerHTML = `<h1>${tr("Araştırma planı", "Research plan")}</h1>${card(tr("Plan yok", "No plan"),
      `<p>${tr("Ana sayfada \"planı incele\" seçeneğini işaretleyip araştırmayı başlatın.", "Tick \"review the plan\" on the home page and start the research.")}</p><a href="#/">${tr("Ana sayfa", "Home")}</a>`)}`;
    return;
  }
  if (!pd.plan && !pd.loading && !pd.error) { void loadPlan(); return; }
  const head = `<h1>${tr("Araştırma planını incele", "Review the research plan")}</h1><p class="muted">${h(pd.payload.question)}</p>`;
  if (pd.loading) { main.innerHTML = head + `<p role="status">${tr("Plan hazırlanıyor…", "Preparing the plan…")}</p>`; return; }
  if (pd.error) {
    main.innerHTML = head + `<p class="bad alert" role="alert">${h(pd.error)}</p><div class="row">
      <button type="button" data-plan-action="regenerate">${tr("Tekrar dene", "Try again")}</button>
      <button type="button" data-plan-action="skip">${tr("Plansız (otomatik) başlat", "Start automatically without review")}</button>
      <button type="button" data-plan-action="cancel">${tr("Vazgeç", "Cancel")}</button></div>`;
    return;
  }
  const info = pd.info;
  const plan = pd.plan;
  const engineTag = tag(tr("Planlayan", "Planned by") + ": " + engineName(info.engine), info.engine === "local_fallback" ? "warn" : "");
  const agentsHtml = (info.agents || []).map(a => `<li><strong>${h(agentName(a.agent))}</strong>
    · ${h((a.sub_question_ids || []).join(", ") || "—")}<br><small>${(a.queries || []).map(q => h(q)).join(" · ") || tr("Sorgu yok", "No queries")}</small></li>`).join("");
  const skipped = (info.skipped_agents || []).length ? `<p class="warn alert">${tr("Arama bütçesi nedeniyle atlanan ajanlar", "Agents skipped due to search budget")}: ${info.skipped_agents.map(agentName).map(h).join(", ")}</p>` : "";
  const sqs = plan.sub_questions.map((sq, i) => `<fieldset class="plan-sq"><legend>SQ${i + 1}
      ${(sq.assigned_agents || []).map(a => tag(agentName(a))).join(" ")}</legend>
    <label>${tr("Alt soru", "Subquestion")}<textarea name="sq_text_${i}" rows="2" minlength="5" maxlength="400" required>${h(sq.text)}</textarea></label>
    <label>${tr("Kapsam notu", "Scope note")}<input name="sq_scope_${i}" maxlength="400" value="${h(sq.scope_note || "")}"></label>
    <button type="button" data-plan-remove="${i}" ${plan.sub_questions.length <= 1 ? "disabled" : ""}>${tr("Kaldır", "Remove")}</button></fieldset>`).join("");
  main.innerHTML = head + `<div class="row">${engineTag}${tag(tr("Kapsam", "Scope") + ": " + h(info.research_mode))}
      ${tag(tr("Model çağrısı", "Model calls") + ": " + (info.model_calls ?? 0))}</div>
    ${info.engine === "local_fallback" ? `<p class="warn alert">${tr("Plan, dil modeli yerine yerel yedek motorla üretildi", "The plan was produced by the local fallback engine instead of a language model")}: ${h(info.fallback_reason || "")}</p>` : ""}
    <form id="plan-form" class="card" novalidate>
      <label>${tr("Plan özeti", "Plan summary")}<textarea name="plan_summary" rows="2" maxlength="1000">${h(plan.plan_summary || "")}</textarea></label>
      <h2>${tr("Alt sorular", "Subquestions")}</h2>${sqs}
      <button type="button" data-plan-action="add" ${plan.sub_questions.length >= 8 ? "disabled" : ""}>${tr("Alt soru ekle", "Add subquestion")}</button>
      <label>${tr("Başlangıç arama sorguları (her satıra bir; en fazla 6)", "Initial search queries (one per line; max 6)")}
        <textarea name="initial_queries" rows="3">${h((plan.initial_queries || []).join("\n"))}</textarea></label>
      <p id="plan-error" class="bad" role="alert" hidden></p>
      <div class="row"><button type="submit" class="primary">${tr("Onayla ve başlat", "Approve and start")}</button>
      <button type="button" data-plan-action="regenerate">${tr("Planı yeniden oluştur", "Regenerate plan")}</button>
      <button type="button" data-plan-action="cancel">${tr("Vazgeç", "Cancel")}</button></div>
    </form>
    ${card(tr("Ajan görev dağılımı (önizleme)", "Agent task allocation (preview)"), `<ul>${agentsHtml || `<li>${tr("Ajan yok", "No agents")}</li>`}</ul>${skipped}
      <small>${tr("Ajan ataması onaydan sonra düzenlenmiş alt sorulara göre yeniden hesaplanır.", "Agent assignment is recomputed from the edited subquestions after approval.")}</small>`)}`;
}

document.addEventListener("click", event => {
  const action = event.target.closest("[data-plan-action]")?.dataset.planAction;
  const remove = event.target.closest("[data-plan-remove]");
  const pd = state.planDraft;
  if (!pd || (!action && !remove)) return;
  if (remove) {
    collectPlan();
    pd.plan.sub_questions.splice(Number(remove.dataset.planRemove), 1);
    renderPlanPage();
  } else if (action === "add") {
    collectPlan();
    pd.plan.sub_questions.push({sq_id: "SQ" + (pd.plan.sub_questions.length + 1), text: "", scope_note: "", assigned_agents: []});
    renderPlanPage();
    document.querySelector(`[name="sq_text_${pd.plan.sub_questions.length - 1}"]`)?.focus();
  } else if (action === "regenerate") {
    pd.plan = null; pd.error = null;
    void loadPlan();
  } else if (action === "skip") {
    state.planDraft = null;
    void startResearch(pd.payload);
  } else if (action === "cancel") {
    state.planDraft = null;
    location.hash = "#/";
  }
});

document.addEventListener("submit", event => {
  if (event.target.id !== "plan-form") return;
  event.preventDefault();
  collectPlan();
  const pd = state.planDraft;
  const error = document.querySelector("#plan-error");
  const sqs = pd.plan.sub_questions.map(sq => ({...sq, text: sq.text.trim()})).filter(sq => sq.text);
  if (!sqs.length || sqs.some(sq => sq.text.length < 5)) {
    error.hidden = false;
    error.textContent = tr("Her alt soru en az 5 karakter olmalı ve en az bir alt soru bulunmalıdır.", "Each subquestion needs at least 5 characters and at least one subquestion is required.");
    return;
  }
  const cut = (v, n) => String(v || "").slice(0, n);
  const plan = pd.plan;
  const approved = {
    plan_summary: cut(plan.plan_summary, 1000), scope_notes: cut(plan.scope_notes, 1000),
    research_purpose: cut(plan.research_purpose, 1000), timeframe: cut(plan.timeframe, 200),
    key_concepts: (plan.key_concepts || []).slice(0, 20).map(k => cut(k, 200)),
    initial_queries: (plan.initial_queries || []).slice(0, 6).map(q => cut(q, 200)),
    sub_questions: sqs.slice(0, 8).map((sq, i) => ({
      sq_id: "SQ" + (i + 1), text: cut(sq.text, 400), scope_note: cut(sq.scope_note, 400),
      search_intent: cut(sq.search_intent, 300), required_evidence: cut(sq.required_evidence, 300),
      assigned_agents: (sq.assigned_agents || []).slice(0, 5),
    })),
  };
  state.planDraft = null;
  void startResearch({...pd.payload, approved_plan: approved});
});

function statusTag(status) {
  const names = {
    grounded: ["Kaynaklarla doğrulandı", "Grounded in sources", "good"], partially_grounded: ["Kısmen doğrulandı", "Partially grounded", "warn"],
    unverified: ["Doğrulanamadı — sonuç olarak gösterilmiyor", "Unverified — not shown as a conclusion", "bad"],
    insufficient_evidence: ["Kanıt yetersiz", "Insufficient evidence", "warn"], extractive: ["Yalnızca ilgili pasajlar (model kullanılmadı)", "Relevant passages only (no model)", "warn"],
  };
  const item = names[status];
  return item ? tag(tr(item[0], item[1]), item[2]) : tag(status || "—");
}

function answerHtml(result, bundle = null) {
  const cites = (result.citations || []).map(c => {
    const links = [];
    if (c.source_id && bundle) links.push(citation(bundle, c.source_id));
    if (c.url && !String(c.url).startsWith("doc://")) links.push(`<a href="${h(c.url)}" target="_blank" rel="noopener noreferrer">${tr("Kaynak", "Source")}</a>`);
    if (c.doi) links.push(`<a href="https://doi.org/${h(c.doi)}" target="_blank" rel="noopener noreferrer">DOI</a>`);
    return `<li><strong>${h(c.label || c.ref)}</strong> ${c.verified ? tag(tr("Birebir alıntı doğrulandı", "Verbatim quote verified"), "good") : tag(tr("Doğrulanmadı", "Not verified"), "warn")} ${c.ocr ? tag(tr(`OCR metni (güven %${Math.round(100 * (c.ocr_confidence || 0))})`, `OCR text (confidence ${Math.round(100 * (c.ocr_confidence || 0))}%)`), "warn") : ""} ${links.join(" ")}
      <blockquote>${h(c.quote)}</blockquote></li>`;
  }).join("");
  const warnings = (result.warnings || []).map(w => `<li>${h(w)}</li>`).join("");
  return `<div class="row">${statusTag(result.status)} ${tag(tr("Motor", "Engine") + ": " + (engineName(result.engine) !== "—" ? engineName(result.engine) : (result.engine || "—")))}
    ${result.model ? tag(result.model) : ""}</div>
    <p>${h(result.answer)}</p>${result.note ? `<p class="muted"><small>${h(result.note)}</small></p>` : ""}
    ${(result.injection_flags || []).length ? `<p class="warn alert">${tr("Kaynak metinde talimat enjeksiyonu girişimi tespit edildi ve ilgili cümleler modele gönderilmedi.", "A prompt-injection attempt was detected in the source text; those sentences were not sent to the model.")}</p>` : ""}
    ${result.rejected_citations ? `<p class="muted"><small>${tr("Birebir eşleşmediği için reddedilen alıntı", "Citations rejected for not matching verbatim")}: ${h(result.rejected_citations)}</small></p>` : ""}
    ${cites ? `<h3>${tr("Kanıtlar", "Evidence")}</h3><ul class="evidence-list">${cites}</ul>` : ""}
    ${warnings ? `<ul class="muted">${warnings}</ul>` : ""}`;
}

// ---------- Rapor sekmeleri ----------
function renderExtraTab(tab, bundle, panel) {
  if (tab === "papers") void renderPapersTab(bundle, panel);
  else if (tab === "verification") void renderVerificationTab(bundle, panel);
  else if (tab === "gaps") renderGapsTab(bundle, panel);
  else if (tab === "chat") void renderChatTab(bundle, panel);
}

function agentSummaryCard(bundle) {
  const items = bundle.report?.agent_summary || [];
  if (!items.length) return "";
  const kind = s => s === "completed" ? "good" : s === "failed" ? "bad" : "warn";
  const label = s => ({completed: tr("Tamamlandı", "Completed"), failed: tr("Başarısız", "Failed"), skipped: tr("Atlandı", "Skipped")}[s] || s);
  return card(tr("Paralel ajan etkinliği", "Parallel agent activity"), `<div class="table-wrap"><table><thead><tr>
    ${[["Ajan", "Agent"], ["Durum", "Status"], ["Alt sorular", "Subquestions"], ["Sorgular", "Queries"], ["Arama", "Searches"], ["Kaynak", "Sources"], ["Süre", "Duration"]].map(([t, e]) => `<th scope="col">${tr(t, e)}</th>`).join("")}
    </tr></thead><tbody>${items.map(a => `<tr><td>${h(agentName(a.agent))}</td><td>${tag(label(a.status), kind(a.status))}${a.error ? `<small>${h(a.error)}</small>` : ""}</td>
    <td>${h(a.sub_question_ids.join(", ") || "—")}</td><td><small>${a.queries.map(h).join("<br>") || "—"}</small></td>
    <td>${a.search_calls}</td><td>${a.sources_found}</td><td>${a.duration_ms} ms</td></tr>`).join("")}</tbody></table></div>`);
}

async function renderPapersTab(bundle, panel) {
  const id = bundle.metadata.run_id;
  const papers = bundle.sources.filter(s => ["academic", "uploaded_document"].includes(s.source_category));
  const list = papers.length ? `<div class="table-wrap"><table><thead><tr>
    ${[["No", "ID"], ["Başlık", "Title"], ["Yazarlar", "Authors"], ["Yıl", "Year"], ["DOI", "DOI"], ["Kapsam", "Scope"], ["Ajan", "Agent"], ["Kullanım", "Use"]].map(([t, e]) => `<th scope="col">${tr(t, e)}</th>`).join("")}
    </tr></thead><tbody>${papers.map(s => {
      const a = s.academic || {};
      return `<tr><td>${h(s.source_id)}</td><td><a href="${runLink(id, "sources")}?source=${encodeURIComponent(s.source_id)}">${h(a.title || s.display_label)}</a></td>
      <td><small>${h((a.authors || []).slice(0, 3).join(", "))}${(a.authors || []).length > 3 ? " et al." : ""}</small></td><td>${h(a.year ?? "—")}</td>
      <td>${a.doi ? `<a href="https://doi.org/${h(a.doi)}" target="_blank" rel="noopener noreferrer">${h(a.doi)}</a>` : "—"}</td>
      <td>${h(a.content_scope || s.retrieval_method)}${a.page_number ? ` · ${tr("s.", "p.")} ${a.page_number}` : ""}</td><td>${h(s.found_by_agent ? agentName(s.found_by_agent) : "—")}</td>
      <td>${s.exclusion_reason ? tag(reasonLabel(s.exclusion_reason), "bad") : tag(tr("Kabul", "Accepted"), "good")}</td></tr>`;
    }).join("")}</tbody></table></div>` : `<p class="muted">${tr("Bu araştırmada akademik makale kaynağı yok. Akademik ya da hibrit kapsamla canlı araştırma başlatın.", "This research has no academic papers. Start a live research with academic or hybrid scope.")}</p>`;
  panel.innerHTML = card(tr("Akademik kaynaklar", "Academic sources"), list) + `<section class="card" id="comparison-box"><h2>${tr("Makale karşılaştırması", "Paper comparison")}</h2><p role="status">${tr("Yükleniyor…", "Loading…")}</p></section>`;
  if (!papers.length) { document.querySelector("#comparison-box").remove(); return; }
  await loadComparison(id, "");
}

async function loadComparison(id, query) {
  const box = document.querySelector("#comparison-box");
  if (!box) return;
  let data;
  try { data = await api(`/api/runs/${encodeURIComponent(id)}/comparison${query ? "?" + query : ""}`); }
  catch (error) { box.innerHTML = `<h2>${tr("Makale karşılaştırması", "Paper comparison")}</h2><p class="bad alert">${h(error.message)}</p>`; return; }
  const builder = `<form id="comparison-build" class="row">${select("llm_provider", tr("Model sağlayıcısı", "LLM provider"), providerOptions(), state.run.metadata.llm_provider || state.draft.llm_provider || "evren")}
    <label class="check"><input type="checkbox" name="use_llm" checked>${tr("Alan çıkarımında dil modeli kullan", "Use language model for field extraction")}</label>
    <button class="primary">${data.exists ? tr("Yeniden oluştur", "Rebuild") : tr("Karşılaştırma tablosu oluştur", "Build comparison table")}</button></form>
    <small>${tr("Her hücre kaynaktan birebir alıntıyla doğrulanır; doğrulanamayan değerler işaretlenir, raporlanmayanlar boş bırakılır.", "Each cell is verified against a verbatim source quote; unverifiable values are flagged and unreported ones are left empty.")}</small>`;
  if (!data.exists) { box.innerHTML = `<h2>${tr("Makale karşılaştırması", "Paper comparison")}</h2>${builder}`; return; }
  const labels = data.labels || {};
  const fields = ["research_objective", "methodology", "dataset", "sample_size", "evaluation_metrics", "key_findings", "limitations"];
  const statusKindMap = {verified: "good", unverified: "warn", not_reported: ""};
  const statusLabel = s => ({verified: tr("Doğrulandı", "Verified"), unverified: tr("Doğrulanamadı", "Unverified"), not_reported: tr("Raporlanmamış", "Not reported")}[s] || s);
  const cell = (row, f) => {
    const v = row.fields?.[f] || {};
    if (v.status === "not_reported" || !v.value) return `<td class="muted"><small>${statusLabel("not_reported")}</small></td>`;
    return `<td>${h(v.value)}<br>${tag(statusLabel(v.status), statusKindMap[v.status])} ${row.source_ids?.[0] ? citation(state.run, row.source_ids[0]) : ""}
      ${v.quote && v.quote !== v.value ? `<details><summary>${tr("Alıntı", "Quote")}</summary><blockquote>${h(v.quote)}</blockquote></details>` : ""}</td>`;
  };
  const params = new URLSearchParams(query);
  const exportBase = `/api/runs/${encodeURIComponent(id)}/comparison/export?`;
  box.innerHTML = `<h2>${tr("Makale karşılaştırması", "Paper comparison")}</h2>
    <div class="row">${tag(tr("Çıkarım", "Extraction") + ": " + data.engine)}${tag(data.rows.length + "/" + data.total_rows + " " + tr("makale", "papers"))}
      ${tag(tr("Model çağrısı", "Model calls") + ": " + (data.model_calls ?? 0))}</div>
    <form id="comparison-filter" class="row" data-run="${h(id)}">
      <label>${tr("Ara", "Search")}<input type="search" name="q" value="${h(params.get("q") || "")}"></label>
      <label>${tr("Yıl (başlangıç)", "Year (from)")}<input type="number" name="year_from" value="${h(params.get("year_from") || "")}"></label>
      <label>${tr("Yıl (bitiş)", "Year (to)")}<input type="number" name="year_to" value="${h(params.get("year_to") || "")}"></label>
      ${select("category", tr("Tür", "Type"), [["", tr("Tümü", "All")], ["academic", tr("Akademik", "Academic")]], params.get("category") || "")}
      <button>${tr("Filtrele", "Filter")}</button>
      <a class="button" href="${exportBase}format=csv&${h(query)}">CSV</a><a class="button" href="${exportBase}format=json&${h(query)}">JSON</a></form>
    <div class="table-wrap"><table class="comparison"><thead><tr><th scope="col">${h(labels.title || "Title")}</th><th scope="col">${h(labels.year || "Year")}</th><th scope="col">${h(labels.authors || "Authors")}</th>
      ${fields.map(f => `<th scope="col">${h(labels[f] || f)}</th>`).join("")}<th scope="col">${h(labels.link || "Link")}</th></tr></thead>
      <tbody>${data.rows.map(row => `<tr><th scope="row">${h(row.title)}<br><small>${h(row.content_scope)}${row.pages?.length ? ` · ${tr("s.", "p.")} ${h(row.pages.join(", "))}` : ""}</small></th>
        <td>${h(row.year ?? "—")}</td><td><small>${h((row.authors || []).slice(0, 3).join(", "))}</small></td>${fields.map(f => cell(row, f)).join("")}
        <td>${row.doi ? `<a href="https://doi.org/${h(row.doi)}" target="_blank" rel="noopener noreferrer">${h(row.doi)}</a>` : row.url ? `<a href="${h(row.url)}" target="_blank" rel="noopener noreferrer">${tr("Bağlantı", "Link")}</a>` : "—"}</td></tr>`).join("")
        || `<tr><td colspan="11">${tr("Filtreye uyan makale yok.", "No papers match the filter.")}</td></tr>`}</tbody></table></div>
    ${(data.comparability_notes || []).length ? `<h3>${tr("Karşılaştırılabilirlik notları", "Comparability notes")}</h3><ul>${data.comparability_notes.map(n => `<li>${h(n)}</li>`).join("")}</ul>` : ""}
    <p class="muted"><small>${h(data.note || "")}</small></p>
    ${(data.errors || []).length ? `<details><summary>${tr("Çıkarım hataları", "Extraction errors")}</summary><ul>${data.errors.map(e => `<li>${h(e)}</li>`).join("")}</ul></details>` : ""}
    <details><summary>${tr("Tabloyu yeniden oluştur", "Rebuild the table")}</summary>${builder}</details>`;
}

document.addEventListener("submit", async event => {
  if (event.target.id === "comparison-filter") {
    event.preventDefault();
    const params = new URLSearchParams();
    for (const [k, v] of new FormData(event.target).entries()) if (String(v).trim()) params.set(k, String(v).trim());
    await loadComparison(event.target.dataset.run, params.toString());
  }
  if (event.target.id === "comparison-build") {
    event.preventDefault();
    const data = new FormData(event.target);
    const button = event.target.querySelector(".primary");
    button.disabled = true;
    button.textContent = tr("Oluşturuluyor…", "Building…");
    const id = state.run.metadata.run_id;
    try {
      await postJson(`/api/runs/${encodeURIComponent(id)}/comparison`, {llm_provider: data.get("llm_provider"), use_llm: data.get("use_llm") === "on"});
      if (event.target.isConnected) await loadComparison(id, "");
    } catch (error) {
      button.disabled = false;
      event.target.insertAdjacentHTML("afterend", `<p class="bad alert">${h(error.message)}</p>`);
    }
  }
});

const CLAIM_STATUS = {
  verified: ["Doğrulandı", "Verified", "good"], partially_supported: ["Kısmen destekleniyor", "Partially supported", "warn"],
  unsupported: ["Desteklenmiyor", "Unsupported", "bad"], conflicting: ["Çelişkili", "Conflicting", "warn"],
};
const claimStatusTag = s => CLAIM_STATUS[s] ? tag(tr(CLAIM_STATUS[s][0], CLAIM_STATUS[s][1]), CLAIM_STATUS[s][2]) : tag(s);

async function renderVerificationTab(bundle, panel) {
  const statuses = bundle.report?.claim_statuses || [];
  let labels = [];
  if (bundle.persisted) { try { labels = (await api(`/api/runs/${encodeURIComponent(bundle.metadata.run_id)}/labels`)).labels; } catch { /* etiketler isteğe bağlı */ } }
  const labelOf = Object.fromEntries(labels.map(l => [l.claim_id, l]));
  const counts = Object.keys(CLAIM_STATUS).map(k => [k, statuses.filter(s => s.status === k).length]);
  panel.innerHTML = card(tr("İddia doğrulama özeti", "Claim verification summary"), statuses.length ? `<div class="grid">${counts.map(([k, n]) =>
      `<div class="stat">${claimStatusTag(k)}<strong>${n}</strong></div>`).join("")}</div>
    <p class="muted"><small>${tr("İddia doğruluğu (alıntı eşleşmesi) ile kaynak güvenilirliği ayrı eksenlerde gösterilir. Desteklenmeyen iddialar raporda sonuç olarak sunulmaz.", "Claim accuracy (quote match) and source credibility are shown on separate axes. Unsupported claims are not presented as conclusions in the report.")}</small></p>`
    : `<p class="muted">${tr("Bu kayıtta iddia durumu analizi yok (eski sürüm kaydı olabilir).", "No claim status analysis in this record (it may predate this version).")}</p>`) +
    (statuses.length ? card(tr("İddialar", "Claims"), `<div class="table-wrap"><table><thead><tr>
      ${[["İddia", "Claim"], ["Durum", "Status"], ["Alıntı eşleşmesi", "Quote match"], ["Kaynak güvenilirliği", "Source credibility"], ["Kaynaklar", "Sources"], ["İnsan etiketi", "Human label"]].map(([t, e]) => `<th scope="col">${tr(t, e)}</th>`).join("")}
      </tr></thead><tbody>${statuses.map(s => {
        const l = labelOf[s.claim_id];
        return `<tr><td><strong>${h(s.claim_id)}</strong> ${h(s.statement)}${s.reasons?.length ? `<details><summary>${tr("Gerekçe", "Reasons")}</summary><ul>${s.reasons.map(r => `<li>${h(r)}</li>`).join("")}</ul></details>` : ""}</td>
        <td>${claimStatusTag(s.status)}</td><td>${meter(s.quote_match, tr("Alıntı eşleşmesi", "Quote match"))}<br><small>${s.quote_found_verbatim ? tr("Birebir alıntı bulundu", "Verbatim quote found") : tr("Birebir alıntı yok", "No verbatim quote")}</small></td>
        <td>${s.source_credibility == null ? "—" : meter(s.source_credibility, tr("Kaynak güvenilirliği", "Source credibility"))}</td>
        <td>${citations(s.source_ids, bundle)}</td>
        <td>${bundle.persisted ? `<form class="label-form" data-claim-label="${h(s.claim_id)}">${select("label", tr("Etiket", "Label"), [["", "—"], ["correct", tr("Doğru", "Correct")], ["incorrect", tr("Yanlış", "Incorrect")], ["unsure", tr("Emin değilim", "Unsure")]], l?.label || "")}
          <input name="note" maxlength="500" placeholder="${tr("Not (isteğe bağlı)", "Note (optional)")}" value="${h(l?.note || "")}"><button>${tr("Kaydet", "Save")}</button></form>` : "—"}</td></tr>`;
      }).join("")}</tbody></table></div>
      <small>${tr("İnsan etiketleri değerlendirme panelinde otomatik metriklerden ayrı olarak, motor (EVREN / Yerel LLM) bazında özetlenir.", "Human labels are summarized per engine (EVREN / Local LLM) on the evaluation dashboard, separately from automatic metrics.")}</small>`) : "");
}

document.addEventListener("submit", async event => {
  const form = event.target.closest("[data-claim-label]");
  if (!form) return;
  event.preventDefault();
  const data = new FormData(form);
  if (!data.get("label")) { announce(tr("Bir etiket seçin.", "Choose a label.")); return; }
  try {
    await postJson(`/api/runs/${encodeURIComponent(state.run.metadata.run_id)}/labels`, {claim_id: form.dataset.claimLabel, label: data.get("label"), note: data.get("note") || ""});
    announce(tr("Etiket kaydedildi.", "Label saved."));
    form.querySelector("button").textContent = tr("Kaydedildi", "Saved");
  } catch (error) { announce(error.message); }
});

function renderGapsTab(bundle, panel) {
  const r = bundle.report || {};
  const basis = {
    unanswered_sub_question: ["Yanıtlanamayan alt soru", "Unanswered subquestion"], insufficient_evidence: ["Yetersiz kanıt", "Insufficient evidence"],
    single_source: ["Tek kaynağa dayanıyor", "Relies on a single source"], conflict_unresolved: ["Çözülmemiş çelişki", "Unresolved conflict"], coverage: ["Kapsam", "Coverage"],
  };
  const groups = (r.support_groups || []).map(g => `<li><strong>${h(g.sq_id)}</strong> · ${h(g.theme)}<br><small>${tr("İddialar", "Claims")}: ${h(g.claim_ids.join(", "))}</small> ${citations(g.source_ids, bundle)}</li>`).join("");
  const conflicts = (r.conflict_analysis || []).map(c => `<article><h3>${h(c.conflict_id)} · ${h(c.summary)}</h3>
    <div class="split"><blockquote>${h(c.side_a_quote || "—")} ${citations(c.side_a_source_ids, bundle)}</blockquote><blockquote>${h(c.side_b_quote || "—")} ${citations(c.side_b_source_ids, bundle)}</blockquote></div>
    ${c.possible_causes?.length ? `<p><strong>${tr("Olası nedenler (kaynak üst verisine dayalı)", "Possible causes (based on source metadata)")}</strong></p><ul>${c.possible_causes.map(x => `<li>${h(x)}</li>`).join("")}</ul>` : ""}
    ${c.cause_basis ? `<p class="muted"><small>${h(c.cause_basis)}</small></p>` : ""}</article>`).join("");
  const gaps = (r.research_gaps || []).map(g => `<li>${tag(basis[g.basis] ? tr(...basis[g.basis]) : g.basis)} ${tag(g.evidence_strength === "moderate" ? tr("Orta düzey kanıt", "Moderate evidence") : tr("Zayıf kanıt", "Weak evidence"), "warn")}
    ${h(g.description)} ${citations(g.related_source_ids, bundle)}${g.suggested_question ? `<br>${followButton(g.suggested_question, tr("Bu boşluğu araştır", "Research this gap") + ": " + g.suggested_question)}` : ""}</li>`).join("");
  const future = (r.future_questions || []).map(q => `<li>${followButton(q, q)}</li>`).join("");
  panel.innerHTML = card(tr("Destekleyen çalışma grupları", "Supporting study groups"), groups ? `<ul>${groups}</ul>` : empty("Destek grubu yok.", "No support groups.")) +
    card(tr("Çelişen kanıtlar", "Conflicting evidence"), conflicts || empty("Kaynaklarda çelişki tespit edilmedi.", "No conflicts detected in the sources.")) +
    card(tr("Araştırma boşlukları", "Research gaps"), `${r.gap_evidence_note ? `<p class="warn alert">${h(r.gap_evidence_note)}</p>` : ""}${gaps ? `<ul class="suggestions">${gaps}</ul>` : empty("Bu kaynak kümesinde boşluk sinyali bulunmadı.", "No gap signal in this source set.")}`) +
    card(tr("Gelecek araştırma soruları", "Future research questions"), future ? `<ul class="suggestions">${future}</ul>` : empty("Öneri yok.", "No suggestions."));
}

async function renderChatTab(bundle, panel) {
  const id = bundle.metadata.run_id;
  if (!bundle.persisted) { panel.innerHTML = card(tr("Takip sohbeti", "Follow-up chat"), empty("Sohbet için rapor kaydedilmiş olmalı.", "The report must be saved to chat.")); return; }
  let messages = [];
  try { messages = (await api(`/api/runs/${encodeURIComponent(id)}/chat`)).messages; } catch (error) { panel.innerHTML = `<p class="bad alert">${h(error.message)}</p>`; return; }
  const demo = bundle.metadata.mode === "demo";
  panel.innerHTML = `<section class="card"><h2>${tr("Takip sohbeti", "Follow-up chat")}</h2>
    <p class="muted"><small>${demo ? tr("Demo kaydında dil modeli çağrılmaz; yalnızca ilgili pasajlar gösterilir.", "No language model is called for demo records; only relevant passages are shown.")
      : tr("Yanıtlar yalnızca rapor kaynaklarından, karşılaştırma tablosundan ve gerekirse yeni aramadan alınan doğrulanmış alıntılara dayanır.", "Answers rely only on verified quotes from the report sources, the comparison table and, if needed, a new search.")}</small></p>
    <ol class="chat" id="chat-log">${messages.map(m => chatMessage(m, bundle)).join("") || `<li class="muted">${tr("Henüz mesaj yok.", "No messages yet.")}</li>`}</ol>
    <form id="chat-form"><label>${tr("Mesaj", "Message")}<textarea name="message" rows="2" minlength="2" maxlength="1500" required placeholder="${tr("Örn. İki makalenin yöntemlerini karşılaştır.", "E.g. Compare the methods of the two papers.")}"></textarea></label>
      <div class="row">${select("llm_provider", tr("Model sağlayıcısı", "LLM provider"), providerOptions(), bundle.metadata.llm_provider || state.draft.llm_provider || "evren")}
      <label class="check"><input type="checkbox" name="allow_research" checked ${demo ? "disabled" : ""}>${tr("Gerekirse yeni kaynak ara", "Search new sources if needed")}</label>
      <button class="primary">${tr("Gönder", "Send")}</button><button type="button" data-chat-clear>${tr("Sohbeti temizle", "Clear chat")}</button></div></form></section>`;
}

function chatMessage(m, bundle) {
  if (m.role === "user") return `<li class="chat-user"><strong>${tr("Sen", "You")}</strong><p>${h(m.content)}</p></li>`;
  const meta = m.meta || {};
  const search = meta.search ? `<p class="muted"><small>${tr("Yeni arama", "New search")}: ${h(meta.search.provider)} · “${h(meta.search.query)}” · ${meta.search.error ? h(meta.search.error) : (meta.search.result_count ?? 0) + " " + tr("sonuç", "results")}</small></p>` : "";
  const expand = meta.expand_suggestion ? followButton(meta.expand_suggestion, tr("Yeni alt konu olarak araştır", "Research as a new subtopic") + ": " + meta.expand_suggestion) : "";
  return `<li class="chat-assistant"><strong>${tr("Asistan", "Assistant")}</strong>${answerHtml({...meta, answer: m.content, citations: m.citations}, bundle)}${search}${expand}</li>`;
}

document.addEventListener("submit", async event => {
  if (event.target.id !== "chat-form") return;
  event.preventDefault();
  const form = event.target;
  const bundle = state.run;
  const panel = form.closest("#report-panel");
  const data = new FormData(form);
  const message = String(data.get("message")).trim();
  if (message.length < 2) return;
  const button = form.querySelector(".primary");
  button.disabled = true;
  const log = panel.querySelector("#chat-log");
  log.querySelector(":scope > li.muted")?.remove();
  log.insertAdjacentHTML("beforeend", chatMessage({role: "user", content: message}, bundle) + `<li class="muted" id="chat-wait">${tr("Yanıt hazırlanıyor…", "Preparing answer…")}</li>`);
  try {
    await postJson(`/api/runs/${encodeURIComponent(bundle.metadata.run_id)}/chat`, {message, llm_provider: data.get("llm_provider"), allow_research: data.get("allow_research") === "on"});
    if (!form.isConnected) return;
    await renderChatTab(bundle, panel);
    if (panel.isConnected) panel.querySelector("#chat-form textarea")?.focus();
  } catch (error) {
    log.querySelector("#chat-wait")?.remove();
    log.insertAdjacentHTML("beforeend", `<li class="bad alert">${h(error.message)}</li>`);
    button.disabled = false;
  }
});

document.addEventListener("click", async event => {
  const clear = event.target.closest("[data-chat-clear]");
  if (!clear) return;
  const bundle = state.run;
  const panel = clear.closest("#report-panel");
  const ok = await confirmAction(tr("Sohbet geçmişi silinsin mi?", "Clear chat history?"), tr("Bu araştırmanın sohbet mesajları silinir; rapor etkilenmez.", "This research's chat messages are deleted; the report is not affected."));
  if (!ok || !clear.isConnected) return;
  try {
    await api(`/api/runs/${encodeURIComponent(bundle.metadata.run_id)}/chat`, {method: "DELETE"});
    if (clear.isConnected) await renderChatTab(bundle, panel);
  } catch (error) {
    if (clear.isConnected) announce(error.message);
  }
});

// Kaynak hariç tutarak yeniden çalıştırma (HITL kaynak seçimi)
document.addEventListener("click", event => {
  const button = event.target.closest("[data-exclude-rerun]");
  if (!button) return;
  const urls = [...document.querySelectorAll("[data-exclude-url]:checked")].map(x => x.value);
  if (!urls.length) { announce(tr("Hariç tutulacak kaynak seçin.", "Select sources to exclude.")); return; }
  launchChild(state.run.metadata.question, false, true, {excluded_urls: urls.slice(0, 100)});
});
