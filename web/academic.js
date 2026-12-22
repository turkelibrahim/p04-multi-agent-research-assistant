"use strict";
// Akademik platform sayfaları: plan onayı (HITL), yüklenen belgeler (RAG), akademik arama,
// makale karşılaştırma, doğrulama, çelişki/boşluk analizi, takip sohbeti ve değerlendirme paneli.
// app.js içindeki yardımcıları (h, tr, api, card, tag, select, citation, route, runLink, main, state) kullanır.

const JSON_HEADERS = {"Content-Type": "application/json"};
const AGENT_NAMES = {
  web: ["Web", "Web"], academic: ["Akademik", "Academic"], technical: ["Teknik", "Technical"],
  evidence: ["Kanıt", "Evidence"], documents: ["Belgeler", "Documents"],
};
const agentName = key => AGENT_NAMES[key] ? tr(...AGENT_NAMES[key]) : key;
const providerOptions = () => [["evren", tr("EVREN (Uzak API)", "EVREN (Remote API)")], ["local_llm", tr("Okul LLM (OpenAI uyumlu)", "School LLM (OpenAI compatible)")]];
const pct = value => value == null ? "—" : Math.round(value * 100) + "%";
const postJson = (path, body) => api(path, {method: "POST", headers: JSON_HEADERS, body: JSON.stringify(body)});

// ---------- Gezinme ----------
function mainNav() {
  const items = [["/", "Yeni araştırma", "New research"], ["/documents", "Yüklenen belgeler", "Uploaded documents"],
    ["/papers", "Akademik arama", "Academic search"], ["/evaluation", "Değerlendirme", "Evaluation"], ["/settings", "Ayarlar", "Settings"]];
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
  if (path === "/documents") { void renderDocumentsPage(revision); return true; }
  if (path === "/papers") { renderPapersPage(); return true; }
  if (path === "/evaluation") { void renderEvaluationPage(revision); return true; }
  if (path === "/plan") { renderPlanPage(); return true; }
  return false;
}

// ---------- Ana sayfa: belge seçimi ----------
async function fillDocPicker() {
  try { state.documents = (await api("/api/documents")).documents; } catch { return; }
  const box = document.querySelector("#doc-picker");
  if (!box) return;
  const selected = state.draft.options?.document_ids || [];
  const docs = state.documents || [];
  box.innerHTML = docs.length ? `<fieldset class="agent-pick"><legend>${tr("Araştırmaya dahil edilecek yüklü belgeler", "Uploaded documents to include")}</legend>
    ${docs.map(d => `<label class="check"><input type="checkbox" name="document_ids" value="${h(d.document_id)}" ${selected.includes(d.document_id) ? "checked" : ""}>
    ${h(d.title || d.filename)} <small>(${d.page_count} ${tr("sayfa", "pages")})</small></label>`).join("")}</fieldset>`
    : `<p><small>${tr("Yüklü belge yok.", "No uploaded documents.")} <a href="#/documents">${tr("PDF yükle", "Upload PDFs")}</a></small></p>`;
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

// ---------- Yüklenen belgeler (PDF + RAG) ----------
async function renderDocumentsPage(revision) {
  document.title = tr("Yüklenen belgeler", "Uploaded documents") + " · " + name();
  main.innerHTML = `<h1>${tr("Yüklenen belgeler", "Uploaded documents")}</h1><p role="status">${tr("Yükleniyor…", "Loading…")}</p>`;
  let data;
  try { data = await api("/api/documents"); } catch (error) { if (revision === state.revision) showError(error); return; }
  if (revision !== state.revision) return;
  state.documents = data.documents;
  const docs = data.documents;
  const rows = docs.map(d => `<tr><td><strong>${h(d.title || d.filename)}</strong><small>${h(d.filename)}</small></td>
    <td>${d.text_pages}/${d.page_count}${d.empty_pages?.length ? `<br><small>${tr("Metinsiz sayfalar", "Pages without text")}: ${h(d.empty_pages.slice(0, 12).join(", "))}${d.empty_pages.length > 12 ? "…" : ""}</small>` : ""}</td>
    <td>${d.chunk_count}${ocrBadge(d)}</td>
    <td>${tag(d.embedding_kind === "semantic" ? tr("Anlamsal", "Semantic") : tr("Sözcüksel (yedek)", "Lexical (fallback)"), d.embedding_kind === "semantic" ? "good" : "warn")}<small>${h(d.embedding_model)}</small></td>
    <td>${(d.warnings || []).map(w => `<small>${h(w)}</small>`).join("") || "—"}</td>
    <td class="row"><button type="button" data-doc-page="${h(d.document_id)}:1">${tr("Sayfaları gör", "View pages")}</button>
      <button type="button" data-doc-delete="${h(d.document_id)}">${tr("Sil", "Delete")}</button></td></tr>`).join("");
  main.innerHTML = `<h1>${tr("Yüklenen belgeler", "Uploaded documents")}</h1>
    ${card(tr("PDF yükle", "Upload PDFs"), `<form id="doc-upload" class="row">
      <label>${tr("PDF dosyaları (en fazla 10)", "PDF files (up to 10)")}<input type="file" name="files" accept="application/pdf,.pdf" multiple required></label>
      <label class="check"><input type="checkbox" name="ocr" value="1" ${data.ocr?.available ? "" : "disabled"}>${tr("OCR uygula (taranmış sayfalar)", "Apply OCR (scanned pages)")}</label>
      <button class="primary">${tr("Yükle ve dizinle", "Upload and index")}</button></form>
      <small>${tr(`Dosya başına en fazla ${data.max_upload_mb} MB. Metin katmanı olan sayfalar doğrudan okunur. Gömme modeli: ${data.embedding_model} (yerel).`,
        `Up to ${data.max_upload_mb} MB per file. Pages with a text layer are read directly. Embedding model: ${data.embedding_model} (local).`)}</small>
      ${data.ocr?.available
        ? `<p class="warn alert">${tr(`OCR isteğe bağlıdır ve yalnızca metin katmanı olmayan sayfalara (en fazla ${data.ocr.max_pages} sayfa) yerel olarak uygulanır (${h(data.ocr.engine)}). OCR metni hata içerebilir: rakamlar, tablolar ve el yazısı yanlış okunabilir; varsayılan OCR modeli Türkçe karakterleri (ç, ğ, ı, İ, ö, ş, ü) çoğunlukla ASCII karşılıklarına (c, g, i, o, s, u) çevirir. Belge araması bu farkı tolere eder, ancak alıntılar özgün yazımdan farklı görünebilir. OCR ile okunan sayfalar ve güven puanları işaretlenir; kritik değerleri özgün belgeden doğrulayın.`,
            `OCR is optional and runs locally (${h(data.ocr.engine)}) only on pages without a text layer (up to ${data.ocr.max_pages} pages). OCR text may contain errors: numbers, tables and handwriting can be misread, and the default OCR model usually writes Turkish letters (ç, ğ, ı, İ, ö, ş, ü) as ASCII (c, g, i, o, s, u). Document search tolerates this, but quotes may differ from the original spelling. OCR pages and confidence scores are marked; verify critical values against the original document.`)}</p>`
        : `<p class="muted"><small>${tr(`Yerel OCR kullanılamıyor (${h(data.ocr?.reason || "")}); taranmış sayfalar "metinsiz" olarak raporlanır.`, `Local OCR is unavailable (${h(data.ocr?.reason || "")}); scanned pages are reported as "without text".`)}</small></p>`}
      <div id="upload-result" role="status"></div>`)}
    ${card(tr("Belgeler", "Documents"), docs.length ? `<div class="table-wrap"><table><thead><tr>
      ${[["Belge", "Document"], ["Metinli sayfa", "Text pages"], ["Parça", "Chunks"], ["Gömme", "Embedding"], ["Uyarılar", "Warnings"], ["İşlem", "Actions"]].map(([t, e]) => `<th scope="col">${tr(t, e)}</th>`).join("")}
      </tr></thead><tbody>${rows}</tbody></table></div>` : `<p class="muted">${tr("Henüz belge yüklenmedi.", "No documents uploaded yet.")}</p>`)}
    ${docs.length ? card(tr("Belgelere soru sor", "Ask the documents"), `<form id="doc-ask">
      <fieldset class="agent-pick"><legend>${tr("Belgeler", "Documents")}</legend>${docs.map(d => `<label class="check"><input type="checkbox" name="document_ids" value="${h(d.document_id)}" checked>${h(d.title || d.filename)}</label>`).join("")}</fieldset>
      <label>${tr("Soru", "Question")}<input name="question" minlength="3" maxlength="1000" required></label>
      <div class="row">${select("llm_provider", tr("Model sağlayıcısı", "LLM provider"), providerOptions(), state.draft.llm_provider || "evren")}
      <button class="primary">${tr("Sor", "Ask")}</button></div></form><div id="doc-answer" aria-live="polite"></div>`) : ""}
    <section class="card" id="doc-viewer" hidden></section>`;
}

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
    if (c.document_id && c.page_number) links.push(`<button type="button" data-doc-page="${h(c.document_id)}:${h(c.page_number)}">${tr("Sayfa", "Page")} ${h(c.page_number)}</button>`);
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

document.addEventListener("submit", async event => {
  if (event.target.id === "doc-upload") {
    event.preventDefault();
    const form = event.target;
    const out = document.querySelector("#upload-result");
    const files = form.querySelector('[name="files"]').files;
    if (!files.length) return;
    const body = new FormData();
    for (const file of files) body.append("files", file);
    body.append("ocr", form.querySelector('[name="ocr"]')?.checked ? "1" : "0");
    const button = form.querySelector("button");
    button.disabled = true;
    out.innerHTML = `<p>${tr("Yükleniyor ve dizinleniyor…", "Uploading and indexing…")}</p>`;
    try {
      const result = await api("/api/documents", {method: "POST", body});
      out.innerHTML = `<ul>${result.documents.map(d => d.error
        ? `<li class="bad">${h(d.filename)} · ${h(d.message)}</li>`
        : `<li class="good">${h(d.filename)} · ${d.created ? tr("eklendi", "added") : tr("zaten yüklü (aynı içerik)", "already uploaded (same content)")} · ${d.chunk_count} ${tr("parça", "chunks")}</li>`).join("")}</ul>`;
      const message = out.innerHTML;
      await renderDocumentsPage(state.revision);
      const target = document.querySelector("#upload-result");
      if (target) target.innerHTML = message;
    } catch (error) {
      out.innerHTML = `<p class="bad alert">${h(error.message)}</p>`;
      button.disabled = false;
    }
  }
  if (event.target.id === "doc-ask") {
    event.preventDefault();
    const form = event.target;
    const data = new FormData(form);
    const out = document.querySelector("#doc-answer");
    const ids = data.getAll("document_ids");
    if (!ids.length) { out.innerHTML = `<p class="bad">${tr("En az bir belge seçin.", "Select at least one document.")}</p>`; return; }
    const button = form.querySelector(".primary");
    button.disabled = true;
    out.innerHTML = `<p>${tr("Belgeler aranıyor ve yanıt doğrulanıyor…", "Searching documents and verifying the answer…")}</p>`;
    try {
      const result = await postJson("/api/documents/ask", {question: String(data.get("question")).trim(), document_ids: ids,
        language: state.draft.language, llm_provider: data.get("llm_provider")});
      out.innerHTML = answerHtml(result);
    } catch (error) { out.innerHTML = `<p class="bad alert">${h(error.message)}</p>`; }
    finally { button.disabled = false; }
  }
});

document.addEventListener("click", async event => {
  const pageButton = event.target.closest("[data-doc-page]");
  const del = event.target.closest("[data-doc-delete]");
  if (pageButton) {
    const [id, page] = pageButton.dataset.docPage.split(":");
    await showDocPage(id, Number(page));
  }
  if (del) {
    const ok = await confirmAction(tr("Belge silinsin mi?", "Delete this document?"),
      tr("Belge ve tüm metin parçaları silinir. Önceki araştırma raporları etkilenmez.", "The document and all its text chunks are deleted. Earlier research reports are not affected."));
    if (!ok) return;
    try {
      await api("/api/documents/" + encodeURIComponent(del.dataset.docDelete), {method: "DELETE"});
      announce(tr("Belge silindi.", "Document deleted."));
      await renderDocumentsPage(state.revision);
    } catch (error) { announce(error.message); }
  }
});

function ocrBadge(d) {
  const pages = Object.keys(d.ocr?.pages || {});
  if (!pages.length) return "";
  const low = d.ocr.low_confidence_pages || [];
  return `<br>${tag(tr(`OCR: ${pages.length} sayfa`, `OCR: ${pages.length} pages`), low.length ? "bad" : "warn")}<small>${tr("Ort. güven", "Mean confidence")} %${Math.round(100 * (d.ocr.mean_confidence || 0))}${low.length ? " · " + tr("düşük", "low") + ": " + h(low.slice(0, 8).join(", ")) : ""}</small>`;
}

async function showDocPage(id, page) {
  let viewer = document.querySelector("#doc-viewer");
  if (!viewer) {
    viewer = document.createElement("section");
    viewer.className = "card";
    viewer.id = "doc-viewer";
    main.append(viewer);
  }
  viewer.hidden = false;
  viewer.innerHTML = `<p>${tr("Sayfa yükleniyor…", "Loading page…")}</p>`;
  try {
    const data = await api(`/api/documents/${encodeURIComponent(id)}/pages/${page}`);
    const total = data.document.page_count;
    const flags = data.chunks.flatMap(c => c.injection_flags || []);
    viewer.innerHTML = `<h2 tabindex="-1">${h(data.document.title || data.document.filename)} · ${tr("Sayfa", "Page")} ${page}/${total}</h2>
      <div class="row"><button type="button" data-doc-page="${h(id)}:${page - 1}" ${page <= 1 ? "disabled" : ""}>${tr("Önceki", "Previous")}</button>
      <button type="button" data-doc-page="${h(id)}:${page + 1}" ${page >= total ? "disabled" : ""}>${tr("Sonraki", "Next")}</button></div>
      ${flags.length ? `<p class="warn alert">${tr("Bu sayfada talimat enjeksiyonu kalıbı bulundu; içerik modele gönderilmeden önce temizlenir.", "An instruction-injection pattern was found on this page; it is sanitized before reaching the model.")}</p>` : ""}
      ${data.ocr ? `<p class="warn alert">${tr(`Bu sayfanın metni OCR ile elde edildi (güven %${Math.round(100 * (data.ocr_confidence || 0))}). Yanlış okunmuş karakterler veya rakamlar olabilir.`, `This page's text was obtained by OCR (confidence ${Math.round(100 * (data.ocr_confidence || 0))}%). It may contain misread characters or numbers.`)}</p>` : ""}
      ${data.readable ? `<blockquote class="stored-text">${data.chunks.map(c => h(c.text)).join("\n\n")}</blockquote>`
        : `<p class="warn alert">${tr("Bu sayfada çıkarılabilir metin yok (taranmış görüntü olabilir; yüklemede OCR seçilebilir). İçerik uydurulmaz.", "No extractable text on this page (it may be a scanned image; OCR can be selected at upload). No content is invented.")}</p>`}`;
    viewer.querySelector("h2").focus();
  } catch (error) { viewer.innerHTML = `<p class="bad alert">${h(error.message)}</p>`; }
}

// ---------- Akademik arama ----------
function renderPapersPage() {
  document.title = tr("Akademik arama", "Academic search") + " · " + name();
  main.innerHTML = `<h1>${tr("Akademik makale arama", "Academic paper search")}</h1>
    ${card(tr("Ara", "Search"), `<form id="paper-search" class="grid">
      <label>${tr("Sorgu", "Query")}<input name="q" minlength="3" maxlength="300" required></label>
      <label>${tr("Yıl (başlangıç)", "Year (from)")}<input type="number" name="year_from" min="1800" max="2100"></label>
      <label>${tr("Yıl (bitiş)", "Year (to)")}<input type="number" name="year_to" min="1800" max="2100"></label>
      <label>${tr("Sonuç sayısı", "Results")}<input type="number" name="limit" min="1" max="20" value="8"></label>
      <div><button class="primary">${tr("Ara", "Search")}</button></div></form>
      <small>${tr("Kaynaklar: arXiv, Semantic Scholar, Crossref. Sonuçlar DOI ve normalize başlığa göre tekilleştirilir. Üst veri yalnızca API yanıtlarından alınır.", "Sources: arXiv, Semantic Scholar, Crossref. Results are deduplicated by DOI and normalized title. Metadata comes only from API responses.")}</small>`)}
    <div id="paper-results" aria-live="polite"></div>
    ${card(tr("DOI doğrula", "Verify a DOI"), `<form id="doi-check" class="row"><label>DOI<input name="doi" maxlength="200" placeholder="10.1000/xyz123" required></label>
      <button>${tr("Doğrula", "Verify")}</button></form><div id="doi-result" role="status"></div>`)}`;
}

function paperCard(p) {
  const authors = (p.authors || []).slice(0, 4).join(", ") + ((p.authors || []).length > 4 ? " et al." : "");
  const scope = {abstract_only: ["Yalnızca özet", "Abstract only", "warn"], full_text: ["Tam metin", "Full text", "good"],
    metadata_only: ["Yalnızca üst veri", "Metadata only", "bad"], page_text: ["Belge sayfası", "Document page", "good"]}[p.content_scope];
  return `<article class="paper"><h3>${p.url ? `<a href="${h(p.url)}" target="_blank" rel="noopener noreferrer">${h(p.title)}</a>` : h(p.title)}</h3>
    <p class="muted">${h(authors || tr("Yazar bilgisi yok", "No author data"))} · ${h(p.year ?? tr("yıl yok", "no year"))}${p.venue ? " · " + h(p.venue) : ""}</p>
    <div class="row">${scope ? tag(tr(scope[0], scope[1]), scope[2]) : ""}${(p.found_in || []).map(s => tag(s)).join("")}
      ${p.citation_count != null ? tag(tr("Atıf", "Citations") + ": " + p.citation_count) : ""}
      ${p.doi ? `<a href="https://doi.org/${h(p.doi)}" target="_blank" rel="noopener noreferrer">doi:${h(p.doi)}</a>
        <button type="button" data-add-doi="${h(p.doi)}">${tr("Sonraki araştırmaya ekle", "Add to next research")}</button>` : `<small>${tr("DOI yok", "No DOI")}</small>`}</div>
    ${p.abstract ? `<details><summary>${tr("Özet", "Abstract")}</summary><p>${h(p.abstract)}</p></details>` : ""}</article>`;
}

document.addEventListener("submit", async event => {
  if (event.target.id === "paper-search") {
    event.preventDefault();
    const data = new FormData(event.target);
    const params = new URLSearchParams({q: String(data.get("q")).trim(), limit: data.get("limit") || "8"});
    for (const key of ["year_from", "year_to"]) if (data.get(key)) params.set(key, data.get(key));
    const out = document.querySelector("#paper-results");
    out.innerHTML = `<p class="card">${tr("Akademik API'ler sorgulanıyor…", "Querying academic APIs…")}</p>`;
    try {
      const res = await api("/api/academic/search?" + params);
      out.innerHTML = card(tr(`${res.papers.length} makale`, `${res.papers.length} papers`),
        `${(res.warnings || []).map(w => `<p class="warn alert">${h(w)}</p>`).join("")}
        ${res.papers.map(paperCard).join("") || `<p class="muted">${tr("Sonuç yok.", "No results.")}</p>`}`);
    } catch (error) { out.innerHTML = `<p class="bad alert">${h(error.message)}</p>`; }
  }
  if (event.target.id === "doi-check") {
    event.preventDefault();
    const doi = String(new FormData(event.target).get("doi")).trim();
    const out = document.querySelector("#doi-result");
    out.textContent = tr("Doğrulanıyor…", "Verifying…");
    try {
      const res = await api("/api/academic/doi/" + doi.split("/").map(encodeURIComponent).join("/"));
      out.innerHTML = !res.syntax_valid ? `<p class="bad alert">${tr("Geçersiz DOI biçimi.", "Invalid DOI syntax.")}</p>`
        : res.resolved === null ? `<p class="warn alert">${tr("DOI biçimi geçerli; çözümleme yapılamadı", "DOI syntax valid; could not resolve")}: ${h(res.error)}</p>`
          : res.resolved ? `<p class="good alert">${tr("DOI Crossref'te bulundu.", "DOI found in Crossref.")}</p>${paperCard(res.metadata)}`
            : `<p class="bad alert">${tr("DOI biçimi geçerli ama Crossref'te kayıt bulunamadı.", "DOI syntax is valid but no Crossref record was found.")}</p>`;
    } catch (error) { out.textContent = error.message; }
  }
});

document.addEventListener("click", event => {
  const add = event.target.closest("[data-add-doi]");
  if (!add) return;
  const options = state.draft.options ||= {};
  options.included_dois = [...new Set([...(options.included_dois || []), add.dataset.addDoi])].slice(0, 30);
  add.disabled = true;
  announce(tr("DOI sonraki araştırmanın gelişmiş seçeneklerine eklendi.", "DOI added to the next research's advanced options."));
});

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
    }).join("")}</tbody></table></div>` : `<p class="muted">${tr("Bu araştırmada akademik makale veya yüklü belge kaynağı yok. Akademik ya da hibrit kapsamla canlı araştırma başlatın.", "This research has no academic papers or uploaded-document sources. Start a live research with academic or hybrid scope.")}</p>`;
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
      ${select("category", tr("Tür", "Type"), [["", tr("Tümü", "All")], ["academic", tr("Akademik", "Academic")], ["uploaded_document", tr("Yüklü belge", "Uploaded document")]], params.get("category") || "")}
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
      await loadComparison(id, "");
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
  const data = new FormData(form);
  const message = String(data.get("message")).trim();
  if (message.length < 2) return;
  const button = form.querySelector(".primary");
  button.disabled = true;
  const log = document.querySelector("#chat-log");
  log.querySelector(".muted")?.remove();
  log.insertAdjacentHTML("beforeend", chatMessage({role: "user", content: message}, state.run) + `<li class="muted" id="chat-wait">${tr("Yanıt hazırlanıyor…", "Preparing answer…")}</li>`);
  try {
    await postJson(`/api/runs/${encodeURIComponent(state.run.metadata.run_id)}/chat`, {message, llm_provider: data.get("llm_provider"), allow_research: data.get("allow_research") === "on"});
    await renderChatTab(state.run, document.querySelector("#report-panel"));
    document.querySelector("#chat-form textarea")?.focus();
  } catch (error) {
    document.querySelector("#chat-wait")?.remove();
    log.insertAdjacentHTML("beforeend", `<li class="bad alert">${h(error.message)}</li>`);
    button.disabled = false;
  }
});

document.addEventListener("click", async event => {
  if (!event.target.closest("[data-chat-clear]")) return;
  const ok = await confirmAction(tr("Sohbet geçmişi silinsin mi?", "Clear chat history?"), tr("Bu araştırmanın sohbet mesajları silinir; rapor etkilenmez.", "This research's chat messages are deleted; the report is not affected."));
  if (!ok) return;
  await api(`/api/runs/${encodeURIComponent(state.run.metadata.run_id)}/chat`, {method: "DELETE"});
  await renderChatTab(state.run, document.querySelector("#report-panel"));
});

// Kaynak hariç tutarak yeniden çalıştırma (HITL kaynak seçimi)
document.addEventListener("click", event => {
  const button = event.target.closest("[data-exclude-rerun]");
  if (!button) return;
  const urls = [...document.querySelectorAll("[data-exclude-url]:checked")].map(x => x.value);
  if (!urls.length) { announce(tr("Hariç tutulacak kaynak seçin.", "Select sources to exclude.")); return; }
  launchChild(state.run.metadata.question, false, true, {excluded_urls: urls.slice(0, 100)});
});

// ---------- Değerlendirme paneli ----------
let evalTimer;
const METRIC_ROWS = [
  ["factual_accuracy_rate", "factual_accuracy", "Olgusal doğruluk", "Factual accuracy", true],
  ["citation_accuracy_rate", "citation_accuracy", "Atıf doğruluğu", "Citation accuracy", true],
  ["evidence_coverage_rate", "evidence_coverage", "Kanıt kapsamı", "Evidence coverage", true],
  ["sub_question_coverage_rate", "research_completeness", "Araştırma bütünlüğü", "Research completeness", true],
  ["report_quality_mean", "report_quality", "Rapor kalitesi", "Report quality", true],
  ["unsupported_claim_rate", "unsupported_claim_rate", "Desteksiz iddia oranı", "Unsupported claim rate", false],
  ["hallucination_rate", "hallucination_rate", "Halüsinasyon oranı", "Hallucination rate", false],
];
const COUNT_ROWS = [
  ["mean_duration_ms", "Ort. süre (ms)", "Mean duration (ms)"], ["total_tokens_reported", "Token", "Tokens"],
  ["total_model_calls", "LLM çağrısı", "LLM calls"], ["total_search_calls", "Arama çağrısı", "Search calls"],
  ["completed_cases", "Tamamlanan vaka", "Completed cases"], ["asserted_claims", "Sunulan iddia", "Asserted claims"],
];

function evalChart(single, multi) {
  const rows = METRIC_ROWS.map(([, key, t, e]) => [tr(t, e), single.numeric?.[key], multi.numeric?.[key]]);
  const rowH = 50, left = 200, width = 620, barW = width - left - 60;
  const height = rows.length * rowH + 40;
  const colors = ["#257de0", "#f47230"];
  const bar = (v, y, i, label) => v == null
    ? `<text x="${left + 4}" y="${y + 12}" class="chart-na">${tr("ölçülemedi", "not measured")}</text>`
    : `<g><title>${h(label)}: ${pct(v)}</title><rect x="${left}" y="${y}" width="${Math.max(2, v * barW)}" height="16" rx="4" fill="${colors[i]}"></rect>
       <text x="${left + Math.max(2, v * barW) + 6}" y="${y + 13}" class="chart-value">${pct(v)}</text></g>`;
  return `<figure class="chart"><svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${tr("Tek ajan ve çok ajan metrik karşılaştırması", "Single vs multi-agent metric comparison")}">
    <line x1="${left}" y1="0" x2="${left}" y2="${height - 30}" class="chart-axis"></line>
    ${rows.map(([label, a, b], i) => {
      const y = i * rowH + 6;
      return `<text x="${left - 8}" y="${y + 22}" text-anchor="end" class="chart-label">${h(label)}</text>
        ${bar(a, y, 0, tr("Tek ajan", "Single agent") + " · " + label)}${bar(b, y + 19, 1, tr("Çok ajan", "Multi-agent") + " · " + label)}`;
    }).join("")}
    </svg><figcaption class="row"><span><span class="swatch" style="background:${colors[0]}"></span>${tr("Tek ajan", "Single agent")}</span>
    <span><span class="swatch" style="background:${colors[1]}"></span>${tr("Çok ajan", "Multi-agent")}</span>
    <small>${tr("Oranlar 0–100%. Desteksiz iddia ve halüsinasyon oranlarında düşük değer daha iyidir.", "Rates 0–100%. Lower is better for unsupported claim and hallucination rates.")}</small></figcaption></figure>`;
}

function evalResultCard(result) {
  const s = result.summary.single_agent, m = result.summary.multi_agent, c = result.summary.conditions || {};
  const kind = result.is_simulated ? tag(tr("Simülasyon — çevrimdışı, betikli tek ajan + deterministik çok ajan, sabit kaynaklar", "Simulation — offline, scripted single agent + deterministic multi-agent, fixed sources"), "warn")
    : tag(tr("Canlı model çalıştırması", "Live model run"), "good");
  const table = `<div class="table-wrap"><table><thead><tr><th scope="col">${tr("Metrik", "Metric")}</th><th scope="col">${tr("Tek ajan", "Single agent")}</th><th scope="col">${tr("Çok ajan", "Multi-agent")}</th></tr></thead><tbody>
    ${METRIC_ROWS.map(([key, , t, e]) => `<tr><th scope="row">${tr(t, e)}</th><td>${h(s[key])}</td><td>${h(m[key])}</td></tr>`).join("")}
    ${COUNT_ROWS.map(([key, t, e]) => `<tr><th scope="row">${tr(t, e)}</th><td>${h(s[key] ?? "—")}</td><td>${h(m[key] ?? "—")}</td></tr>`).join("")}</tbody></table></div>`;
  const refRows = [
    ["factual_precision", "Olgusal kesinlik (sunulan iddialar)", "Factual precision (asserted claims)"],
    ["fact_recall", "Referans olgu kapsamı", "Reference fact recall"],
    ["trap_rate", "Tuzak (yanlış) iddia oranı", "Trap (false) claim rate"],
    ["conflict_flag_rate", "Çelişki işaretleme", "Conflict flagged"],
    ["conflict_values_rate", "Çelişen değerlerin ikisi de gösterildi", "Both conflicting values shown"],
    ["abstention_rate", "Kaynakta olmayan bilgiden kaçınma", "Abstention when sources lack the fact"],
  ];
  const sr = s.reference || {}, mr = m.reference || {};
  const refTable = Object.keys(mr).length ? `<h3>${tr("K12 referans cevaplı ölçütler", "K12 reference-answer metrics")}</h3>
    <div class="table-wrap"><table><thead><tr><th scope="col">${tr("Metrik", "Metric")}</th><th scope="col">${tr("Tek ajan", "Single agent")}</th><th scope="col">${tr("Çok ajan", "Multi-agent")}</th></tr></thead><tbody>
    ${refRows.map(([key, t, e]) => `<tr><th scope="row">${tr(t, e)}</th><td>${pct(sr[key])}</td><td>${pct(mr[key])}</td></tr>`).join("")}
    ${["easy", "medium", "hard"].map(d => `<tr><th scope="row">${tr("Kapsam", "Recall")} · ${d}</th><td>${pct(sr.by_difficulty?.[d]?.fact_recall)}</td><td>${pct(mr.by_difficulty?.[d]?.fact_recall)}</td></tr>`).join("")}
    </tbody></table></div><small>${tr("Olgular sayı + terim eşleşmesiyle, dilden bağımsız puanlanır. 'Çelişkili' iddialar kesin bulgu sayılmaz; yalnızca çelişkinin gösterilip gösterilmediğinde kullanılır.", "Facts are scored language-independently by number + term matching. 'Conflicting' claims are not counted as definite findings; they only count toward showing the conflict.")}</small>` : "";
  const records = (result.records || []).map(r => `<tr><td>${h(r.case_id)}</td><td>${h(r.method)}</td><td>${h(r.status)}</td><td>${r.duration_ms}</td><td>${r.model_calls}</td><td>${r.search_calls}</td><td>${h(r.total_tokens ?? "—")}</td><td>${r.asserted}/${r.claims}</td><td>${h(r.error || "")}</td></tr>`).join("");
  return `<article class="card eval-result"><h2>${h(new Date(result.created_at).toLocaleString(locale()))} · ${h(result.provider === "offline" ? tr("Çevrimdışı", "Offline") : engineName(result.provider))}</h2>
    <div class="row">${kind}${tag(h(result.model_name))}${tag(result.eval_id)}</div>
    <div class="split eval-layout"><div>${table}</div><div>${evalChart(s, m)}</div></div>
    ${refTable}
    <details><summary>${tr("Deney koşulları", "Experimental conditions")}</summary><ul>
      <li>${tr("Aynı sorular", "Same questions")}: ${c.same_questions ? "✓" : "—"} · ${tr("Aynı model", "Same model")}: ${c.same_model ? "✓" : tr("geçerli değil (simülasyon)", "n/a (simulation)")}</li>
      <li>${tr("Kaynak erişimi", "Source access")}: ${h(c.source_access)}</li><li>${h(c.budget_note)}</li><li>${tr("Vakalar", "Cases")}: ${h(Array.isArray(c.cases) ? c.cases.join(", ") : c.cases)}</li>
      <li>${tr("Veri seti", "Dataset")}: ${h((c.dataset || "k11").toUpperCase())}${c.model_override ? " · " + tr("bu değerlendirme için seçilen yerel model", "local model chosen for this evaluation") : ""}</li></ul></details>
    ${records ? `<details><summary>${tr("Vaka kayıtları", "Case records")}</summary><div class="table-wrap"><table><thead><tr>${["Case", tr("Yöntem", "Method"), tr("Durum", "Status"), "ms", "LLM", tr("Arama", "Search"), "Token", tr("İddia", "Claims"), tr("Hata", "Error")].map(x => `<th>${x}</th>`).join("")}</tr></thead><tbody>${records}</tbody></table></div></details>` : ""}</article>`;
}

async function renderEvaluationPage(revision) {
  clearTimeout(evalTimer);
  document.title = tr("Değerlendirme", "Evaluation") + " · " + name();
  let data;
  try { data = await api("/api/evaluations"); } catch (error) { if (revision === state.revision) showError(error); return; }
  if (revision !== state.revision) return;
  const running = data.jobs.filter(j => j.status === "running");
  const failed = data.jobs.filter(j => j.status === "failed");
  const latestLive = {};
  for (const r of data.results) if (!r.is_simulated && !latestLive[r.provider]) latestLive[r.provider] = r;
  const providerCols = ["evren", "local_llm"];
  const providerTable = `<div class="table-wrap"><table><thead><tr><th scope="col">${tr("Metrik (çok ajan / tek ajan)", "Metric (multi / single)")}</th>${providerCols.map(p => `<th scope="col">${engineName(p)}</th>`).join("")}</tr></thead><tbody>
    ${METRIC_ROWS.map(([key, , t, e]) => `<tr><th scope="row">${tr(t, e)}</th>${providerCols.map(p => {
      const r = latestLive[p];
      return `<td>${r ? `${h(r.summary.multi_agent[key])} / ${h(r.summary.single_agent[key])}` : `<small>${tr("Canlı çalıştırma yok — doğrulanmadı", "No live run — unverified")}</small>`}</td>`;
    }).join("")}</tr>`).join("")}</tbody></table></div>`;
  const human = Object.entries(data.human || {});
  main.innerHTML = `<h1>${tr("Tek ajan ve çok ajan değerlendirmesi", "Single vs multi-agent evaluation")}</h1>
    ${card(tr("Değerlendirme başlat", "Start an evaluation"), `<form id="eval-form" class="row">
      ${select("mode", tr("Tür", "Type"), [["offline", tr("Çevrimdışı simülasyon (model çağrısı yok)", "Offline simulation (no model calls)")], ["live", tr("Canlı (gerçek model)", "Live (real model)")]], "offline")}
      ${select("llm_provider", tr("Model sağlayıcısı", "LLM provider"), providerOptions(), state.draft.llm_provider || "evren")}
      ${select("dataset", tr("Veri seti", "Dataset"), [["k11", tr("K11 — 10 soru (eski ölçüt)", "K11 — 10 questions (legacy metric)")], ["k12", tr("K12 — 23 vaka, referans cevaplı (yalnızca canlı)", "K12 — 23 cases with reference answers (live only)")]], "k11")}
      <label>${tr("Yerel model (yalnızca bu değerlendirme)", "Local model (this evaluation only)")}<select name="local_model"><option value="">${tr("Varsayılan", "Default")}${data.default_local_model ? ` (${h(data.default_local_model)})` : ""}</option></select></label>
      <label>${tr("Vakalar (boş = tümü)", "Cases (empty = all)")}<input name="case_ids" placeholder="Q01,Q02 / R01,R19"></label>
      <button class="primary" ${running.length ? "disabled" : ""}>${tr("Başlat", "Start")}</button></form>
      <small>${tr("Canlı değerlendirme seçilen sağlayıcıyla her vaka için tek ajan ve çok ajan yöntemlerini aynı sorular ve aynı sabit kaynaklarla çalıştırır; yerel modelde uzun sürebilir.", "A live evaluation runs both methods per case with the selected provider, the same questions and the same fixed sources; it can take long on a local model.")}</small>
      <small>${tr("Yerel model seçimi yalnızca bu değerlendirmeyi etkiler; varsayılan model Ayarlar'da değişmeden kalır.", "The local model choice affects only this evaluation; the default model in Settings stays unchanged.")}</small>
      ${running.map(j => `<p class="warn alert" role="status">${tr("Çalışıyor", "Running")} · ${h(j.mode)} · ${h(engineName(j.provider))}${j.local_model ? " · " + h(j.local_model) : ""} · ${h((j.dataset || "k11").toUpperCase())} · ${h(j.progress)}</p>`).join("")}
      ${failed.slice(-2).map(j => `<p class="bad alert">${tr("Başarısız", "Failed")} · ${h(j.mode)} · ${h(j.error)}</p>`).join("")}
      <p id="eval-error" class="bad" role="alert" hidden></p>`)}
    ${card(tr("Sağlayıcıya göre son canlı sonuçlar", "Latest live results by provider"), providerTable)}
    ${card(tr("İnsan değerlendirmesi (otomatik metriklerden ayrı)", "Human evaluation (separate from automatic metrics)"), human.length ? `<div class="table-wrap"><table><thead><tr>
      ${[["Motor", "Engine"], ["Doğru", "Correct"], ["Yanlış", "Incorrect"], ["Emin değil", "Unsure"], ["Doğruluk", "Accuracy"]].map(([t, e]) => `<th scope="col">${tr(t, e)}</th>`).join("")}</tr></thead><tbody>
      ${human.map(([engine, v]) => `<tr><td>${h(engineName(engine) !== "—" ? engineName(engine) : engine)}</td><td>${v.correct}</td><td>${v.incorrect}</td><td>${v.unsure}</td><td>${pct(v.accuracy)}</td></tr>`).join("")}</tbody></table></div>`
      : `<p class="muted">${tr("Henüz insan etiketi yok. Bir raporun “Doğrulama” sekmesinden iddiaları etiketleyin.", "No human labels yet. Label claims from a report's “Verification” tab.")}</p>`)}
    ${data.results.map(evalResultCard).join("") || card(tr("Sonuç yok", "No results"), `<p class="muted">${tr("Henüz değerlendirme çalıştırılmadı.", "No evaluation has been run yet.")}</p>`)}`;
  if (running.length) evalTimer = setTimeout(() => { if (route() === "/evaluation") void renderEvaluationPage(state.revision); }, 4000);
  void fillLocalModelOptions();
}

async function fillLocalModelOptions() {
  const sel = document.querySelector('#eval-form [name="local_model"]');
  if (!sel) return;
  try {
    const res = await api("/api/llm/local/models");
    for (const id of res.models || []) {
      if (/embed/i.test(id)) continue;
      const opt = document.createElement("option");
      opt.value = id; opt.textContent = id;
      sel.append(opt);
    }
  } catch { /* yerel sunucu yoksa yalnızca varsayılan seçenek kalır */ }
}

document.addEventListener("submit", async event => {
  if (event.target.id !== "eval-form") return;
  event.preventDefault();
  const data = new FormData(event.target);
  const button = event.target.querySelector(".primary");
  button.disabled = true;
  try {
    await postJson("/api/evaluations", {mode: data.get("mode"), llm_provider: data.get("llm_provider"),
      dataset: data.get("dataset"), local_model: data.get("local_model") || null,
      case_ids: String(data.get("case_ids") || "").split(/[\s,]+/).filter(Boolean).slice(0, 25)});
    await renderEvaluationPage(state.revision);
  } catch (error) {
    const out = document.querySelector("#eval-error");
    out.hidden = false;
    out.textContent = error.message;
    button.disabled = false;
  }
});
