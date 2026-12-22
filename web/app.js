"use strict";

const main = document.querySelector("#workspace");
const sidebar = document.querySelector("#sidebar");
const state = {
  config: null, draft: {question: "", mode: "demo", depth: "standard", language: "tr", llm_provider: "evren", options: {research_mode: "hybrid"}},
  runs: [], filter: "", historyPage: 1, run: null, route: "/", revision: 0, preset: null,
  parent: null, activeResearch: null, connectionsOpen: false,
};
const historyPageSize = 5;
const h = (value) => String(value ?? "").replace(/[&<>"']/g, c => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[c]));
const tr = (turkish, english) => state.draft.language === "en" ? english : turkish;
const name = () => tr("Araştırma Asistanı", "Research Assistant");
const route = () => location.hash.slice(1) || "/";
const runLink = (id, tab = "") => "#/run/" + encodeURIComponent(id) + (tab ? "/" + tab : "");
const viewedRunTab = id => {
  const path = route().split("?")[0];
  const base = "/run/" + encodeURIComponent(id);
  return path === base ? "report" : path.startsWith(base + "/") ? path.slice(base.length + 1) : null;
};
const tag = (label, kind = "") => `<span class="pill ${kind}">${h(label)}</span>`;
const announce = (message) => { document.querySelector("#announcement").textContent = message; };
const modeName = (mode) => mode === "live" ? tr("Canlı", "Live") : "Demo";
const locale = () => state.draft.language === "en" ? "en-US" : "tr-TR";
const THEME_ICONS = {
  sun: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>',
  moon: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3a7 7 0 0 0 9.79 9.79Z"/></svg>',
};
const currentTheme = () => document.documentElement.dataset.theme === "dark" ? "dark" : "light";
function applyTheme(theme, persist = false) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = next;
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", next === "dark" ? "#0b1120" : "#f3f5f8");
  if (persist) {
    try { localStorage.setItem("p04_theme", next); } catch {}
  }
  const btn = document.querySelector("[data-toggle-theme]");
  if (btn) {
    const isDark = next === "dark";
    const label = isDark ? tr("Açık temaya geç", "Switch to light theme") : tr("Koyu temaya geç", "Switch to dark theme");
    btn.innerHTML = isDark ? THEME_ICONS.sun : THEME_ICONS.moon;
    btn.setAttribute("aria-label", label);
    btn.setAttribute("title", label);
    btn.setAttribute("aria-pressed", String(isDark));
  }
}
try {
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", event => {
    try { if (localStorage.getItem("p04_theme")) return; } catch {}
    applyTheme(event.matches ? "dark" : "light");
  });
} catch {}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : tr("Alanları kontrol edin.", "Check the fields."));
  }
  return data;
}

function renderSidebar() {
  const isDark = currentTheme() === "dark";
  const themeLabel = isDark ? tr("Açık temaya geç", "Switch to light theme") : tr("Koyu temaya geç", "Switch to dark theme");
  sidebar.setAttribute("aria-label", tr("Araştırma geçmişi", "Research history"));
  sidebar.innerHTML = `<div class="sidebar-head">
      <a class="brand" href="#/"><img src="/static/logo.svg" width="34" height="34" alt="">${name()}</a>
      <button type="button" class="theme-toggle" data-toggle-theme aria-label="${h(themeLabel)}" title="${h(themeLabel)}" aria-pressed="${isDark}">${isDark ? THEME_ICONS.sun : THEME_ICONS.moon}</button>
    </div>
    ${typeof mainNav === "function" ? mainNav() : ""}
    <div id="background-research" aria-live="polite"></div>
    <label>${tr("Geçmişte ara", "Search history")}<input id="history-search" type="search" value="${h(state.filter)}"></label>
    <div class="history" id="history-list"></div>
    <nav class="history-pagination" id="history-pagination" aria-label="${tr("Geçmiş sayfaları", "History pages")}"></nav>
    <div class="sidebar-footer">
      <button type="button" class="sidebar-footer-title" data-toggle-connections aria-expanded="${Boolean(state.connectionsOpen)}" aria-controls="connection-summary">
        <span>${tr("Bağlantılar", "Connections")}</span><span class="sidebar-footer-chevron" aria-hidden="true">›</span>
      </button><div class="row" id="connection-summary" ${state.connectionsOpen ? "" : "hidden"}></div>
    </div>`;
  renderHistory();
  renderConnections();
  renderBackgroundResearch();
}

function renderBackgroundResearch() {
  const target = document.querySelector("#background-research");
  if (!target) return;
  const job = state.activeResearch;
  if (!job) { target.innerHTML = ""; return; }
  const status = job.status === "completed" ? tr("Araştırma tamamlandı", "Research complete")
    : job.status === "failed" ? tr("Araştırma tamamlanamadı", "Research failed")
      : job.status === "cancelled" ? tr("Araştırma durduruldu", "Research stopped")
        : tr("Araştırma sürüyor", "Research in progress");
  const label = `<strong>${status}</strong><small>${h(job.question)}</small>`;
  target.innerHTML = `<div class="background-research">${job.run_id
    ? `<a href="${runLink(job.run_id)}">${label}</a>` : label}</div>`;
}

function renderHistory() {
  const list = document.querySelector("#history-list");
  if (!list) return;
  let day = "";
  const filter = state.filter.toLocaleLowerCase(locale());
  const records = state.runs.filter(item => [item.display_title, item.question].some(
    value => String(value || "").toLocaleLowerCase(locale()).includes(filter),
  ));
  const totalPages = Math.max(1, Math.ceil(records.length / historyPageSize));
  state.historyPage = Math.min(Math.max(1, state.historyPage), totalPages);
  const pageRecords = records.slice((state.historyPage - 1) * historyPageSize, state.historyPage * historyPageSize);
  list.innerHTML = pageRecords.map(item => {
    const date = new Date(item.started_at).toLocaleDateString(locale());
    const heading = date === day ? "" : `<strong class="history-date">${h(date)}</strong>`;
    day = date;
    const link = runLink(item.run_id);
    return `${heading}<a href="${link}" ${location.hash.startsWith(link) ? 'aria-current="page"' : ""}>
      ${h(item.display_title)}<small>${modeName(item.mode)} · ${item.supported_claim_count} ${tr("bulgu", "findings")}
      · ${item.quality_score == null ? "—" : h(item.quality_score + "/100")}</small></a>`;
  }).join("") || `<small>${tr("Araştırma bulunamadı.", "No research found.")}</small>`;
  const pagination = document.querySelector("#history-pagination");
  if (!pagination) return;
  if (totalPages === 1) { pagination.innerHTML = ""; return; }
  const first = Math.max(1, Math.min(state.historyPage - 2, totalPages - 4));
  const pages = Array.from({length: Math.min(5, totalPages)}, (_, i) => first + i);
  const button = (page, label, accessibleLabel = label, disabled = false) =>
    `<button type="button" data-history-page="${page}" aria-label="${h(accessibleLabel)}" ${disabled ? "disabled" : ""} ${page === state.historyPage && !disabled ? 'aria-current="page"' : ""}>${h(label)}</button>`;
  pagination.innerHTML = button(state.historyPage - 1, "‹", tr("Önceki sayfa", "Previous page"), state.historyPage === 1)
    + pages.map(page => button(page, String(page))).join("")
    + button(state.historyPage + 1, "›", tr("Sonraki sayfa", "Next page"), state.historyPage === totalPages);
}

function renderConnections() {
  const el = document.querySelector("#connection-summary");
  if (!el || !state.config) return;
  const activeLocal = state.config.active_llm_provider === "local_llm";
  const items = [
    ["EVREN", "llm", "llm"],
    ...(activeLocal || state.config.local_llm_health?.status !== "unchecked" ? [["Local LLM", "local_llm", "local_llm_config"]] : []),
    ["Tavily", "search", "tavily"],
  ];
  el.innerHTML = items.map(([label, check, key]) => {
    const status = state.config[check + "_health"]?.status;
    const present = state.config["has_" + key + "_key"] || state.config["has_" + key];
    const text = status === "ok" ? tr("Bağlı", "Connected")
      : status === "error" ? tr("Hata", "Error")
        : present ? tr("Test edilmedi", "Untested") : tr("Anahtar eksik", "Key missing");
    return tag(label + " · " + text, status === "ok" ? "good" : status === "error" ? "bad" : "warn");
  }).join("");
}

function questionType(value) {
  if (/karşılaştır|hangisi|\bvs\b|compare/i.test(value)) return tr("Karşılaştırmalı", "Comparative");
  if (/\bkaç\b|ne kadar|how (many|much)|%/i.test(value)) return tr("Sayısal", "Quantitative");
  if (/nedir|kimdir|hakkında|what is|who is/i.test(value)) return tr("Tanımsal", "Definitional");
  return value.trim() ? tr("Açık uçlu", "Open-ended") : "—";
}

function select(name, label, entries, selected) {
  return `<label>${label}<select name="${name}">${entries.map(([value, text]) =>
    `<option value="${h(value)}" ${value === selected ? "selected" : ""}>${h(text)}</option>`).join("")}</select></label>`;
}

function renderHome() {
  const d = state.draft;
  const options = d.options || {};
  const presets = state.config?.presets || [];
  const onboarding = state.config && (!state.config.has_llm_key || !state.config.has_tavily_key)
    ? card(tr("İlk araştırmanı başlat","Start your first research"),`<img class="onboarding-logo" src="/static/logo.svg" alt="" width="48" height="48"><ol><li>${tr("Hazır bir soruyu seçerek Demo modunu dene.","Try Demo with a sample question.")}</li>
      <li><a href="#/settings">${tr("Canlı araştırma bağlantılarını ayarla","Set up live research connections")}</a>
      ${tr(" ve bağlantıları test et."," and test the connections.")}</li></ol>`) : "";
  main.innerHTML = `<h1>${tr("Ne araştırmak istiyorsun?", "What would you like to research?")}</h1>${onboarding}
    <form class="card" id="research" novalidate>
      <label for="question">${tr("Araştırma sorusu", "Research question")}</label>
      <textarea id="question" name="question" maxlength="2000" aria-describedby="question-info form-error" placeholder="${tr("Örneğin Anıtkabir nasıl inşa edildi?", "For example, how was Anıtkabir built?")}">${h(d.question)}</textarea>
      <div class="row between muted" id="question-info"><span id="question-type"></span><span id="question-count"></span></div>
      <p id="form-error" class="bad" role="alert" hidden></p>
      <div class="row">
        ${select("mode", tr("Mod", "Mode"), [["live",tr("Canlı Web","Live Web")],["demo","Demo"]], d.mode)}
        ${select("llm_provider", tr("Model sağlayıcısı", "LLM provider"), [["evren",tr("EVREN (Uzak API)","EVREN (Remote API)")],["local_llm",tr("Okul LLM (OpenAI uyumlu)","School LLM (OpenAI compatible)")]], d.llm_provider || "evren")}
        ${select("depth", tr("Derinlik", "Depth"), [["fast",tr("Hızlı","Fast")],["standard",tr("Standart","Standard")]], d.depth)}
        ${select("language", tr("Dil", "Language"), [["tr","Türkçe"],["en","English"]], d.language)}
        ${select("research_mode", tr("Araştırma kapsamı", "Research scope"), [["web",tr("Web","Web")],["academic",tr("Akademik","Academic")],["hybrid",tr("Hibrit (Web + Akademik)","Hybrid (Web + Academic)")]], options.research_mode || "web")}
      </div>
      <label class="check"><input type="checkbox" name="review_plan" ${d.review_plan ? "checked" : ""}>
        ${tr("Başlamadan önce araştırma planını incele ve onayla","Review and approve the research plan before starting")}</label>
      ${d.mode === "demo" && (options.research_mode || "web") !== "web" ? `<p class="muted"><small>${tr("Demo modu sabit web kaynaklarıyla çalışır; akademik/hibrit kapsam yalnızca canlı modda uygulanır.","Demo mode uses fixed web sources; academic/hybrid scope applies only in live mode.")}</small></p>` : ""}
      <details id="advanced" ${state.advancedOpen ? "open" : ""}><summary>${tr("Gelişmiş seçenekler", "Advanced options")}</summary>
        <div class="grid">
          ${select("source_priority", tr("Kaynak önceliği", "Source priority"), [["balanced",tr("Dengeli","Balanced")],["official",tr("Resmî","Official")],["academic",tr("Akademik","Academic")]], options.source_priority || "balanced")}
          <label>${tr("Başlangıç tarihi","Start date")}<input type="date" name="start_date" value="${h(options.start_date)}"></label>
          <label>${tr("Bitiş tarihi","End date")}<input type="date" name="end_date" value="${h(options.end_date)}"></label>
          <label>${tr("Hariç tutulacak alan adları","Excluded domains")}<input name="excluded_domains" value="${h(options.excluded_domains?.join(", "))}" placeholder="example.org"></label>
          <label>${tr("Yayın yılı (başlangıç)","Publication year (from)")}<input type="number" name="year_from" min="1800" max="2100" value="${h(options.year_from)}"></label>
          <label>${tr("Yayın yılı (bitiş)","Publication year (to)")}<input type="number" name="year_to" min="1800" max="2100" value="${h(options.year_to)}"></label>
          <label>${tr("Dahil edilecek DOI'ler","DOIs to include")}<input name="included_dois" value="${h(options.included_dois?.join(", "))}" placeholder="10.1000/xyz123"></label>
          <label>${tr("Hariç tutulacak URL'ler","URLs to exclude")}<input name="excluded_urls" value="${h(options.excluded_urls?.join(" "))}" placeholder="https://…"></label>
        </div>
        <fieldset class="agent-pick"><legend>${tr("Ajanlar (boş bırakılırsa planlayıcı seçer)","Agents (planner chooses if left empty)")}</legend>
          ${[["web","Web"],["academic",tr("Akademik","Academic")],["technical",tr("Teknik","Technical")],["evidence",tr("Kanıt","Evidence")]].map(([k,l]) =>
            `<label class="check"><input type="checkbox" name="agents" value="${k}" ${(options.agents || []).includes(k) ? "checked" : ""}>${l}</label>`).join("")}
        </fieldset>
        <div id="doc-picker"></div>
        <small>${tr("Tarih aralığı, yayın tarihi bilinen web kaynaklarına uygulanır.", "The date range applies to web sources with a known publication date.")}</small>
      </details>
      <div class="row between"><small id="estimate" role="status"></small><button class="primary" type="submit">${tr("Araştırmayı başlat","Start research")}</button></div>
    </form>
    <section class="card"><h2>${tr("Örnek sorular", "Sample questions")}</h2><div class="grid">
      ${presets.map(p => `<button type="button" class="sample" data-preset="${h(p.key)}">${h(tr(p.label,p.label_en))}</button>`).join("")}
    </div></section>
    <section class="card"><h2>${tr("Son araştırmalar", "Recent research")}</h2><div id="recent-runs"></div></section>`;
  updateQuestion();
  renderRecent();
  void estimate();
  if (typeof fillDocPicker === "function") void fillDocPicker();
}

function updateQuestion() {
  document.querySelector("#question-count").textContent = Array.from(state.draft.question).length + "/2000";
  document.querySelector("#question-type").textContent = questionType(state.draft.question);
}

function renderRecent() {
  const el = document.querySelector("#recent-runs");
  if (el) el.innerHTML = state.runs.slice(0, 5).map(item =>
    `<p><a href="${runLink(item.run_id)}">${h(item.display_title)}</a> · ${modeName(item.mode)}</p>`,
  ).join("") || `<p class="muted">${tr("Henüz kayıt yok.", "No records yet.")}</p>`;
}

async function estimate() {
  const target = document.querySelector("#estimate");
  if (!target) return;
  const params = new URLSearchParams({mode: state.draft.mode, depth: state.draft.depth});
  try {
    const data = await api("/api/research/estimate?" + params);
    if (state.draft.mode !== params.get("mode") || state.draft.depth !== params.get("depth")) return;
    target.textContent = `${tr("Tahmin", "Estimate")} · ${data.seconds.join("–")} ${tr("sn", "s")} · ${data.usd == null ? tr("maliyet bilinmiyor", "cost unknown") : "$" + data.usd.toFixed(4)}`;
  } catch {
    target.textContent = tr("Tahmin alınamadı.", "Estimate unavailable.");
  }
}

async function refreshRuns() {
  try {
    state.runs = (await api("/api/runs")).runs;
    renderHistory();
    renderRecent();
  } catch (error) { announce(error.message); }
}

function showError(error) {
  main.innerHTML = `<div class="card"><p class="bad" role="alert">${h(error.message)}</p><a href="#/">${tr("Ana sayfa","Home")}</a></div>`;
}

async function navigate() {
  const here = route();
  const revision = ++state.revision;
  state.route = here;
  document.title = name();
  document.documentElement.lang = state.draft.language;
  document.querySelector("#skip-link").textContent = tr("İçeriğe geç", "Skip to content");
  renderHistory();
  if (here === "/") {
    renderHome();
  } else if (here === "/settings") {
    main.innerHTML = `<h1>${tr("Ayarlar","Settings")}</h1><p role="status">${tr("Yükleniyor…","Loading…")}</p>`;
    try {
      const [settings, catalog, localCatalog] = await Promise.all([
        api("/api/settings"),
        api("/api/llm/models").catch(() => ({models: [], auto: null, error: "unavailable"})),
        api("/api/llm/local/models").catch(() => ({models: [], auto: null, error: "unavailable"})),
      ]);
      if (revision === state.revision) renderSettings(settings, catalog, localCatalog);
    } catch (error) { if (revision === state.revision) showError(error); }
  } else if (typeof routeExtra === "function" && routeExtra(here, revision)) {
    // ek sayfalar (belgeler, akademik arama, değerlendirme, plan onayı) academic.js içinde
  } else {
    const match = here.split("?")[0].match(/^\/run\/([^/]+)(?:\/(sources|evidence|process|papers|verification|gaps|chat))?$/);
    if (!match) return showError(new Error(tr("Sayfa bulunamadı.", "Page not found.")));
    const id = decodeURIComponent(match[1]);
    try {
      state.run = await api("/api/runs/" + encodeURIComponent(id));
      if (revision !== state.revision) return;
      if (state.run.job) {
        state.pollDeadline = Date.now() + 360000;
        showProgress(state.run.job);
        if (["running", "stopping"].includes(state.run.job.status)) pollRun(id, revision);
      } else showRun(state.run, match[2] || "report");
    } catch (error) { if (revision === state.revision) showError(error); }
  }
  main.focus({preventScroll: true});
}

function card(title, body) {
  return `<section class="card"><h2>${title}</h2>${body}</section>`;
}

function citation(bundle, id, claim = null) {
  const source = bundle.sources.find(s => s.source_id === id);
  if (!source) return h(id);
  const findings = bundle.report?.findings || [];
  const evidence = claim?.citation_ids.includes(id) ? claim : findings.find(f => f.citation_ids.includes(id));
  const quote = evidence?.quotes?.find(q => q.source_id === id)?.quote ||
    (evidence?.source?.source_id === id ? evidence.primary_quote : null);
  const tooltip = quote || tr("Bu atıf için alıntı yok.", "No excerpt for this citation.");
  return `<span class="citation"><a href="${runLink(bundle.metadata.run_id,"sources")}?source=${encodeURIComponent(id)}" aria-label="${h(source.display_label + ". " + tooltip)}">${h(id)}</a>
    <span class="citation-tip" aria-hidden="true"><strong>${h(source.display_label)}</strong><br>${h(tooltip)}</span></span>`;
}

function cited(text, bundle) {
  const safe = h(text);
  return safe.replace(/\[(S\d+)\]/g, (_, id, offset) => {
    const prefix = safe.slice(Math.max(0, offset - 650),offset).toLocaleLowerCase(locale());
    const finding = bundle.report?.findings.find(item => item.citation_ids.includes(id) &&
      prefix.includes(h(item.statement.trim().replace(/[.!?]+$/,"")).toLocaleLowerCase(locale())));
    return citation(bundle,id,finding);
  });
}
function citations(ids, bundle, claim) {
  return (ids || []).map(id => citation(bundle,id,claim)).join(" ");
}
function followButton(question, label) {
  return `<button type="button" data-follow="${h(question)}">${h(label)}</button>`;
}
const empty = (t, e) => `<p class="muted">${tr(t,e)}</p>`;
const statusKind = value => ({supported:"good", answered:"good", insufficient:"warn", partially_answered:"warn", conflicting:"warn", irrelevant:"bad", contradicted:"bad"}[value] || "");
const qualityName = value => ({
  high:tr("Yüksek","High"), needs_improvement:tr("Geliştirme gerekli","Needs improvement"),
  insufficient_evidence:tr("Kanıt yetersiz","Insufficient evidence"),
}[value] || value || "—");
const qualityLabels = {
  answered_sub_question_ratio:["Alt soru kapsamı","Subquestion coverage"], supported_finding_count:["Destekli bulgular","Supported findings"],
  trusted_source_ratio:["Güvenilir kaynak oranı","Trusted source ratio"], social_sources_used:["Sosyal kaynak kullanımı","Social sources used"],
  local_fallback_used:["Yedek motor","Local fallback"], coverage_points:["Kapsam","Coverage"], finding_points:["Bulgular","Findings"],
  trusted_source_points:["Kaynak niteliği","Source quality"], source_integrity_points:["Kanıt bütünlüğü","Evidence integrity"],
  engine_points:["Motor","Engine"], score_cap_adjustment:["Puan sınırı","Score cap"],
};
const engineName = value => ({evren:"EVREN",local_llm:tr("Yerel LLM","Local LLM"),demo:"Demo",local_fallback:tr("Yerel motor","Local fallback")}[value] || "—");
const money = value => value == null ? "—" : "$" + Number(value).toFixed(5);
function qualityList(breakdown) {
  return `<dl class="quality-detail">${Object.entries(breakdown || {}).map(([key,value]) =>
    `<div><dt>${h(qualityLabels[key] ? tr(...qualityLabels[key]) : key)}</dt><dd>${h(key.endsWith("_ratio") ? Math.round(value*100)+"%" : value)}</dd></div>`,
  ).join("")}</dl>`;
}

function renderReport(bundle) {
  const r = bundle.report || {};
  const facts = (r.key_facts || []).map(f => `<tr><th scope="row">${h(f.label)}</th><td>${h(f.value)}</td>
    <td>${new Set(f.source_ids.map(id => bundle.sources.find(s=>s.source_id===id)?.duplicate_of_source_id || id)).size} · ${citations(f.source_ids,bundle)}</td></tr>`).join("");
  const timeline = (r.timeline || []).map(item => `<li><strong>${h(item.date)}</strong> · ${h(item.event)} ${citations(item.source_ids,bundle)}</li>`).join("");
  const findings = r.findings || [];
  const questions = (r.sub_questions || []).map(sq => `<details>
    <summary>${h(sq.text)} ${tag(sq.status_label,statusKind(sq.status))}</summary>
    ${findings.filter(f => f.sq_id === sq.sq_id).map(f => `<p>${f.language_note ? tag(f.language_note,"warn") : cited(f.statement,bundle)} ${citations(f.citation_ids,bundle,f)}</p>
      <blockquote>${h(f.primary_quote)}</blockquote>`).join("") || empty("Destekli bulgu yok.","No supported findings.")}
    ${followButton(sq.text,tr("Derinleştir","Investigate further"))}
    </details>`).join("");
  const conflicts = (r.conflicts || []).map(c => `<article><h3>${h(c.statement)}</h3><p>${h(c.explanation)}</p>
    <div class="split">${[c.side_a,c.side_b].map(side=>`<blockquote>${h(side.quote)} ${citation(bundle,side.source_id)}</blockquote>`).join("")}</div></article>`).join("");
  const limitations = (r.limitations || []).map(l => `<li>${tag(l.verdict_label,statusKind(l.verdict))} ${h(l.statement)} · ${h(l.rationale)}</li>`).join("");
  const excluded = bundle.sources.filter(s=>s.exclusion_reason).map(s => `<li>${h(s.display_label)} · ${h(reasonLabel(s.exclusion_reason))}</li>`).join("");
  const bibliography = (r.bibliography || []).map(b => `<li>${b.url ? `<a href="${h(b.url)}" target="_blank" rel="noopener noreferrer">${h(b.display_label)}</a>` : h(b.display_label)}
    ${b.published_date ? " · " + h(b.published_date) : ""}</li>`).join("");
  const links = (items) => `<ul class="suggestions">${(items || []).map(item =>
    `<li>${followButton(item.value,item.value)} ${citations(item.source_ids,bundle)}</li>`).join("")}</ul>`;
  return [
    card(tr("Kısa yanıt","Short answer"), `<p>${cited(r.short_answer,bundle)}</p>`),
    ...(facts ? [card(tr("Temel bilgiler","Key facts"), `<div class="table-wrap"><table><thead><tr><th>${tr("Bilgi","Fact")}</th><th>${tr("Değer","Value")}</th><th>${tr("Kaynaklar","Sources")}</th></tr></thead><tbody>${facts}</tbody></table></div>`)] : []),
    ...(timeline ? [card(tr("Zaman çizelgesi","Timeline"), `<ol class="timeline">${timeline}</ol>`)] : []),
    card(tr("Alt sorular","Subquestions"), questions || empty("Alt soru yok.","No subquestions.")),
    card(tr("Çelişen kaynaklar","Conflicting sources"), conflicts || empty("Çelişki bulunmadı.","No conflicts found.")),
    card(tr("Sınırlılıklar ve kaynakça","Limitations and bibliography"),
      (limitations ? `<ul>${limitations}</ul>` : empty("Sınırlılık kaydedilmedi.","No limitations recorded.")) +
      (excluded ? `<details><summary>${tr("Elenen kaynaklar","Excluded sources")}</summary><ul>${excluded}</ul></details>` : "") +
      (bibliography ? `<ol>${bibliography}</ol><button type="button" data-copy="apa">${tr("APA biçiminde kopyala","Copy as APA")}</button>` : empty("Kaynakça boş.","Bibliography is empty."))),
    card(tr("Araştırmaya devam et","Continue research"), `<form id="follow-question"><label>${tr("Takip sorusu","Follow-up question")}
      <input name="question" minlength="10" maxlength="2000" required></label><button class="primary">${tr("Araştır","Research")}</button></form>
      ${r.follow_up_questions?.length ? `<h3>${tr("Önerilen sorular","Suggested questions")}</h3>${links(r.follow_up_questions)}` : ""}
      ${r.related_topics?.length ? `<h3>${tr("İlgili konular","Related topics")}</h3>${links(r.related_topics)}` : ""}`),
    ...(bundle.children?.length ? [card(tr("Bu rapordan türeyen araştırmalar","Research derived from this report"),
      `<ul>${bundle.children.map(child=>`<li><a href="${runLink(child.run_id)}">${h(child.question)}</a></li>`).join("")}</ul>`)] : []),
  ].join("");
}

function showRun(bundle, tab = "report") {
  state.run = bundle;
  const m = bundle.metadata;
  const report = bundle.report;
  document.title = m.display_title + " · " + name();
  const base = "/api/runs/" + encodeURIComponent(m.run_id) + "/export/";
  const download = (ext, label) => bundle.persisted
    ? `<a class="button" href="${base + ext}">${label}</a>`
    : `<button type="button" disabled>${label}</button>`;
  const tabs = [["report","Rapor","Report"],["sources","Kaynaklar","Sources"],["papers","Makaleler ve karşılaştırma","Papers and comparison"],
    ["evidence","Kanıt zinciri","Evidence chain"],["verification","Doğrulama","Verification"],["gaps","Çelişkiler ve boşluklar","Conflicts and gaps"],
    ["chat","Takip sohbeti","Follow-up chat"],["process","Süreç ve kalite","Process and quality"]];
  const fallback = m.used_local_fallback ? `<p class="warn alert" role="status"><strong>${tr("Sınırlı kalite","Limited quality")}</strong> ·
    ${h(m.fallback_reason)} <button type="button" data-rerun="model">${tr("Model ile yeniden çalıştır","Rerun with model")}</button></p>` : "";
  const budget = ["budget_exhausted","timeout"].includes(m.error_type);
  const failure = m.error_message ? `<div class="${budget ? "warn" : "bad"} alert" role="alert">
    <strong>${budget ? tr("Bütçe doldu veya süre aşıldı. Elde edilen bulgular gösteriliyor.","Budget or time limit reached. Available findings are shown.") :
      tr("Araştırma tamamlanamadı.","Research could not complete.")}</strong>
    <details><summary>${tr("Ayrıntılar","Details")}</summary>${h(m.error_message)}</details>
    ${m.llm_engine==="evren" ? `<a href="#/settings">${tr("Bağlantı ve bütçe ayarları","Connection and budget settings")}</a>` : ""}
    <button type="button" data-rerun="same">${tr("Tekrar dene","Try again")}</button></div>` : "";
  const noSources = !m.source_count && !m.error_message ? `<p class="warn alert">${tr("Kaynak bulunamadı. Soruyu genişleterek tekrar dene.","No sources found. Try broadening the question.")}</p>` : "";
  const score = report?.quality_score;
  main.innerHTML = `<div class="report-header"><div>
    <h1>${h(m.display_title)}</h1><p class="muted">${h(m.question)}</p>
    ${m.parent_run_id ? `<a href="${runLink(m.parent_run_id)}">${tr("Üst araştırma","Parent research")}</a>` : ""}
    <div class="row">${[modeName(m.mode), m.source_count+" "+tr("kaynak","sources"), (m.round_count || 0)+" "+tr("tur","rounds"),
      engineName(m.llm_engine), (m.total_tokens ?? "—")+" token", money(m.estimated_cost_usd)].map(v=>tag(v)).join("")}</div>
    </div><aside class="quality-header"><div class="score-ring" style="--score:${Math.min(100,Math.max(0,Number(score)||0))}%" role="img" aria-label="${tr("Kalite puanı","Quality score")}: ${score ?? "—"}">
    <strong>${score ?? "—"}</strong><small>/100</small></div><p>${h(m.status === "failed" ? tr("Değerlendirilmedi","Not assessed") : qualityName(report?.research_quality))}</p>
    <details><summary>${tr("Puan kalemleri","Score breakdown")}</summary>${qualityList(report?.quality_breakdown)}</details></aside></div>
    ${fallback}${failure}${noSources}
    ${!bundle.persisted ? `<p class="warn alert" role="alert">${h(bundle.persist_error || tr("Rapor kaydedilemedi.","Could not save the report."))}
      <button type="button" data-retry-save>${tr("Yeniden kaydet","Retry save")}</button></p>` : ""}
    <nav class="row report-nav" aria-label="${tr("Rapor bölümleri","Report sections")}">${tabs.map(([key,t,e])=>
      `<a class="button" href="${runLink(m.run_id,key==="report"?"":key)}" ${key===tab?'aria-current="page"':""}>${tr(t,e)}</a>`,
    ).join("")}<span class="nav-gap"></span>${download("pdf","PDF")}${download("md","Markdown")}
    ${bundle.persisted ? `<details class="export-menu"><summary class="button">${tr("Akademik dışa aktar","Academic export")}</summary><div>
      ${[["docx?style=apa","DOCX · APA"],["docx?style=ieee","DOCX · IEEE"],["academic-md?style=apa","Markdown · APA"],["academic-md?style=ieee","Markdown · IEEE"],["json","JSON"]]
        .map(([p,l])=>`<a class="button" href="${base+p}">${l}</a>`).join("")}</div></details>` : ""}
    <button type="button" data-copy="report" ${bundle.persisted ? "" : "disabled"}>${tr("Kopyala","Copy")}</button>
    ${bundle.persisted ? `<button type="button" data-delete-run="${h(m.run_id)}">${tr("Sil","Delete")}</button>` : ""}</nav>
    <div id="report-panel"></div>`;
  const panel = document.querySelector("#report-panel");
  if (tab === "report") panel.innerHTML = renderReport(bundle);
  else if (tab === "sources" && typeof renderSources === "function") renderSources(bundle, panel);
  else if (tab === "evidence" && typeof renderEvidence === "function") renderEvidence(bundle, panel);
  else if (tab === "process" && typeof renderProcess === "function") renderProcess(bundle, panel);
  else if (typeof renderExtraTab === "function") renderExtraTab(tab, bundle, panel);
}

async function copyText(value) {
  try {
    await navigator.clipboard.writeText(value);
    announce(tr("Panoya kopyalandı.","Copied to clipboard."));
  } catch { announce(tr("Panoya erişilemedi.","Clipboard access unavailable.")); }
}

function launchChild(question, model = false, same = false, extraOptions = {}) {
  const bundle = state.run;
  const m = bundle.metadata;
  const mode = model ? "live" : m.mode;
  const options = mode === "live" && m.research_mode ? {research_mode:m.research_mode, ...extraOptions} : {...extraOptions};
  void startResearch({
    question:question.slice(0,2000), mode, depth:same?m.depth:"standard",
    language:m.language, parent_run_id:bundle.persisted?m.run_id:null, require_model:model,
    llm_provider:m.llm_provider || state.draft.llm_provider, options,
  });
}

document.addEventListener("click", async event => {
  const follow = event.target.closest("[data-follow]");
  const rerun = event.target.closest("[data-rerun]");
  const copy = event.target.closest("[data-copy]");
  if (follow) launchChild(follow.dataset.follow);
  if (rerun) launchChild(state.run.metadata.question, rerun.dataset.rerun==="model", true);
  if (copy?.dataset.copy === "apa") {
    const items = state.run.report.bibliography || [];
    void copyText(items.map(b=>`${b.author || b.publisher || b.short_label || b.display_label}. (${b.published_date?.slice(0,4) || tr("t.y.","n.d.")}). ${b.clean_title || b.display_label}.${b.url?" "+b.url:""}`).join("\n"));
  }
  if (copy?.dataset.copy === "report") {
    try {
      const result = await fetch("/api/runs/" + encodeURIComponent(state.run.metadata.run_id) + "/export/md");
      if (!result.ok) throw new Error();
      await copyText(await result.text());
    } catch { announce(tr("Rapor kopyalanamadı.","Could not copy the report.")); }
  }
});
document.addEventListener("submit", event => {
  if (event.target.id !== "follow-question") return;
  event.preventDefault();
  launchChild(new FormData(event.target).get("question").trim());
});

document.addEventListener("input", event => {
  if (event.target.id === "history-search") {
    state.filter = event.target.value;
    state.historyPage = 1;
    renderHistory();
  }
  if (event.target.id === "question") {
    state.draft.question = event.target.value;
    state.preset = null;
    updateQuestion();
  }
});

document.addEventListener("click", event => {
  const button = event.target.closest("[data-history-page]");
  if (!button || button.disabled) return;
  state.historyPage = Number(button.dataset.historyPage);
  renderHistory();
  document.querySelector(`[data-history-page="${state.historyPage}"]`)?.focus();
});

document.addEventListener("change", event => {
  const form = event.target.closest("#research");
  if (!form) return;
  const input = event.target;
  if (input.name === "review_plan") { state.draft.review_plan = input.checked; return; }
  if (input.name === "research_mode") {
    (state.draft.options ||= {}).research_mode = input.value;
    renderHome();
    return;
  }
  if (["agents","document_ids"].includes(input.name)) {
    state.advancedOpen = true;
    (state.draft.options ||= {})[input.name] = [...form.querySelectorAll(`[name="${input.name}"]:checked`)].map(x => x.value);
    return;
  }
  if (["mode","depth","language","llm_provider"].includes(input.name)) {
    state.draft[input.name] = input.value;
    if (input.name === "language") {
      document.documentElement.lang = input.value;
      const preset = state.config?.presets.find(p => p.key === state.preset);
      if (preset) state.draft.question = preset["question_" + input.value];
      renderSidebar();
      renderHome();
      document.querySelector('[name="language"]').focus();
    } else void estimate();
  } else {
    state.advancedOpen = true;
    const options = state.draft.options ||= {};
    options[input.name] = ["excluded_domains","included_dois","excluded_urls"].includes(input.name)
      ? input.value.split(/[\s,]+/).filter(Boolean)
      : ["year_from","year_to"].includes(input.name) ? (input.value ? Number(input.value) : null) : input.value || null;
  }
});

document.addEventListener("click", event => {
  if (event.target.closest("[data-toggle-theme]")) {
    const next = currentTheme() === "dark" ? "light" : "dark";
    applyTheme(next, true);
    announce(next === "dark" ? tr("Koyu tema etkin.", "Dark theme enabled.") : tr("Açık tema etkin.", "Light theme enabled."));
    return;
  }
  const toggleConnections = event.target.closest("[data-toggle-connections]");
  if (toggleConnections) {
    state.connectionsOpen = !state.connectionsOpen;
    toggleConnections.setAttribute("aria-expanded", String(state.connectionsOpen));
    const summary = document.querySelector("#connection-summary");
    if (summary) summary.hidden = !state.connectionsOpen;
    return;
  }
  if (event.target.closest("#skip-link")) {
    event.preventDefault();
    main.focus();
  }
  const preset = state.config?.presets.find(p => p.key === event.target.closest("[data-preset]")?.dataset.preset);
  if (!preset) return;
  state.preset = preset.key;
  state.draft.question = preset["question_" + state.draft.language];
  state.draft.mode = "demo";
  renderHome();
  document.querySelector("#question").focus();
});

const agents = [
  ["planner","Planlayıcı","Planner"], ["researcher","Araştırmacı","Researcher"],
  ["analyst","Analist","Analyst"], ["verifier","Denetçi","Verifier"],
  ["reporter","Raportör","Reporter"], ["quality_gate","Kalite denetimi","Quality gate"],
];
const eventStatus = (status) => ({
  start: tr("Çalışıyor","Running"), finish: tr("Tamamlandı","Complete"), error: tr("Hata","Error"),
  decision: tr("Karar","Decision"), info: tr("Bilgi","Information"),
}[status] || tr("Bekliyor","Pending"));
const reasons = {
  blocked_domain:["Engellenen alan adı","Blocked domain"], out_of_date_range:["Tarih aralığı dışında","Outside date range"],
  social_context_only:["Yalnızca sosyal bağlam","Social context only"], personal_reviews:["Kişisel yorum","Personal review"],
  off_topic:["Konu dışı","Off topic"], off_topic_profile_or_guide:["İlgisiz profil veya rehber","Unrelated profile or guide"],
  inaccessible:["Erişilemedi","Inaccessible"], duplicate:["Kopya","Duplicate"], accepted:["Kabul edildi","Accepted"],
  metadata_only:["Yalnızca üst veri (özet/metin yok)","Metadata only (no abstract/text)"], user_excluded:["Kullanıcı hariç tuttu","Excluded by user"],
};
const reasonLabel = key => reasons[key] ? tr(...reasons[key]) : key;
let clockTimer;
function showProgress(job) {
  const events = job.events || [];
  const active = ["running", "stopping"].includes(job.status);
  const heading = active ? tr("Araştırılıyor…","Researching…")
    : job.status === "failed" ? tr("Araştırma tamamlanamadı","Research did not finish")
    : tr("Araştırma durduruldu","Research stopped");
  document.title = heading + " · " + name();
  const modelCalls = Math.max(0, ...events.map(item => item.model_calls || 0));
  const searches = Math.max(0, ...events.filter(e => e.summary?.startsWith("search:")).map(e => Number(e.summary.slice(7))));
  const focusedStop = document.activeElement?.matches("[data-stop]");
  main.innerHTML = `<h1>${heading}</h1><p>${h(job.question)}</p>
    ${job.reconnecting ? `<p role="status" class="warn alert">${tr("Bağlantı koptu. Yeniden bağlanılıyor…","Connection lost. Reconnecting…")}</p>` : ""}
    ${!active ? `<p class="warn alert" role="status">${h(job.message || tr("Araştırma durduruldu.", "Research stopped."))} <a href="#/">${tr("Tekrar dene","Try again")}</a></p>` : ""}
    <div class="card row between"><span>${tr("Model çağrıları","Model calls")}: ${modelCalls} · ${tr("Arama","Searches")}: ${searches} · <span id="elapsed"></span></span>
    ${active && job.run_id ? `<button data-stop="${h(job.run_id)}" ${job.status === "stopping" ? "disabled" : ""}>${job.status === "stopping" ? tr("Durduruluyor…","Stopping…") : tr("Durdur","Stop")}</button>` : ""}</div>
    <div class="split"><section class="card"><h2>${tr("Ajan adımları","Agent steps")}</h2>
    <ol>${agents.map(([key,t,e]) => {
      const step = events.filter(x => x.node_name === key && x.status !== "info").at(-1);
      // Durdurulan koşumda yarıda kalan adım "Çalışıyor" olarak kalmasın
      const label = !active && step?.status === "start" ? tr("Yarıda kaldı","Interrupted") : eventStatus(step?.status);
      return `<li><strong>${tr(t,e)}</strong> ${tag(label, step?.status === "error" ? "bad" : step?.status === "finish" ? "good" : "")}
      ${step ? `<p><small>${h(step.message)} · ${step.duration_ms} ms ${step.summary ? " · " + h(step.summary) : ""}</small></p>` : ""}</li>`;
    }).join("")}</ol></section>
    <section class="card"><h2>${tr("Canlı günlük","Live log")}</h2><ol class="activity" aria-label="${tr("Araştırma olayları","Research events")}">
    ${events.slice(-40).reverse().map(e => `<li>${h(e.node_label)} · ${h(e.message)} ${e.summary ? " · " + h(reasonLabel(e.summary)) : ""}</li>`).join("")}</ol></section></div>`;
  if (focusedStop) main.querySelector("[data-stop]")?.focus({preventScroll:true});
  clearInterval(clockTimer);
  const started = job.started || state.started || Date.now();
  const tick = () => {
    const el = document.querySelector("#elapsed");
    if (!el) return clearInterval(clockTimer);
    el.textContent = Math.floor((Date.now() - started)/1000) + " s";
  };
  tick();
  if (active) clockTimer = setInterval(tick, 1000);
}

function pollRun(id, revision) {
  setTimeout(async () => {
    if (revision !== state.revision || state.streaming === id) return;
    try {
      const bundle = await api("/api/runs/" + encodeURIComponent(id));
      if (revision !== state.revision) return;
      if (bundle.job) {
        showProgress(bundle.job);
        if (["running", "stopping"].includes(bundle.job.status)) pollRun(id, revision);
      } else {
        state.run = bundle;
        showRun(bundle, route().split("/")[3] || "report");
        void refreshRuns();
      }
    } catch (error) {
      if (revision !== state.revision) return;
      announce(tr("Bağlantı bekleniyor.", "Waiting for connection."));
      if (state.pollDeadline > Date.now()) pollRun(id, revision);
      else showError(error);
    }
  }, 1200);
}

function pollBackgroundRun(id, job) {
  setTimeout(async () => {
    if (state.activeResearch !== job) return;
    try {
      const bundle = await api("/api/runs/" + encodeURIComponent(id));
      if (state.activeResearch !== job) return;
      if (bundle.job) {
        job.status = bundle.job.status;
        job.events = bundle.job.events || job.events;
        job.message = bundle.job.message;
        if (viewedRunTab(id) !== null) showProgress(bundle.job);
        renderBackgroundResearch();
        if (["running", "stopping"].includes(job.status)) pollBackgroundRun(id, job);
      } else {
        job.status = "completed";
        state.run = bundle;
        const tab = viewedRunTab(id);
        if (tab !== null) showRun(bundle, tab);
        renderBackgroundResearch();
        void refreshRuns();
      }
    } catch (error) {
      if (state.activeResearch !== job) return;
      if (state.pollDeadline > Date.now()) pollBackgroundRun(id, job);
      else {
        job.status = "failed";
        job.message = error.message;
        renderBackgroundResearch();
      }
    }
  }, 1200);
}

async function startResearch(draft) {
  if (state.launching) return;
  state.launching = true;
  state.started = Date.now();
  const launchRoute = route();
  const launchRevision = state.revision;
  const job = {question: draft.question, status:"running", events:[]};
  state.activeResearch = job;
  renderBackgroundResearch();
  let done = false;
  showProgress(job);
  main.focus({preventScroll:true});
  try {
    const response = await fetch("/api/research/stream", {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(draft),
    });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(typeof error.detail === "string" ? error.detail : tr("Seçenekleri ve alanları kontrol edin.","Check the options and fields."));
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    while (!done) {
      const update = await reader.read();
      if (update.done) break;
      buffer += update.value;
      const frames = buffer.split("\n\n");
      buffer = frames.pop();
      for (const frame of frames) {
        if (!frame.startsWith("data:")) continue;
        const event = JSON.parse(frame.slice(5));
        if (event.type === "started") {
          job.run_id = event.run_id;
          state.streaming = event.run_id;
          if (route() === launchRoute && state.revision === launchRevision) {
            history.pushState(null, "", runLink(event.run_id));
            state.route = route();
          }
          renderBackgroundResearch();
        } else if (event.type === "event") {
          job.events.push(event);
        } else if (event.type === "complete") {
          done = true;
          job.status = "completed";
          state.run = event.data;
          const tab = viewedRunTab(job.run_id);
          if (tab !== null) showRun(event.data, tab);
          renderBackgroundResearch();
          void refreshRuns();
        } else if (event.type === "cancelled" || event.type === "error") {
          done = true;
          job.status = event.type === "error" ? "failed" : "cancelled";
          job.message = event.message;
          if (viewedRunTab(job.run_id) !== null) showProgress(job);
          renderBackgroundResearch();
        }
      }
      if (!done && job.run_id && viewedRunTab(job.run_id) !== null) showProgress(job);
    }
    if (!done) throw new Error(tr("Akış tamamlanmadan kapandı.", "The stream ended early."));
    await reader.cancel().catch(() => {});
  } catch (error) {
    if (job.run_id) {
      if (viewedRunTab(job.run_id) !== null) showProgress({...job, reconnecting:true});
      state.pollDeadline = Date.now() + 360000;
      pollBackgroundRun(job.run_id, job);
    } else if (!job.run_id) {
      job.status = "failed";
      job.message = error.message;
      renderBackgroundResearch();
      if (route() === launchRoute && state.revision === launchRevision) {
        renderHome();
        const alert = document.querySelector("#form-error");
        alert.hidden = false;
        alert.textContent = error.message;
        document.querySelector("#question")?.focus();
      }
    }
  } finally {
    state.streaming = null;
    state.launching = false;
  }
}

document.addEventListener("submit", event => {
  if (event.target.id !== "research") return;
  event.preventDefault();
  const count = Array.from(state.draft.question.trim().replace(/\s+/g," ")).length;
  if (count < 10 || count > 2000) {
    const alert = document.querySelector("#form-error");
    alert.hidden = false;
    alert.textContent = tr("Soru 10–2000 karakter olmalıdır.", "The question must be 10–2,000 characters.");
    document.querySelector("#question").focus();
    return;
  }
  const {review_plan, ...draft} = state.draft;
  const payload = {...draft, preset_key:state.draft.mode === "demo" ? state.preset : null};
  if (review_plan && typeof openPlanReview === "function") return void openPlanReview(payload);
  void startResearch(payload);
});

document.addEventListener("click", async event => {
  const stop = event.target.closest("[data-stop]");
  if (!stop) return;
  stop.disabled = true;
  try {
    await api("/api/runs/" + encodeURIComponent(stop.dataset.stop) + "/cancel", {method:"POST"});
    announce(tr("Durdurma istendi.", "Stop requested."));
  } catch (error) { announce(error.message); stop.disabled = false; }
});

window.addEventListener("hashchange", navigate);
async function init() {
  try {
    state.config = await api("/api/config");
    state.draft.mode = state.config.default_mode || "demo";
    state.draft.language = state.config.default_language || "tr";
    state.draft.depth = state.config.default_depth || "standard";
    state.draft.llm_provider = state.config.active_llm_provider || "evren";
  } catch (error) { announce(error.message); }
  renderSidebar();
  await navigate();
  void refreshRuns();
}

void init();

const sourceMethods = {
  search_snippet:["Arama özeti","Search snippet"], full_text:["Tam metin","Full text"],
  primary_record:["Birincil kayıt","Primary record"], inaccessible:["Erişilemedi","Inaccessible"],
};
const sourceTypes = {
  official_institution:["Resmî kurum","Official institution"], academic_peer_reviewed:["Akademik","Academic"],
  encyclopedia:["Ansiklopedi","Encyclopedia"], research_org_report:["Araştırma kuruluşu","Research organization"],
  corporate_primary_data:["Kurumsal veri","Corporate primary data"], trusted_secondary_analysis:["İkincil analiz","Secondary analysis"],
  news_blog_opinion:["Haber veya görüş","News or opinion"], video_social_media:["Video veya sosyal medya","Video or social media"],
};
const sourceType = source => sourceTypes[source.source_type] ? tr(...sourceTypes[source.source_type]) : source.source_type_label;
const usageType = source => source.exclusion_reason ? "excluded" : source.linked_claim_ids?.length ? "evidence" : "context";
const useLabels = {evidence:["Kanıt","Evidence"], context:["Yalnızca bağlam","Context only"], excluded:["Elendi","Excluded"]};

function renderSources(bundle, panel) {
  const types = [...new Set(bundle.sources.map(s=>s.source_type))];
  const selected = new URLSearchParams(route().split("?")[1]).get("source");
  panel.innerHTML = `<div class="card"><h2>${tr("Kaynaklar","Sources")}</h2>
    <form id="source-filters" class="row">
    ${select("usage",tr("Kullanım","Use"),[["",tr("Tümü","All")],...Object.entries(useLabels).map(([key,label])=>[key,tr(...label)])],"")}
    ${select("type",tr("Tür","Type"),[["",tr("Tümü","All")],...types.map(type=>[type,sourceType(bundle.sources.find(s=>s.source_type===type))])],"")}
    ${select("order",tr("Sırala","Sort"),[["id",tr("Kaynak no","Source ID")],["relevance_score",tr("İlgililik","Relevance")],["credibility_score",tr("Güven","Credibility")]],"id")}
    </form>${bundle.persisted ? `<div class="row"><button type="button" data-exclude-rerun>${tr("Seçilen kaynakları hariç tutarak yeniden çalıştır","Rerun excluding selected sources")}</button>
    <small>${tr("İlk sütundaki kutularla kaynak seçin.","Select sources with the checkboxes in the first column.")}</small></div>` : ""}</div>
    <div class="split source-layout"><section class="card table-wrap" id="source-table"></section><section class="card" id="source-detail"></section></div>`;
  const filters = panel.querySelector("#source-filters");
  filters.addEventListener("change", ()=>fillSourceRows(bundle));
  fillSourceRows(bundle);
  showSource(bundle, bundle.sources.find(s=>s.source_id===selected) || bundle.sources[0]);
}

function meter(value, label) {
  const percent = Math.round(Math.min(1,Math.max(0,Number(value) || 0))*100);
  return `<meter min="0" max="100" value="${percent}" aria-label="${h(label)}"></meter> <small>${percent}%</small>`;
}

function fillSourceRows(bundle) {
  const form = new FormData(document.querySelector("#source-filters"));
  const usage = form.get("usage"), type = form.get("type"), order = form.get("order");
  const rows = bundle.sources.filter(s=>(!usage || usageType(s)===usage) && (!type || s.source_type===type));
  rows.sort((a,b)=>order==="id"? a.source_id.localeCompare(b.source_id,undefined,{numeric:true}) : b[order]-a[order]);
  document.querySelector("#source-table").innerHTML = rows.length ? `<table><thead><tr>
    ${[
      ["No","ID"],["Başlık ve alan adı","Title and domain"],["Tür","Type"],["Erişim","Access"],
      ["İlgililik","Relevance"],["Güven","Credibility"],["Kullanım","Use"],
    ].map(([t,e])=>`<th scope="col">${tr(t,e)}</th>`).join("")}</tr></thead><tbody>
    ${rows.map(s => {
      const use = usageType(s);
      const label = use==="evidence" ? s.linked_claim_ids.length + " " + tr("iddiada kanıt","claims linked") :
        use==="excluded"?tr(...useLabels[use])+": "+reasonLabel(s.exclusion_reason):tr(...useLabels[use]);
      const method = sourceMethods[s.retrieval_method];
      const pick = /^https?:\/\//.test(s.url || "") ? `<input type="checkbox" data-exclude-url value="${h(s.url)}" aria-label="${h(tr("Hariç tut: ","Exclude: ")+s.display_label)}"> ` : "";
      return `<tr><td>${pick}${h(s.source_id)}</td><td><button type="button" data-source="${h(s.source_id)}">${h(s.display_label)}</button><small>${h(s.domain)}</small></td>
        <td>${h(sourceType(s))}</td><td>${h(method ? tr(...method):s.retrieval_method)}</td>
        <td>${meter(s.relevance_score,tr("İlgililik","Relevance"))}</td>
        <td>${meter(s.credibility_score,tr("Güven","Credibility"))}</td><td>${tag(label,use==="excluded"?"bad":use==="evidence"?"good":"warn")}</td></tr>`;
    }).join("")}</tbody></table>` : empty("Eşleşen kaynak yok.","No matching sources.");
}

function highlightExcerpts(text, quotes) {
  const ranges = [];
  for (const quote of quotes) {
    const index = text.indexOf(quote);
    if (quote && index >= 0) ranges.push([index,index+quote.length]);
  }
  let start = 0, result = "";
  for (const [a,b] of ranges.sort((x,y)=>x[0]-y[0] || y[1]-x[1])) {
    if (a < start) continue;
    result += h(text.slice(start,a)) + "<mark>" + h(text.slice(a,b)) + "</mark>";
    start = b;
  }
  return result+h(text.slice(start));
}

function showSource(bundle, source, focus = false) {
  const pane = document.querySelector("#source-detail");
  if (!pane) return;
  if (!source) {
    pane.innerHTML = empty("Kayıtlı kaynak yok.","No sources recorded.");
    return;
  }
  const quotes = bundle.provenance.flatMap(claim=>claim.evidence_items.filter(e=>e.source_id===source.source_id).map(e=>e.quote));
  const details = [
    [tr("Yayıncı","Publisher"),source.publisher],[tr("Yayın tarihi","Publication date"),source.published_date],
    [tr("Erişim zamanı","Retrieved"),source.retrieved_at ? new Date(source.retrieved_at).toLocaleString(locale()) : null],
    [tr("Arama sorguları","Search queries"),source.queries?.join(" · ")],
    [tr("İlgililik kararı","Relevance assessment"),source.relevance_assessment],
    [tr("Güven değerlendirmesi","Credibility assessment"), sourceType(source) +
      (source.published_date ? tr(" · yayın tarihi kayıtlı"," · publication date recorded") : tr(" · yayın tarihi bilinmiyor"," · publication date unknown"))],
  ];
  pane.innerHTML = `<h2 tabindex="-1">${h(source.display_label)}</h2><dl>
    ${details.map(([label,value])=>`<dt><strong>${label}</strong></dt><dd>${h(value || "—")}</dd>`).join("")}</dl>
    <div class="row">
    ${source.url ? `<a class="button" href="${h(source.url)}" target="_blank" rel="noopener noreferrer">${tr("Kaynağı aç","Open source")}</a>` : ""}
    ${source.linked_claim_ids?.length ? `<a class="button" href="${runLink(bundle.metadata.run_id,"evidence")}?source=${encodeURIComponent(source.source_id)}">${tr("Bağlı iddialar","Linked claims")}</a>` : ""}
    </div><h3>${tr("Saklı metin","Stored text")}</h3>
    <blockquote class="stored-text">${highlightExcerpts(source.stored_text || "",quotes) || h(tr("Metin yok.","No text."))}</blockquote>`;
  if (focus) pane.querySelector("h2").focus();
}

document.addEventListener("click", event => {
  const target = event.target.closest("[data-source]");
  if (!target) return;
  const bundle = state.run;
  const source = bundle.sources.find(s=>s.source_id===target.dataset.source);
  history.replaceState(null,"",runLink(bundle.metadata.run_id,"sources")+"?source="+encodeURIComponent(source.source_id));
  showSource(bundle, source, true);
});

const decisions = {
  supported:["Destekleniyor","Supported"], contradicted:["Çürütüldü","Contradicted"],
  insufficient:["Kanıt yetersiz","Insufficient evidence"], conflicting:["Çelişkili","Conflicting"],
  irrelevant:["İlgisiz","Irrelevant"],
};
const roles = {supporting:["Destekleyen","Supporting"], contradicting:["Karşıt","Contradicting"],
  conflicting:["Çelişen","Conflicting"], context:["Bağlam","Context"]};
const verdict = key => decisions[key] ? tr(...decisions[key]) : tr("Karar yok","No verdict");
function renderEvidence(bundle, panel) {
  const params = new URLSearchParams(route().split("?")[1]);
  const source = params.get("source");
  const items = bundle.provenance.filter(claim => !source || claim.evidence_items.some(e=>e.source_id===source));
  panel.innerHTML = `<div class="split evidence-layout">
    <section class="card"><h2>${tr("İddialar","Claims")}</h2>
    ${source ? `<p>${h(source)} · <a href="${runLink(bundle.metadata.run_id,"evidence")}">${tr("Kaynak filtresini temizle","Clear source filter")}</a></p>` : ""}
    <form id="claim-filters"><label>${tr("İddia ara","Search claims")}<input type="search" name="query"></label>
      ${select("decision",tr("Karar","Verdict"),[["",tr("Tümü","All")],...Object.keys(decisions).map(key=>[key,verdict(key)])],"")}</form>
    <div id="claim-list" class="claim-list"></div></section>
    <section class="card" id="claim-detail"></section></div>`;
  const filters = panel.querySelector("#claim-filters");
  function fill() {
    const fields = new FormData(filters);
    const query = fields.get("query").trim().toLocaleLowerCase(locale());
    const filtered = items.filter(c=>(!fields.get("decision") || c.final_verdict===fields.get("decision")) &&
      c.statement.toLocaleLowerCase(locale()).includes(query));
    document.querySelector("#claim-list").innerHTML = filtered.map(c=>`<button type="button" data-claim="${h(c.claim_id)}">
      ${h(c.claim_id)} · ${h(c.statement)}<br>${tag(verdict(c.final_verdict),statusKind(c.final_verdict))}</button>`,
    ).join("") || empty("Eşleşen iddia yok.","No matching claims.");
    showClaim(bundle, filtered.find(c=>c.claim_id===params.get("claim")) || filtered[0]);
  }
  filters.addEventListener("input", fill);
  filters.addEventListener("submit", event=>event.preventDefault());
  fill();
}

function showClaim(bundle, claim, moveFocus = false) {
  const pane = document.querySelector("#claim-detail");
  if (!pane) return;
  if (!claim) {
    pane.innerHTML = empty("İncelenecek iddia yok.","No claim to inspect.");
    return;
  }
  const notes = [...new Set([...(claim.round1_guardrail_notes || []), ...(claim.guardrail_notes || [])])];
  const checks = [
    ["Birebir alıntı","Verbatim quote",/birebir|verbatim|exact|alıntı.*eşleş/i],
    ["Kesme sınırı","Truncation boundary",/kesil|kesme|truncat/i],
    ["Konu uyumu","Topical relevance",/ilgisi|ilgisiz|konu|topic|dönem|period/i],
    ["Kopya kaynak","Duplicate source",/kopya|duplicate|bağımsız|independent/i],
    ["Tahmin ifadesi","Speculation",/tahmin|öngörü|projection|speculat/i],
    ["Dipnot sayısı","Footnote number",/dipnot|footnote|time.?stamp/i],
  ];
  pane.innerHTML = `<h2 tabindex="-1">${h(claim.claim_id)} · ${h(claim.statement)}</h2><p class="muted">${h(claim.sub_question)}</p>
    <ol class="timeline"><li><strong>${tr("İlk alıntı","Initial excerpt")}</strong> ${citation(bundle,claim.initial_source_id)}
    <blockquote>${h(claim.initial_quote)}</blockquote></li>
    <li><strong>${tr("1. tur kararı","Round 1 verdict")}</strong> ${h(claim.round1_verdict_label || "—")}<p>${h(claim.round1_rationale)}</p></li>
    <li><strong>${tr("Takip sorgusu","Follow-up query")}</strong><p>${h(claim.followup_query || "—")}</p></li>
    <li><strong>${tr("Son karar","Final verdict")}</strong> ${tag(verdict(claim.final_verdict),statusKind(claim.final_verdict))}<p>${h(claim.final_rationale)}</p>
    ${claim.evidence_items.map(e=>`<blockquote>${tag(roles[e.role]?tr(...roles[e.role]):e.role)} ${citation(bundle,e.source_id)}<br>${h(e.quote)}</blockquote>`).join("")}</li></ol>
    <h3>${tr("Programatik denetimler","Programmatic checks")}</h3>
    <ul class="checks">${checks.map(([t,e,regex])=>{
      const matching = notes.filter(note=>regex.test(note));
      return `<li><strong>${tr(t,e)}</strong> · ${matching.length ? tag(tr("Uyarı","Warning"),"warn") : h(tr("Uyarı kaydı yok","No warning recorded"))}
        ${matching.length ? `<ul>${matching.map(note=>`<li>${h(note)}</li>`).join("")}</ul>` : ""}</li>`;
    }).join("")}</ul>
    ${notes.length ? `<details><summary>${tr("Tüm denetim notları","All guardrail notes")}</summary><ul>${notes.map(note=>`<li>${h(note)}</li>`).join("")}</ul></details>` : ""}`;
  const buttons = document.querySelectorAll("[data-claim]");
  for (const button of buttons) button.setAttribute("aria-pressed",String(button.dataset.claim===claim.claim_id));
  if (moveFocus) pane.querySelector("h2").focus();
}

document.addEventListener("click", event => {
  const button = event.target.closest("[data-claim]");
  if (!button) return;
  const claim = state.run.provenance.find(c=>c.claim_id===button.dataset.claim);
  const params = new URLSearchParams(route().split("?")[1]);
  params.set("claim",claim.claim_id);
  history.replaceState(null,"",runLink(state.run.metadata.run_id,"evidence")+"?"+params);
  showClaim(state.run,claim,true);
});

function renderProcess(bundle, panel) {
  const m = bundle.metadata;
  const stats = [
    [tr("Süre","Duration"), ((m.duration_ms || 0)/1000).toFixed(2)+" s"],
    [tr("Model çağrısı","Model calls"),m.model_calls],
    [tr("Arama","Searches"),m.search_calls],
    ["Token", (m.total_tokens ?? "—") + " · " + ({
      provider:tr("Ölçülen","Measured"),estimated:tr("Tahmini","Estimated"),mixed:tr("Karma","Mixed"),
    }[m.token_measurement_type] || tr("Ölçülmedi","Unmeasured"))],
    [tr("Tahmini maliyet","Estimated cost"),money(m.estimated_cost_usd)],
    [tr("Motor","Engine"),engineName(m.llm_engine)],
  ];
  const quality = bundle.report?.quality_breakdown || {};
  const caps = {coverage_points:35,finding_points:30,trusted_source_points:20,source_integrity_points:10,engine_points:5};
  const bars = Object.entries(caps).filter(([key])=>key in quality).map(([key,max])=>
    `<li>${tr(...qualityLabels[key])} · ${meter(quality[key]/max,tr(...qualityLabels[key]))} <strong>${quality[key]}/${max}</strong></li>`).join("");
  const initial = bundle.events.find(e=>e.node_name==="quality_gate" && e.status==="decision");
  const durations = agents.map(([key,t,e])=>[tr(t,e),bundle.events.filter(x=>x.node_name===key && (x.status==="finish" || x.status==="error"))
    .reduce((sum,x)=>sum+x.duration_ms,0)]);
  const rows = bundle.search_rounds.map(sr=>`<tr><td>${sr.round_no}</td><td>${h(sr.query)}</td>
    <td>${h(sr.trigger_reason || (sr.round_no===1 ? tr("İlk kaynak taraması","Initial source search") : "—"))}</td>
    <td>${sr.result_count}</td><td>${sr.accepted_count ?? "—"}</td><td>${h(sr.error_message || "—")}</td></tr>`).join("");
  const actions = `<div class="row"><button type="button" data-rerun="same">${tr("Yeniden çalıştır","Rerun")}</button>
    ${bundle.persisted ? `<a class="button" href="/api/runs/${encodeURIComponent(m.run_id)}/export/json">${tr("Ham JSON indir","Download raw JSON")}</a>` :
    `<button type="button" disabled>${tr("Ham JSON indir","Download raw JSON")}</button>`}</div>`;
  panel.innerHTML = `<div class="grid">${stats.map(([label,value])=>`<div class="card"><small>${label}</small><div><strong>${h(value)}</strong></div></div>`).join("")}</div>`+
    // Puanlı kalemler çubuklarda gösterildi; altta yalnızca ham ölçümler kalsın
    card(tr("Kalite kalemleri","Quality components"), `<ul>${bars}</ul>${qualityList(Object.fromEntries(Object.entries(quality).filter(([key]) => !(key in caps))))}
      ${initial ? `<p class="warn alert">${tr("İlk denetim","First quality check")} · ${h(initial.summary || initial.message)}</p>` : ""}`)+
    (typeof agentSummaryCard === "function" ? agentSummaryCard(bundle) : "")+
    card(tr("Ajan süreleri","Agent durations"), `<dl class="quality-detail">${durations.map(([label,duration])=>`<div><dt>${label}</dt><dd>${duration} ms</dd></div>`).join("")}</dl>`)+
    card(tr("Arama turları","Search rounds"), rows ? `<div class="table-wrap"><table><thead><tr>
    ${[["Tur","Round"],["Sorgu","Query"],["Amaç","Purpose"],["Sonuç","Results"],["Kabul","Accepted"],["Hata","Error"]].map(([t,e])=>`<th>${tr(t,e)}</th>`).join("")}
    </tr></thead><tbody>${rows}</tbody></table></div>` : empty("Arama kaydı yok.","No searches recorded."))+actions;
}

function renderSettings(settings, catalog = {models: []}, localCatalog = {models: []}) {
  const needsTerms = settings.llm_health?.error_type === "terms_required"
    || /şartlar|terms/i.test(String(catalog.error || ""));
  const autoLabel = catalog.auto ? tr(`Otomatik (${catalog.auto})`, `Automatic (${catalog.auto})`) : tr("Otomatik", "Automatic");
  const modelIds = [...new Set([...(catalog.models || []), settings.llm_model].filter(Boolean))];
  const models = [["", autoLabel], ...modelIds.map(m => [m, m])];
  const localAutoLabel = localCatalog.auto ? tr(`Otomatik (${localCatalog.auto})`, `Automatic (${localCatalog.auto})`) : tr("Otomatik", "Automatic");
  const localModelIds = [...new Set([...(localCatalog.models || []), settings.local_llm_model].filter(Boolean))];
  const localModels = [["", localAutoLabel], ...localModelIds.map(m => [m, m])];
  const catalogNote = catalog.error === "missing_key"
    ? tr("Model listesini görmek için EVREN API anahtarını kaydet.", "Save the EVREN API key to load the model list.")
    : catalog.error ? tr("EVREN model listesi alınamadı: ", "Could not load EVREN models: ") + catalog.error
      : tr(`EVREN'de ${modelIds.length} model bulundu.`, `${modelIds.length} EVREN models found.`);
  const localNote = localCatalog.error
    ? tr("Yerel LLM sunucusuna ulaşılamadı: ", "Could not reach local LLM runtime: ") + localCatalog.error
    : tr(`Yerel sunucuda ${localModelIds.length} model bulundu.`, `${localModelIds.length} local models found.`);
  const health = (service,label,masked) => `<div><h3>${label}</h3>
    <p id="health-${service}" role="status">${h(settings[service+"_health"]?.message || (settings[service+"_health"]?.status === "ok" ?
    tr("Bağlı","Connected") : masked ? tr("Test edilmedi","Untested") : tr("Anahtar eksik","Key missing")))}</p>
    <label>${tr("Yeni API anahtarı","New API key")}
    <input type="password" name="${service==="llm"?"evren":"tavily"}_api_key" autocomplete="new-password" placeholder="${h(masked || "")}"></label>
    <button type="button" data-health="${service}">${tr("Bağlantıyı test et","Test connection")}</button>
    ${service === "llm" && needsTerms ? `<div id="evren-terms" class="terms"><p class="warn alert">${tr(
      "EVREN'i kullanmadan önce kullanım şartlarını okuyup onaylaman gerekiyor.",
      "You must read and accept the EVREN terms of use before using it.")}</p>
      <button type="button" data-terms-load>${tr("Kullanım şartlarını oku","Read the terms of use")}</button></div>` : ""}</div>`;
  const number = (key,t,e,min,max,step=1) => `<label>${tr(t,e)}
    <input type="number" name="${key}" value="${h(settings[key])}" min="${min}" max="${max}" step="${step}" required></label>`;
  main.innerHTML = `<h1>${tr("Ayarlar","Settings")}</h1><form id="settings-form">
    ${card(tr("Bağlantılar","Connections"),`<div class="grid">${health("llm","EVREN",settings.evren_key_mask)}
    ${health("search","Tavily",settings.tavily_key_mask)}</div>
    <div class="row">${select("llm_provider",tr("Varsayılan LLM sağlayıcısı","Default LLM provider"),[["evren",tr("EVREN (Uzak API)","EVREN (Remote API)")],["local_llm",tr("Okul LLM (OpenAI uyumlu)","School LLM (OpenAI compatible)")]],settings.llm_provider || "evren")}
    ${select("llm_model",tr("EVREN modeli","EVREN model"),models,settings.llm_model || "")}
    ${select("fallback_policy",tr("Yedek motor politikası","Fallback policy"),[["stop",tr("Durdur","Stop")],["continue",tr("Devam et ve uyar","Continue and warn")]],settings.fallback_policy)}</div>
    <small>${h(catalogNote)} ${tr("Sunucu","Server")}: ${h(settings.evren_base_url || "")}</small>
    <hr><h3>${tr("Okul LLM (OpenAI uyumlu API)","School LLM (OpenAI compatible API)")}</h3>
    <p id="health-local_llm" role="status">${h(settings.local_llm_health?.message || (settings.local_llm_health?.status === "ok" ? tr("Bağlı","Connected") + (settings.local_llm_health?.model ? ` (${settings.local_llm_health.model})` : "") : tr("Test edilmedi","Untested")))}</p>
    <div class="grid">
    <label>${tr("Yerel uç nokta (OpenAI uyumlu)","Local endpoint (OpenAI-compatible)")}<input name="local_llm_base_url" value="${h(settings.local_llm_base_url || "http://127.0.0.1:11434/v1")}"></label>
    ${select("local_llm_model",tr("Yerel model","Local model"),localModels,settings.local_llm_model || "")}
    </div>
    <div class="row"><button type="button" data-health="local_llm">${tr("Yerel bağlantıyı test et","Test local connection")}</button>
    <small>${h(localNote)}</small></div>
    <div class="card"><label>${tr("Bağımsız yerel LLM çıkarım testi","Independent Local LLM inference test")}
    <input id="local-llm-prompt" value="${h(tr("Birebir alıntı doğrulaması halüsinasyonu nasıl azaltır? İki cümlede açıkla.","Briefly explain in two sentences how verbatim quote verification reduces LLM hallucination."))}"></label>
    <button type="button" data-local-llm-test>${tr("Bağımsız çıkarım testi çalıştır","Run independent inference test")}</button>
    <div id="local-llm-test-result" role="status"></div></div>`)}
    ${card(tr("Akademik kaynaklar ve belge arama (RAG)","Academic sources and document search (RAG)"),`<div class="grid">
    <div><p>${tr("Etkin akademik API'ler","Enabled academic APIs")}: <strong>${h((settings.academic_sources || []).join(", "))}</strong></p>
    <label>${tr("Semantic Scholar API anahtarı (isteğe bağlı)","Semantic Scholar API key (optional)")}
    <input type="password" name="semantic_scholar_api_key" autocomplete="new-password" placeholder="${h(settings.semantic_scholar_key_mask || "")}"></label>
    <small>${tr("Anahtarsız istekler Semantic Scholar tarafından sıkça 429 (oran sınırı) ile reddedilir; arXiv ve Crossref anahtarsız çalışır.","Keyless requests are often rejected by Semantic Scholar with 429 (rate limit); arXiv and Crossref work without a key.")}</small></div>
    <div><p>${tr("Yerel gömme modeli","Local embedding model")}: <strong>${h(settings.embedding_model || "—")}</strong></p>
    <p>${tr("PDF boyut sınırı","PDF size limit")}: <strong>${h(settings.max_upload_mb)} MB</strong></p>
    <p>${tr("Eşzamanlılık","Concurrency")}: ${tr("arama","search")} ${h(settings.concurrency?.search)} · EVREN ${h(settings.concurrency?.evren)} · ${tr("Yerel LLM","Local LLM")} ${h(settings.concurrency?.local_llm)}</p>
    <small>${tr("Gömme modeli yerel Ollama sunucusunda yoksa sözcüksel (lexical) yedek gömme kullanılır ve bu durum belge kaydında belirtilir.","If the embedding model is unavailable on the local Ollama server, a lexical fallback embedding is used and recorded on the document.")}</small></div></div>`)}
    ${card(tr("Araştırma bütçesi","Research budget"),`<div class="grid">
    ${number("max_model_calls","Model çağrısı","Model calls",1,30)}
    ${number("max_search_calls_fast","Hızlı arama sınırı","Fast search limit",1,20)}
    ${number("max_search_calls_standard","Standart arama sınırı","Standard search limit",1,20)}
    ${number("total_run_timeout_sec","Toplam süre (sn)","Total time (s)",5,1800)}
    ${number("max_results_per_query","Sorgu başına sonuç","Results per query",1,20)}
    ${number("max_cost_usd","Maliyet tavanı (USD)","Cost limit (USD)",0,100,.0001)}</div>
    <small>${tr("Maliyet tavanı 0 ise sınırsızdır. EVREN için yayımlanmış bir token tarifesi olmadığından maliyet ölçülmez ve tavan yalnızca tarifesi bilinen modellerde uygulanır.","A cost limit of 0 means unlimited. EVREN has no published token tariff, so cost is not measured and the limit only applies to models with a known tariff.")}</small>`)}
    ${card(tr("Alan adları","Domains"),`<div class="grid">
    <label>${tr("Öncelikli alanlar","Preferred domains")}<input name="preferred_domains" value="${h(settings.preferred_domains.join(", "))}"></label>
    <label>${tr("Engellenen alanlar","Blocked domains")}<input name="excluded_domains" value="${h(settings.excluded_domains.join(", "))}"></label>
    </div><small>${tr("Alan adlarını virgülle ayır.","Separate domain names with commas.")}</small>`)}
    ${card(tr("Varsayılanlar","Defaults"),`<div class="row">
    ${select("default_mode",tr("Mod","Mode"),[["auto",tr("Otomatik","Automatic")],["demo","Demo"],["live",tr("Canlı","Live")]],settings.default_mode)}
    ${select("default_depth",tr("Derinlik","Depth"),[["fast",tr("Hızlı","Fast")],["standard",tr("Standart","Standard")]],settings.default_depth)}
    ${select("default_language",tr("Dil","Language"),[["tr","Türkçe"],["en","English"]],settings.default_language)}</div>`)}
    <p role="status" id="settings-notice"></p><button type="submit" class="primary">${tr("Ayarları kaydet","Save settings")}</button>
    </form>${card(tr("Veri yönetimi","Data management"),`<p>${tr("Veritabanı boyutu","Database size")} ·
    ${new Intl.NumberFormat(locale()).format(settings.database_bytes)} B</p>
    <div class="row"><a class="button" href="/api/history/export.zip">${tr("Geçmişi ZIP indir","Download history ZIP")}</a>
    <button type="button" data-delete-all>${tr("Tüm geçmişi sil","Delete all history")}</button></div>`)}`;
}

document.addEventListener("click", async event => {
  const load = event.target.closest("[data-terms-load]");
  if (!load) return;
  const box = document.querySelector("#evren-terms");
  load.disabled = true;
  try {
    const terms = await api("/api/llm/terms");
    box.innerHTML = `<div class="terms-text" tabindex="0" role="region" aria-label="${tr("EVREN kullanım şartları","EVREN terms of use")}">
      <pre>${h(terms.content)}</pre></div>
      <label class="check"><input type="checkbox" id="terms-confirm">
      ${tr(`Okudum ve EVREN kullanım şartlarını (sürüm ${terms.version}) kabul ediyorum.`,
           `I have read and accept the EVREN terms of use (version ${terms.version}).`)}</label>
      <button type="button" class="primary" data-terms-accept="${h(terms.version)}" disabled>${tr("Şartları kabul et","Accept terms")}</button>
      <p role="status" id="terms-status"></p>`;
  } catch (error) {
    box.insertAdjacentHTML("beforeend", `<p class="bad alert">${h(error.message)}</p>`);
    load.disabled = false;
  }
});

document.addEventListener("change", event => {
  if (event.target.id !== "terms-confirm") return;
  const accept = document.querySelector("[data-terms-accept]");
  if (accept) accept.disabled = !event.target.checked;
});

document.addEventListener("click", async event => {
  const accept = event.target.closest("[data-terms-accept]");
  if (!accept) return;
  const confirmed = document.querySelector("#terms-confirm")?.checked === true;
  const status = document.querySelector("#terms-status");
  if (!confirmed) return;
  accept.disabled = true;
  status.textContent = tr("Onay gönderiliyor…","Sending acceptance…");
  try {
    await api("/api/llm/terms/accept", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({version: Number(accept.dataset.termsAccept), confirmed: true})});
    state.config.llm_health = await api("/api/health/llm?refresh=1");
    renderConnections();
    await navigate();
  } catch (error) {
    status.textContent = error.message;
    accept.disabled = false;
  }
});

document.addEventListener("submit", async event => {
  if (event.target.id !== "settings-form") return;
  event.preventDefault();
  const form = event.target;
  const data = Object.fromEntries(new FormData(form).entries());
  for (const input of form.querySelectorAll('[type="number"]')) data[input.name] = Number(data[input.name]);
  for (const key of ["preferred_domains","excluded_domains"]) data[key] = data[key].split(/[\s,]+/).filter(Boolean);
  const button = form.querySelector('[type="submit"]');
  button.disabled = true;
  try {
    const saved = await api("/api/settings", {method:"PUT", headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
    state.config = await api("/api/config");
    state.draft.language = saved.default_language;
    state.draft.mode = state.config.default_mode;
    state.draft.depth = saved.default_depth;
    renderSidebar();
    await navigate();
    const notice = document.querySelector("#settings-notice");
    if (notice) notice.textContent = tr("Ayarlar kaydedildi.","Settings saved.");
  } catch (error) {
    const notice = document.querySelector("#settings-notice");
    if (notice) notice.textContent = error.message;
  } finally { button.disabled = false; }
});

document.addEventListener("click", async event => {
  const check = event.target.closest("[data-health]");
  if (!check) return;
  const service = check.dataset.health;
  const target = document.querySelector("#health-" + service);
  check.disabled = true;
  target.textContent = tr("Test ediliyor…","Testing…");
  try {
    const endpoint = service === "local_llm" ? "/api/health/local-llm?refresh=1" : "/api/health/" + service + "?refresh=1";
    const response = await api(endpoint);
    target.textContent = response.status==="ok" ? tr("Bağlantı başarılı.","Connection succeeded.") + (response.model ? ` (${response.model})` : "") :
      response.message || tr("Bağlantı başarısız.","Connection failed.");
    state.config[service+"_health"] = response;
    renderConnections();
  } catch (error) { target.textContent = error.message; }
  finally { check.disabled = false; }
});

document.addEventListener("click", async event => {
  const btn = event.target.closest("[data-local-llm-test]");
  if (!btn) return;
  const out = document.querySelector("#local-llm-test-result");
  const prompt = document.querySelector("#local-llm-prompt")?.value?.trim() || "";
  btn.disabled = true;
  out.innerHTML = `<p>${tr("Yerel LLM çıkarım testi çalıştırılıyor…","Running Local LLM inference test…")}</p>`;
  try {
    const res = await api("/api/llm/local/test", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({prompt}),
    });
    out.innerHTML = `<p class="good alert"><strong>${h(res.model)}</strong> · ${h(res.endpoint)} · ${h(res.elapsed_ms)} ms</p><p>${h(res.response)}</p>`;
  } catch (error) {
    out.innerHTML = `<p class="bad alert">${h(error.message)}</p>`;
  } finally {
    btn.disabled = false;
  }
});

function confirmAction(title, detail) {
  const dialog = document.querySelector("#confirmation");
  return new Promise(resolve => {
    dialog.innerHTML = `<form method="dialog"><h2 id="confirm-title">${h(title)}</h2>
      <p id="confirm-detail">${h(detail)}</p><div class="row">
      <button value="cancel" autofocus>${tr("Vazgeç","Cancel")}</button>
      <button value="delete" class="bad">${tr("Sil","Delete")}</button></div></form>`;
    dialog.setAttribute("aria-labelledby","confirm-title");
    dialog.setAttribute("aria-describedby","confirm-detail");
    dialog.returnValue = "cancel";
    const previous = document.activeElement;
    dialog.addEventListener("close", () => {
      previous?.focus();
      resolve(dialog.returnValue === "delete");
    }, {once:true});
    dialog.showModal();
  });
}

document.addEventListener("click", async event => {
  const all = event.target.closest("[data-delete-all]");
  const single = event.target.closest("[data-delete-run]");
  const save = event.target.closest("[data-retry-save]");
  if (save) {
    const id = state.run.metadata.run_id;
    save.disabled = true;
    try {
      const result = await api("/api/runs/"+encodeURIComponent(id)+"/retry-save",{method:"POST"});
      if (route().startsWith("/run/"+id)) showRun(result);
      if (result.persisted) {
        announce(tr("Rapor kaydedildi.","Report saved."));
        void refreshRuns();
      }
    } catch (error) { announce(error.message); save.disabled = false; }
    return;
  }
  if (!all && !single) return;
  const confirmed = await confirmAction(
    all ? tr("Tüm geçmiş silinsin mi?","Delete all history?") : tr("Araştırma silinsin mi?","Delete this research?"),
    tr("Silinen rapor ve kanıt kayıtları geri alınamaz.","Deleted reports and evidence cannot be restored."),
  );
  if (!confirmed) return;
  try {
    await api(all ? "/api/runs" : "/api/runs/"+encodeURIComponent(single.dataset.deleteRun), {method:"DELETE"});
    await refreshRuns();
    announce(tr("Silindi.","Deleted."));
    if (single) location.hash = "#/";
    else await navigate();
  } catch (error) {
    const message = document.createElement("p");
    message.className = "bad alert";
    message.setAttribute("role","alert");
    message.textContent = error.message;
    main.prepend(message);
  }
});
