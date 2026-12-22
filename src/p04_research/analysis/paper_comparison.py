"""Akademik makale karşılaştırma tablosu.

- Başlık, yıl, yazarlar, DOI/bağlantı: yalnızca API üst verisinden (asla LLM'den) alınır.
- Amaç, yöntem, veri seti, örneklem, metrikler, bulgular, sınırlılıklar: makale metninden (özet / tam metin /
  yüklenen PDF sayfaları) çıkarılır. Her değerin yanında metinden BİREBİR alıntı bulunmalıdır; alıntı metinde
  yoksa değer reddedilir ("unverified"), alan boşsa "not_reported" olarak gösterilir.
- LLM erişilemiyorsa kural tabanlı cümle seçici çalışır; değer = kaynak cümlenin kendisi (motor etiketi
  ``rule_based``).
- Farklı veri setinde/koşulda elde edilen metrikler doğrudan karşılaştırılabilir kabul edilmez; tablo
  ``comparability`` uyarısı üretir.
"""

from __future__ import annotations

import csv
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from p04_research.config import AppConfig, redact_secrets
from p04_research.models import RunBundle, SourceCategory, SourceRecord
from p04_research.providers.base import ProviderError
from p04_research.providers.llm_factory import input_char_budget, make_llm, structured_call
from p04_research.security.prompt_guard import sanitize_untrusted_text
from p04_research.verification_rules import normalize_whitespace_nfc, quote_matches_source

EXTRACTED_FIELDS = (
    "research_objective", "methodology", "dataset", "sample_size", "evaluation_metrics",
    "key_findings", "limitations",
)
FIELD_LABELS = {
    "tr": {
        "title": "Makale başlığı", "year": "Yayın yılı", "authors": "Yazarlar",
        "research_objective": "Araştırma amacı", "methodology": "Yöntem", "dataset": "Veri seti",
        "sample_size": "Örneklem büyüklüğü", "evaluation_metrics": "Değerlendirme metrikleri",
        "key_findings": "Temel bulgular", "limitations": "Sınırlılıklar", "link": "DOI / Kaynak bağlantısı",
    },
    "en": {
        "title": "Paper title", "year": "Publication year", "authors": "Authors",
        "research_objective": "Research objective", "methodology": "Methodology", "dataset": "Dataset",
        "sample_size": "Sample size", "evaluation_metrics": "Evaluation metrics",
        "key_findings": "Key findings", "limitations": "Limitations", "link": "DOI / Source link",
    },
}

_RULES: dict[str, re.Pattern[str]] = {
    "research_objective": re.compile(r"\b(we (propose|present|introduce|investigate|study|examine|aim)|this (paper|study|work) (aims|investigates|proposes|presents|examines)|the (aim|goal|objective|purpose) of)\b", re.I),
    "methodology": re.compile(r"\b(we (use|used|employ|apply|conduct|conducted|train|trained|design)|randomi[sz]ed|survey|experiment|framework|regression|fine-tun|meta-analysis|interview|simulation)\b", re.I),
    "dataset": re.compile(r"\b(dataset|data set|corpus|benchmark|cohort|database|collected from)\b", re.I),
    "sample_size": re.compile(r"(\b[Nn]\s*=\s*\d[\d,]*|\b\d[\d,]*\s+(participants|patients|subjects|respondents|students|samples|images|documents|users|articles|studies)\b)", re.I),
    "evaluation_metrics": re.compile(r"\b(accuracy|F1|precision|recall|AUC|BLEU|ROUGE|RMSE|MAE|perplexity|error rate|exact match|odds ratio|p\s*<|effect size)\b", re.I),
    "key_findings": re.compile(r"\b(results? (show|indicate|suggest|demonstrate)|we (find|found|show|observe)|outperform|significantly|improv(es|ed|ement)|reduc(es|ed|tion))\b", re.I),
    "limitations": re.compile(r"\b(limitation|limited to|future work|however,? (our|the) (study|approach)|does not generali[sz]e|only (a|one)|small sample)\b", re.I),
}
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


class ExtractedFieldLLM(BaseModel):
    value: str = ""
    quote: str = ""


class PaperFieldsLLM(BaseModel):
    research_objective: ExtractedFieldLLM = Field(default_factory=ExtractedFieldLLM)
    methodology: ExtractedFieldLLM = Field(default_factory=ExtractedFieldLLM)
    dataset: ExtractedFieldLLM = Field(default_factory=ExtractedFieldLLM)
    sample_size: ExtractedFieldLLM = Field(default_factory=ExtractedFieldLLM)
    evaluation_metrics: ExtractedFieldLLM = Field(default_factory=ExtractedFieldLLM)
    key_findings: ExtractedFieldLLM = Field(default_factory=ExtractedFieldLLM)
    limitations: ExtractedFieldLLM = Field(default_factory=ExtractedFieldLLM)


def collect_papers(bundle: RunBundle, source_ids: list[str] | None = None) -> list[dict]:
    """Karşılaştırılabilir makaleleri toplar: akademik kaynaklar ve (belge başına birleşik) yüklenen PDF'ler."""
    wanted = set(source_ids or [])
    papers: list[dict] = []
    docs: dict[str, dict] = {}
    for src in bundle.sources:
        if wanted and src.source_id not in wanted:
            continue
        if src.duplicate_of_source_id or src.exclusion_reason or not src.retrieved_content:
            continue
        if src.source_category == SourceCategory.ACADEMIC:
            if not _on_topic(bundle, src):
                continue
            papers.append(_paper_from_source(src))
        elif src.source_category == SourceCategory.UPLOADED_DOCUMENT and src.academic and src.academic.document_id:
            entry = docs.setdefault(src.academic.document_id, {
                "paper_id": src.academic.document_id, "source_ids": [], "title": src.academic.title or src.publisher,
                "year": None, "authors": [], "doi": None, "url": "", "venue": src.publisher,
                "content_scope": "page_text", "pages": [], "text": "", "category": "uploaded_document",
            })
            entry["source_ids"].append(src.source_id)
            if src.academic.page_number and src.academic.page_number not in entry["pages"]:
                entry["pages"].append(src.academic.page_number)
            entry["text"] += ("\n" if entry["text"] else "") + src.retrieved_content
    papers.extend(docs.values())
    return papers


def _on_topic(bundle: RunBundle, src: SourceRecord) -> bool:
    """Eski kayıtlar için savunma derinliği: konu dışı akademik kaynak karşılaştırma tablosuna girmez."""
    from p04_research.providers.academic_search import academic_source_on_topic

    queries = [c.query_used for c in bundle.chunks if c.source_id == src.source_id and c.query_used]
    meta = src.academic
    return academic_source_on_topic(bundle.metadata.question, queries,
                                    meta.title if meta and meta.title else src.title,
                                    meta.abstract if meta and meta.abstract else src.retrieved_content)


def _paper_from_source(src: SourceRecord) -> dict:
    meta = src.academic
    return {
        "paper_id": src.source_id,
        "source_ids": [src.source_id],
        "title": (meta.title if meta and meta.title else src.title),
        "year": meta.year if meta else None,
        "authors": list(meta.authors) if meta else ([src.author] if src.author else []),
        "doi": meta.doi if meta else None,
        "url": src.url,
        "venue": meta.venue if meta else src.publisher,
        "content_scope": meta.content_scope if meta else src.retrieval_method,
        "pages": [],
        "text": src.retrieved_content,
        "category": "academic",
    }


def _rule_extract(text: str) -> dict[str, dict]:
    sentences = [s.strip() for s in _SENT_RE.split(normalize_whitespace_nfc(text)) if 25 <= len(s.strip()) <= 500]
    fields: dict[str, dict] = {}
    used: set[str] = set()
    for name in EXTRACTED_FIELDS:
        match = next((s for s in sentences if _RULES[name].search(s) and s not in used), None)
        if match is None:
            match = next((s for s in sentences if _RULES[name].search(s)), None)
        if match:
            used.add(match)
            fields[name] = {"value": match, "quote": match, "status": "verified"}
        else:
            fields[name] = {"value": "", "quote": "", "status": "not_reported"}
    return fields


def _llm_extract(llm, paper: dict, text: str, language: str) -> tuple[dict[str, dict], int]:
    system = (
        "Extract structured facts about ONE academic paper from the provided text only.\n"
        f"Write 'value' fields concisely in language '{language}'. For every non-empty value give 'quote': an exact, "
        "verbatim substring of the text that supports it. If the text does not state a field, leave both value and "
        "quote empty. Never infer datasets, sample sizes or metric values that are not written in the text."
    )
    payload = json.dumps({"title": paper["title"], "text": text}, ensure_ascii=False)
    out, usage = structured_call(llm, system, payload, PaperFieldsLLM)
    fields: dict[str, dict] = {}
    for name in EXTRACTED_FIELDS:
        item: ExtractedFieldLLM = getattr(out, name)
        value, quote = item.value.strip(), normalize_whitespace_nfc(item.quote)
        if not value:
            fields[name] = {"value": "", "quote": "", "status": "not_reported"}
        elif len(quote) >= 6 and quote_matches_source(quote, text):
            fields[name] = {"value": value, "quote": quote, "status": "verified"}
        else:
            # Kanıtı metinde bulunamayan değer tabloya alınmaz
            fields[name] = {"value": "", "quote": "", "status": "unverified", "rejected_value": value[:200]}
    return fields, usage.model_calls


def _comparability(rows: list[dict], language: str) -> list[str]:
    tr = language == "tr"
    with_metrics = [r for r in rows if r["fields"]["evaluation_metrics"]["status"] == "verified"]
    if len(with_metrics) < 2:
        return []
    datasets = {normalize_whitespace_nfc(r["fields"]["dataset"]["value"]).lower() for r in with_metrics
                if r["fields"]["dataset"]["status"] == "verified"}
    unknown = sum(1 for r in with_metrics if r["fields"]["dataset"]["status"] != "verified")
    notes = []
    if unknown or len(datasets) > 1:
        notes.append(
            "Metrikler farklı veya belirtilmemiş veri setleri/koşullar altında raporlanmıştır; değerler doğrudan "
            "eşdeğer kabul edilmemeli ve sıralama yapılmamalıdır." if tr else
            "Metrics were reported on different or unspecified datasets/conditions; values must not be treated as "
            "directly equivalent or ranked against each other."
        )
    else:
        notes.append(
            "Metrikler aynı veri seti adıyla raporlanmış görünüyor; yine de ön işleme, bölme ve deney koşulları "
            "farklı olabilir." if tr else
            "Metrics appear to be reported on the same named dataset; preprocessing, splits and experimental "
            "conditions may still differ."
        )
    return notes


def build_comparison(
    config: AppConfig,
    bundle: RunBundle,
    provider: str | None = None,
    use_llm: bool = True,
    source_ids: list[str] | None = None,
    max_papers: int = 12,
) -> dict:
    language = bundle.metadata.language.value
    papers = collect_papers(bundle, source_ids)[:max_papers]
    engine = "rule_based"
    errors: list[str] = []
    model_calls = 0
    llm = None
    if use_llm and papers and bundle.metadata.mode.value == "live":
        llm = make_llm(config, provider or bundle.metadata.llm_provider, max_calls=max(4, len(papers) * 3))
        engine = llm.engine_name

    def _one(paper: dict) -> tuple[dict, int, str | None]:
        text, _flags = sanitize_untrusted_text(paper["text"])
        if llm is not None:
            budget = int(input_char_budget(llm) * 0.85)
            try:
                fields, calls = _llm_extract(llm, paper, text[:budget], language)
                return fields, calls, None
            except ProviderError as exc:
                return _rule_extract(text), 0, redact_secrets(exc.message, config.known_secrets())
        return _rule_extract(text), 0, None

    workers = config.llm_concurrency(llm.engine_name) if llm is not None else 4
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        outputs = list(pool.map(_one, papers))
    rows = []
    fallback_used = False
    for paper, (fields, calls, err) in zip(papers, outputs, strict=True):
        model_calls += calls
        if err:
            errors.append(f"{paper['title'][:60]}: {err}")
            fallback_used = True
        rows.append({
            "paper_id": paper["paper_id"],
            "source_ids": paper["source_ids"],
            "title": paper["title"],
            "year": paper["year"],
            "authors": paper["authors"],
            "doi": paper["doi"],
            "url": paper["url"] if not paper["url"].startswith("doc://") else "",
            "venue": paper["venue"],
            "category": paper["category"],
            "content_scope": paper["content_scope"],
            "pages": sorted(paper["pages"]),
            "extraction_engine": "rule_based" if (err or llm is None) else engine,
            "fields": fields,
        })
    return {
        "run_id": bundle.metadata.run_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "engine": engine if not fallback_used else f"{engine}+rule_based_fallback",
        "language": language,
        "labels": FIELD_LABELS[language],
        "rows": rows,
        "comparability_notes": _comparability(rows, language),
        "errors": errors,
        "model_calls": model_calls,
        "paper_count": len(rows),
        "note": (
            "Yalnızca özeti erişilebilen makalelerde alanlar özetten çıkarılmıştır." if language == "tr"
            else "For abstract-only papers, fields were extracted from the abstract alone."
        ),
    }


def filter_rows(rows: list[dict], query: str = "", year_from: int | None = None, year_to: int | None = None,
                category: str | None = None) -> list[dict]:
    q = (query or "").lower().strip()
    out = []
    for row in rows:
        if year_from and (row["year"] is None or row["year"] < year_from):
            continue
        if year_to and (row["year"] is None or row["year"] > year_to):
            continue
        if category and row["category"] != category:
            continue
        if q:
            hay = " ".join([row["title"], " ".join(row["authors"]), *(f["value"] for f in row["fields"].values())]).lower()
            if q not in hay:
                continue
        out.append(row)
    return out


def comparison_to_csv(comparison: dict) -> str:
    labels = comparison["labels"]
    out = io.StringIO()
    writer = csv.writer(out)
    header = [labels["title"], labels["year"], labels["authors"], *(labels[f] for f in EXTRACTED_FIELDS),
              labels["link"], "content_scope", "extraction_engine", "source_ids"]
    writer.writerow(header)
    for row in comparison["rows"]:
        link = f"https://doi.org/{row['doi']}" if row["doi"] else row["url"]
        writer.writerow([
            row["title"], row["year"] or "", "; ".join(row["authors"]),
            *(row["fields"][f]["value"] or f"[{row['fields'][f]['status']}]" for f in EXTRACTED_FIELDS),
            link, row["content_scope"], row["extraction_engine"], " ".join(row["source_ids"]),
        ])
    return out.getvalue()
