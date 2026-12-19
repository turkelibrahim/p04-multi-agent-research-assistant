"""Rapor öğelerini, doğrulanmış bulgular veya açık araştırma boşluklarıyla sınırlar."""

import re
from datetime import date

from p04_research.models import (
    LimitationItem,
    ReporterSynthesisOutput,
    ReportFindingItem,
    SourcedFact,
    SubQuestion,
    SubQuestionStatus,
    TimelineEntry,
)
from p04_research.verification_rules import (
    _content_tokens,
    _fold_tr_ascii,
    normalize_whitespace_nfc,
)

_YEAR = re.compile(r"\b(?:1[5-9]|20)\d{2}\b")
_CAPITAL = re.compile(r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,}\b")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_ENTITY = re.compile(r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]+(?:[ -](?:ve |and )?[A-ZÇĞİÖŞÜ][a-zçğıöşü]+)+\b")
_MONTHS = (
    ("Ocak", "January"), ("Şubat", "February"), ("Mart", "March"), ("Nisan", "April"),
    ("Mayıs", "May"), ("Haziran", "June"), ("Temmuz", "July"), ("Ağustos", "August"),
    ("Eylül", "September"), ("Ekim", "October"), ("Kasım", "November"), ("Aralık", "December"),
)
_MONTH_NUMBER = {_fold_tr_ascii(label): i for i, labels in enumerate(_MONTHS, 1) for label in labels}
_DATE = re.compile(r"\b(?:(\d{1,2})\s+([a-z]+)\s+((?:1[5-9]|20)\d{2})|((?:1[5-9]|20)\d{2})-(\d{2})-(\d{2}))\b")
_EVENT_PATTERNS = [
    (r"temel(?:i|inin)? (?:at|atıl)|groundbreak|foundation", "Temel atma", "Groundbreaking"),
    (r"nakl|defned|transfer|reinter", "Naaşın nakli", "Transfer of remains"),
    (r"insa|yapim|construct|built", "İnşaat", "Construction"),
    (r"acilis|acild|inaugurat|open", "Açılış", "Opening"),
    (r"dogdu|born", "Doğum", "Birth"),
    (r"kurul|founded", "Kuruluş", "Founding"),
]


def _dates(text: str) -> list[tuple[int, int, int]]:
    dates = []
    for day, month, year, iso_year, iso_month, iso_day in _DATE.findall(_fold_tr_ascii(text)):
        if not iso_year and month not in _MONTH_NUMBER:
            continue
        parts = (int(iso_year), int(iso_month), int(iso_day)) if iso_year else (
            int(year), _MONTH_NUMBER[month], int(day),
        )
        try:
            date(*parts)
        except ValueError:
            continue
        dates.append(parts)
    return dates


def _select(items, key, limit):
    selected = {}
    for item in items:
        selected.setdefault(key(item), item)
    return list(selected.values())[:limit]


def report_items(
    sentences: list[ReportFindingItem], language: str, proposal: ReporterSynthesisOutput | None,
    *, question: str = "", sub_questions: list[SubQuestion] | None = None,
    limitations: list[LimitationItem] | None = None,
):
    """Serbest metin yerine kısa, kaynakla ilişkisi denetlenmiş öğeler üretir."""
    facts, timeline, questions, topics = [], [], [], []
    supported = [f for f in sentences if f.citation_ids]
    en = language == "en"
    topic_terms = _content_tokens(question)
    relevant = topic_terms | set().union(*(_content_tokens(f.statement) for f in supported))

    def supports(text: str, source_ids: list[str], date_text: str = "") -> bool:
        value = normalize_whitespace_nfc(text)
        folded = _fold_tr_ascii(value)
        if not value or not source_ids:
            return False
        for f in supported:
            if not set(source_ids) <= set(f.citation_ids):
                continue
            excerpt = " ".join([f.statement, *(q.quote for q in f.quotes if q.source_id in source_ids)])
            evidence = _fold_tr_ascii(excerpt)
            dates = _dates(date_text)
            if dates and not set(dates) <= set(_dates(excerpt)):
                continue
            if date_text and not dates and not set(_YEAR.findall(date_text)) <= set(_YEAR.findall(excerpt)):
                continue
            if not set(_NUMBER.findall(folded)) <= set(_NUMBER.findall(evidence)):
                continue
            if any(_fold_tr_ascii(name) not in evidence for name in _ENTITY.findall(value)):
                continue
            for capital in _CAPITAL.finditer(value):
                if capital.start() == 0 and value[capital.end():].lstrip()[:1].islower():
                    continue
                if not (_content_tokens(capital[0]) & _content_tokens(excerpt)):
                    break
            else:
                capital = None
            if capital is not None:
                continue
            terms = _content_tokens(value)
            exact = folded.strip(".") in evidence
            overlap = len(terms & _content_tokens(excerpt))
            if exact or (terms and overlap >= max(1, (len(terms) + 1) // 2)):
                return True
        return False

    def good_question(value: str) -> bool:
        folded = _fold_tr_ascii(value.strip())
        return (
            folded.endswith("?") and 10 <= len(value) <= 180 and "." not in folded[:-1]
            and not re.search(
                r"bilindigi uzere|as we know|given that|(?:olduguna|oldurulmesine|yapildigina) gore|"
                r"neden (?:yikildi|olduruldu|sahteydi)|why (?:was .* destroyed|did .* lie)",
                folded,
            )
            and bool(_content_tokens(value) & relevant)
        )

    if proposal:
        facts.extend(item for item in proposal.key_facts
                     if len(item.label) <= 48 and len(item.value) <= 90 and supports(item.value, item.source_ids))
        timeline.extend(item for item in proposal.timeline
                        if len(item.event) <= 90 and (_dates(item.date) or _YEAR.fullmatch(item.date.strip()))
                        and supports(item.event, item.source_ids, item.date))
        questions.extend(item.model_copy(update={"source_ids": []}) for item in proposal.follow_up_questions
                         if good_question(item.value))
        topics.extend(item.model_copy(update={"source_ids": []}) for item in proposal.related_topics
                      if len(item.value.split()) <= 6 and len(item.value) <= 65
                      and not re.search(r"[.!?;:]", item.value) and bool(_content_tokens(item.value) & relevant))

    def add_fact(label: str, value: str, ids: list[str]):
        if value and len(value) <= 90:
            facts.append(SourcedFact(label=label, value=value, source_ids=ids))

    for finding in supported:
        text = finding.statement.strip()
        folded = _fold_tr_ascii(text)
        ids = finding.citation_ids
        names = _ENTITY.findall(text)
        years = list(dict.fromkeys(_YEAR.findall(text)))
        dates = _dates(text)
        for pattern, turkish, english in _EVENT_PATTERNS:
            if not re.search(_fold_tr_ascii(pattern), folded):
                continue
            if dates:
                for year, month, day in dates:
                    month_label = _MONTHS[month - 1][int(en)]
                    date_label = f"{day} {month_label} {year}"
                    timeline.append(TimelineEntry(date=date_label, event=english if en else turkish, source_ids=ids))
                    if turkish == "Naaşın nakli":
                        add_fact("Transfer date" if en else "Nakil tarihi", date_label, ids)
            elif years and turkish in {"İnşaat", "Kuruluş", "Açılış"}:
                year = min(years)
                timeline.append(TimelineEntry(date=year, event=english if en else turkish, source_ids=ids))
            break
        if len(years) >= 2 and re.search(r"insa|yapim|construct|built", folded):
            add_fact("Construction years" if en else "Yapım yılları", f"{min(years)}–{max(years)}", ids)
        if (
            names
            and re.search(r"\bmimar(?:i|lar[ıi]?)?\b|\barchitects?\b|\bdesigned\s+by\b", folded)
            and not re.search(r"\bmimarlik\b|\bfakulte|\bfaculty\b", folded)
        ):
            add_fact("Architects" if en else "Mimarlar", ", ".join(re.split(r" ve | and ", names[0])), ids)
        locations = list(dict.fromkeys(re.findall(
            r"\b([A-ZÇĞİÖŞÜ][\wçğıöşü]+)(?=(?:['’](?:da|de|ta|te|nın|nin|nun|nün)|"
            r"\s+(?:ilinde|ilinin|ilçesinde|ilçesindeki|bölgesinde|Tepesi|Hill)))", text,
        )))
        if locations and re.search(r"located|yer|bulun|bolgesi|ilce|insa", folded):
            add_fact("Location" if en else "Konum", ", ".join(locations), ids)
        if re.search(r"bolum|sections|baslica", folded) and names:
            add_fact("Main sections" if en else "Başlıca bölümler", ", ".join(names[:3]), ids)
        measurement = re.search(r"(?:%\s*\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*(?:%|dakika|minutes?|metre|meters?|kişi|visits?))", text, re.I)
        if measurement:
            label = ("Duration" if en else "Süre") if re.search(r"dakika|minute", measurement[0], re.I) else ("Measured value" if en else "Ölçülen değer")
            add_fact(label, measurement[0].strip(), ids)
        for entity in names:
            if 2 <= len(entity.split()) <= 5 and _content_tokens(entity) - topic_terms:
                topics.append(SourcedFact(label="Topic" if en else "Konu", value=entity, source_ids=[]))

    for sq in sub_questions or []:
        if sq.status in (SubQuestionStatus.UNANSWERED, SubQuestionStatus.PARTIALLY_ANSWERED) and good_question(sq.text):
            questions.append(SourcedFact(label="Question" if en else "Soru", value=sq.text))
    for limit in limitations or []:
        gap = (limit.missing_info or "").strip()
        if good_question(gap):
            questions.append(SourcedFact(label="Question" if en else "Soru", value=gap))

    def date_key(item):
        found = _dates(item.date)
        if found:
            return found[0]
        year = _YEAR.search(item.date)
        return (int(year[0]), 0, 0) if year else (0, 0, 0)

    timeline.sort(key=date_key)
    return {
        "key_facts": _select(facts, lambda item: _fold_tr_ascii(item.label), 8),
        "timeline": _select(timeline, date_key, 12),
        "follow_up_questions": _select(questions, lambda item: _fold_tr_ascii(item.value), 4),
        "related_topics": _select(topics, lambda item: _fold_tr_ascii(item.value), 5),
    }
