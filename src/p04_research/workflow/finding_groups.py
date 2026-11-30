"""Yerel motorda aynı olgunun bağımsız kanıtlarını bir araya getirir."""

import re

from p04_research.models import (
    ClaimRecord,
    EvidenceRole,
    SourceRecord,
    VerdictStatus,
    VerificationRecord,
)
from p04_research.verification_rules import (
    _content_tokens,
    _fold_tr_ascii,
    get_independent_source_ids,
)

_FORMER_NAME = re.compile(
    r"(?P<subject>[A-ZÇĞİÖŞÜ][\w]+)(?:['’]n[ıiuü]n)?(?:[’']s)?\s+(?:eski adı|old name|former name)\s+"
    r"(?:was\s+)?[“\"]?(?P<name>[A-ZÇĞİÖŞÜ][\w]+)"
    r"|(?P<english>[A-ZÇĞİÖŞÜ][\w]+)(?:\s+Hill)?\s+(?:was |is )?(?:formerly known as|was once known as)\s+"
    r"[“\"]?(?P<old>[A-ZÇĞİÖŞÜ][\w]+)"
    r"|(?P<possessive>[A-ZÇĞİÖŞÜ][\w]+)[’']s\s*(?:\([^)]*\)\s*)?name was\s+"
    r"[“\"]?(?P<previous>[A-ZÇĞİÖŞÜ][\w]+)"
    r"|(?:old name of|name of)\s+(?P<of>[A-ZÇĞİÖŞÜ][\w]+)\s+was\s+(?:formerly\s+)?[“\"]?(?P<former>[A-ZÇĞİÖŞÜ][\w]+)",
    re.I,
)
_NUMERIC = re.compile(r"\d+(?:[.,]\d+)?")
_NEGATIVE = re.compile(r"\b(?:not|never|degil|yok|olmadi|olmam\w*|yapilmadi|never)\b")


def _former_name(text: str) -> tuple[str, str] | None:
    match = _FORMER_NAME.search(text)
    if not match:
        return None
    return tuple(_fold_tr_ascii(part) for part in match.groups() if part)


def same_finding(first: str, second: str) -> bool:
    a, b = _fold_tr_ascii(first), _fold_tr_ascii(second)
    if a.rstrip(".!?") == b.rstrip(".!?"):
        return True
    if set(_NUMERIC.findall(a)) != set(_NUMERIC.findall(b)) or bool(_NEGATIVE.search(a)) != bool(_NEGATIVE.search(b)):
        return False
    aliases = _former_name(first)
    if aliases and aliases == _former_name(second):
        return True
    at, bt = _content_tokens(a), _content_tokens(b)
    return len(at & bt) >= 4 and len(at & bt) / len(at | bt) >= 0.78


def consolidate_local_findings(
    claims: dict[str, ClaimRecord], verifications: list[VerificationRecord],
    sources: dict[str, SourceRecord], language: str,
) -> tuple[list[VerificationRecord], dict[str, VerificationRecord]]:
    groups: list[list[VerificationRecord]] = []
    original = [v for v in verifications if v.verdict != VerdictStatus.SUPPORTED or v.claim_id not in claims]
    candidates = sorted(
        (v for v in verifications if v.verdict == VerdictStatus.SUPPORTED and v.claim_id in claims),
        key=lambda v: claims[v.claim_id].initial_quote_language != language,
    )
    for verdict in candidates:
        text = claims[verdict.claim_id].statement
        match = next((group for group in groups if all(
            same_finding(claims[item.claim_id].statement, text) for item in group
        )), None)
        if match is None:
            groups.append([verdict])
        else:
            match.append(verdict)

    merged = {}
    for group in groups:
        primary = group[0]
        evidence = {(item.source_id, item.chunk_id, item.quote, item.role): item
                    for record in group for item in record.evidence_items}
        ids = [item.source_id for item in evidence.values() if item.role == EvidenceRole.SUPPORTING]
        independent = len(get_independent_source_ids(ids, sources))
        merged[primary.claim_id] = primary.model_copy(update={
            "evidence_items": list(evidence.values()), "independent_support_count": independent,
            "single_source_warning": primary.single_source_warning if independent < 2 else None,
        })
    return [*merged.values(), *original], merged
