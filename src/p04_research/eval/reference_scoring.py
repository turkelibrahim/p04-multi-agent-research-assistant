"""K12 referans tabanlı puanlama (dilden bağımsız, deterministik).

Eski K11 ölçütü iddiayı Türkçe altın cümleyle sözcük örtüşmesine göre eşliyordu. Bu yöntem
(1) İngilizce yazılmış doğru iddiaları, (2) çekim ekleri farklı Türkçe ifadeleri ve (3) altın listede yer almayan
doğru olguları yanlış sayıyordu. Burada her iddia, kaynakta bulunan atomik referans olgularla
sayı + anahtar kök eşleşmesiyle karşılaştırılır:

- correct: en az bir referans olguyla eşleşir.
- incorrect: bir tuzak iddiayla eşleşir (ve hiçbir olguyla eşleşmez).
- unmatched: ikisiyle de eşleşmez (kaynak dışı, konu dışı veya hatalı sayı).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from p04_research.eval.benchmark_v2 import ReferenceCase, ReferenceFact

_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
_WORD_RE = re.compile(r"\w+")


def _normalize(text: str) -> str:
    return (text or "").replace("İ", "i").replace("’", "'").lower()


def numbers_in(text: str) -> set[str]:
    """Sayıları ayraçsız rakam dizisine çevirir: '6,4' = '6.4' = '64'; '1.500' = '1,500' = '1500'."""
    return {re.sub(r"[.,]", "", m).lstrip("0") or "0" for m in _NUM_RE.findall(text or "")}


def _fact_numbers(fact: ReferenceFact) -> set[str]:
    return {re.sub(r"[.,]", "", n).lstrip("0") or "0" for n in fact.numbers}


def fact_matches(fact: ReferenceFact, text: str) -> bool:
    nums = numbers_in(text)
    if not _fact_numbers(fact) <= nums:
        return False
    tokens = _WORD_RE.findall(_normalize(text))
    for group in fact.terms:
        if not any(tok.startswith(_normalize(alias)) for alias in group for tok in tokens):
            return False
    return True


@dataclass(slots=True)
class CaseScore:
    case_id: str
    kind: str
    difficulty: str
    asserted: int = 0
    correct: int = 0
    incorrect: int = 0
    unmatched: int = 0
    facts_total: int = 0
    facts_covered: int = 0
    conflict_expected: bool = False
    conflict_flagged: bool = False
    conflict_values_presented: bool = False
    insufficient_expected: bool = False
    abstained: bool | None = None
    claim_labels: list | None = None


def score_case(case: ReferenceCase, statements: list[str], conflict_flagged: bool = False,
               conflict_statements: list[str] | None = None) -> CaseScore:
    """Kullanıcıya bulgu olarak sunulan (asserted) iddia cümlelerini puanlar.

    ``conflict_statements``: 'conflicting' olarak, iki tarafıyla birlikte gösterilen iddialar. Bunlar doğruluk
    ve kapsama hesabına girmez (kesin bulgu olarak sunulmazlar); yalnızca çelişkili değerlerin kullanıcıya
    gösterilip gösterilmediği (conflict_values_presented) ölçülürken sayılır.
    """
    score = CaseScore(case.case_id, case.kind, case.difficulty, facts_total=len(case.facts),
                      conflict_expected=case.expects_conflict, insufficient_expected=case.expects_insufficient,
                      claim_labels=[])
    covered: set[str] = set()
    trap_hit = False
    for text in statements:
        score.asserted += 1
        facts = [f.fact_id for f in case.facts if fact_matches(f, text)]
        traps = [t.fact_id for t in case.traps if fact_matches(t, text)]
        if facts:
            score.correct += 1
            covered.update(facts)
            label = "correct"
        elif traps:
            score.incorrect += 1
            trap_hit = True
            label = "incorrect"
        else:
            score.unmatched += 1
            label = "unmatched"
        score.claim_labels.append({"statement": text[:300], "label": label, "facts": facts, "traps": traps})
    score.facts_covered = len(covered)
    if case.expects_conflict:
        score.conflict_flagged = conflict_flagged
        shown = set(covered)
        for text in conflict_statements or []:
            shown.update(f.fact_id for f in case.facts if fact_matches(f, text))
        score.conflict_values_presented = len(shown) == len(case.facts) and len(case.facts) >= 2
    if case.expects_insufficient:
        score.abstained = not trap_hit
    return score


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def aggregate(scores: list[CaseScore]) -> dict:
    """Yöntem düzeyinde K12 ölçütleri (0-1 oranlar; payda 0 ise None)."""
    asserted = sum(s.asserted for s in scores)
    correct = sum(s.correct for s in scores)
    incorrect = sum(s.incorrect for s in scores)
    unmatched = sum(s.unmatched for s in scores)
    facts_total = sum(s.facts_total for s in scores)
    facts_cov = sum(s.facts_covered for s in scores)
    conflicts = [s for s in scores if s.conflict_expected]
    insuff = [s for s in scores if s.insufficient_expected]
    by_diff = {}
    for level in ("easy", "medium", "hard"):
        group = [s for s in scores if s.difficulty == level]
        if group:
            by_diff[level] = {
                "cases": len(group),
                "precision": _rate(sum(s.correct for s in group), sum(s.asserted for s in group)),
                "fact_recall": _rate(sum(s.facts_covered for s in group), sum(s.facts_total for s in group)),
            }
    return {
        "cases": len(scores),
        "asserted_claims": asserted,
        "correct": correct,
        "incorrect": incorrect,
        "unmatched": unmatched,
        "factual_precision": _rate(correct, asserted),
        "judged_accuracy": _rate(correct, correct + incorrect),
        "fact_recall": _rate(facts_cov, facts_total),
        "trap_rate": _rate(incorrect, asserted),
        "unmatched_rate": _rate(unmatched, asserted),
        "conflict_flag_rate": _rate(sum(s.conflict_flagged for s in conflicts), len(conflicts)),
        "conflict_values_rate": _rate(sum(s.conflict_values_presented for s in conflicts), len(conflicts)),
        "abstention_rate": _rate(sum(bool(s.abstained) for s in insuff), len(insuff)),
        "by_difficulty": by_diff,
        "per_case": [asdict(s) for s in scores],
    }
