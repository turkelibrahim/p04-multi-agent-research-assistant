from collections import Counter

from p04_research.models import (
    ClaimRecord,
    EvidenceChunk,
    EvidenceRole,
    SourceRecord,
    SubQuestion,
    VerdictEvidenceItem,
    VerdictStatus,
    VerificationRecord,
)
from p04_research.providers.live_extractive import (
    ExtractiveLiveLLMProvider,
    _build_academic_synthesis,
    _extract_verbatim_sentences,
)
from p04_research.workflow.finding_groups import consolidate_local_findings, same_finding


def source(i: int, language: str = "tr") -> SourceRecord:
    url = f"https://source{i}.example.org/anitkabir"
    return SourceRecord(source_id=f"S{i}", url=url, normalized_url=url, title="Anıtkabir",
                        publisher="Örnek", retrieved_at="2026-11-30", language=language)


def test_merges_former_name_across_languages_and_keeps_independent_sources():
    variants = [
        ("As there was an observation station, the name of Anıttepe was formerly Rasattepe.", "en"),
        ("Anıttepe'nin eski adı Rasattepe idi.", "tr"),
        ("Anittepe’s (Monument Hill) name was Rasattepe.", "en"),
    ]
    claims = {}
    verifications = []
    sources = {}
    for i, (text, lang) in enumerate(variants, 1):
        s = source(i, lang)
        sources[s.source_id] = s
        claim = ClaimRecord(claim_id=f"C{i}", sq_id="SQ1", statement=text, initial_source_id=s.source_id,
                            initial_chunk_id=f"E{i}", initial_quote=text, initial_quote_language=lang)
        claims[claim.claim_id] = claim
        verifications.append(VerificationRecord(
            claim_id=claim.claim_id, round_no=1, verdict=VerdictStatus.SUPPORTED, rationale="Test",
            evidence_items=[VerdictEvidenceItem(source_id=s.source_id, chunk_id=f"E{i}",
                                                quote=text, role=EvidenceRole.SUPPORTING)],
        ))
    unique, updated = consolidate_local_findings(claims, verifications, sources, "tr")
    assert [v.claim_id for v in unique] == ["C2"]
    assert {e.source_id for e in updated["C2"].evidence_items} == {"S1", "S2", "S3"}
    assert unique[0].independent_support_count == 3
    text, _ = _build_academic_synthesis("Anıtkabir hakkında bilgi ver", "tr", [], list(claims.values()),
                                        unique, list(sources.values()), supported_only=True)
    assert text.count("Rasattepe") == 1
    assert "İngilizce kaynak" not in text
    assert not same_finding("Yapım 1944 yılında başladı.", "Yapım 1946 yılında başladı.")
    assert not same_finding("Rasattepe eskiden Anıttepe olarak biliniyordu.", variants[1][0])


def test_prefers_turkish_and_marks_remaining_foreign_text_as_a_quote():
    sources = [source(1, "en"), source(2)]
    sentences = [
        "The complex has a ceremonial plaza and a hall with reliefs along its entrance.",
        "Anıtkabir, Mustafa Kemal Atatürk'ün Ankara'da bulunan anıt mezarıdır.",
    ]
    chunks = [EvidenceChunk(chunk_id=f"E{i}", source_id=f"S{i}", round_no=1,
                            excerpt_text=text, char_count=len(text)) for i, text in enumerate(sentences, 1)]
    ext = ExtractiveLiveLLMProvider()
    result, _ = ext.extract_claims("Anıtkabir hakkında bilgi ver", "tr", 1, [], sources, chunks, [])
    assert [claim.initial_quote_language for claim in result.claims][:2] == ["tr", "en"]
    claims = [
        ClaimRecord(**claim.model_dump(), round_created=1) for claim in result.claims
    ]
    outcomes = [VerificationRecord(
        claim_id=claim.claim_id, round_no=1, verdict=VerdictStatus.SUPPORTED, rationale="Test",
        evidence_items=[VerdictEvidenceItem(source_id=claim.initial_source_id, chunk_id=claim.initial_chunk_id,
                                            quote=claim.initial_quote, role=EvidenceRole.SUPPORTING)],
    ) for claim in claims]
    summary, _ = _build_academic_synthesis("Anıtkabir hakkında bilgi ver", "tr", [], claims, outcomes, sources,
                                           supported_only=True)
    assert summary.startswith("Anıtkabir,")
    assert "İngilizce kaynak: «The complex" in summary


def test_assigns_features_and_caps_location_while_another_scope_is_empty():
    questions = [
        SubQuestion(sq_id="SQ1", order_index=1, text="Anıtkabir nerede yer alır?", scope_note="Konum"),
        SubQuestion(sq_id="SQ2", order_index=2, text="Anıtkabir'in temel özellikleri nelerdir?", scope_note="Temel özellikler"),
        SubQuestion(sq_id="SQ3", order_index=3, text="Anıtkabir'in nakli ne zaman yapıldı?", scope_note="Açılış ve nakil"),
    ]
    items = [
        "Anıtkabir, Ankara'nın Çankaya ilçesinde bulunan bir yapı kompleksidir.",
        "Anıttepe'nin eski adı Rasattepe idi ve çevresinde geniş bir alan bulunurdu.",
        "Rasattepe, Ankara'nın merkezinde yer alan bir tepedir.",
        "Anıttepe, Çankaya ilçesinin en bilinen yükseltilerinden biridir.",
        "Tören Meydanı, Aslanlı Yol ve Şeref Holü, Anıtkabir'in başlıca bölümleri arasında yer alır.",
    ]
    sources = [source(i) for i in range(1, len(items) + 1)]
    chunks = [EvidenceChunk(chunk_id=f"E{i}", source_id=f"S{i}", round_no=1,
                            excerpt_text=text, char_count=len(text)) for i, text in enumerate(items, 1)]
    result, _ = ExtractiveLiveLLMProvider().extract_claims(
        "Anıtkabir hakkında bilgi ver tam detaylı", "tr", 1, questions, sources, chunks, [],
    )
    counts = Counter(claim.sq_id for claim in result.claims)
    assert counts["SQ1"] <= 3
    assert any(claim.sq_id == "SQ2" and "Şeref Holü" in claim.initial_quote for claim in result.claims)


def test_strips_joined_source_heading_without_changing_quote():
    text = "Anıtkabir'in Yerinin Seçimi Rasattepe (Anıttepe) Anıttepe'nin eski adı Rasattepe idi."
    assert _extract_verbatim_sentences(text) == ["Anıttepe'nin eski adı Rasattepe idi."]
