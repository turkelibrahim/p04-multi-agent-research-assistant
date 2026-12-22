"""Rapor kalitesi düzeltmeleri (2026-12-21 canlı koşularında bulunan hatalar).

Her test, kullanıcının raporlarında görülen somut bir hatayı tekrar eder: konu dışı sorgular, soruyu iddiaya
yapıştıran analist, birebir alıntıyı reddeden denetçi, sahte çelişki, yabancı dilde gerekçe, İngilizce kalan
bulgular, kanıtsız model yanıtı ve isteğe bağlı adım hatasında yanlış "yedek motor" etiketi.
Testler ağ ve model gerektirmez; veritabanı her testte ``tmp_path`` altında ayrı oluşturulur.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from p04_research.config import AppConfig
from p04_research.models import (
    AnalystOutput,
    ClaimRecord,
    EvidenceChunk,
    EvidenceRole,
    ExtractedClaimLLM,
    PlannedSubQuestionLLM,
    PlannerOutput,
    ReporterSynthesisOutput,
    SourceRecord,
    SubQuestion,
    VerdictStatus,
    VerificationRecord,
    VerifiedClaimLLM,
    VerifierEvidenceLLM,
    VerifierOutput,
)
from p04_research.providers.base import ProviderError, RawSearchItem, SearchResponse, UsageDelta
from p04_research.verification_rules import (
    compute_topical_relevance,
    echoes_sub_question,
    faithful_translation,
    find_cross_source_conflicts,
    localized_rationale,
    question_frame_leak,
    statement_mirrors_quote,
    validate_grounded_answer,
)
from p04_research.workflow.query_quality import QueryAnchor, anchored_queries

SLM_Q = ("Küçük dil modellerinin (SLM) bilgi damıtma (knowledge distillation) yöntemleriyle büyük modellere yakın "
         "akıl yürütme performansı göstermesinin önündeki temel teorik ve pratik sınırlar nelerdir?")


# --- Sorgu kalitesi -------------------------------------------------------------------------------

def test_query_anchor_expands_acronym_and_anchors_task_phrases():
    anchor = QueryAnchor(SLM_Q, ["Küçük Dil Modelleri", "Bilgi Damıtma", "Temel Sınırlar"])
    assert anchor.acronyms == {"SLM": "Küçük dil modellerinin"}
    expanded = anchor.fix("SLM'de bilgi damıtma yöntemi teorik araştırmaları")
    assert expanded.startswith("Küçük dil modellerinin SLM'de")
    # Görev ifadesi atılır, konusuz sorguya sorunun konusu eklenir
    fixed = anchor.fix("Faktörler hakkında araştırmalar yapmak")
    assert "araştırma" not in fixed.lower() and "Küçük Dil Modelleri" in fixed
    assert anchor.is_anchored(fixed) and not anchor.is_anchored("Faktörler")
    assert anchor.english_terms_query() == "knowledge distillation SLM"


def test_anchored_queries_always_search_the_question_itself():
    queries = anchored_queries("istabul nerenin başkentidir", ["Türkiye'nin haritası"], ["İstanbul", "Başkent"], 3)
    assert queries[0].endswith("stabul nerenin başkentidir")
    eyfel = anchored_queries("Eyfel Kulesi ne zaman inşa edildi?", ["Eyfel Kulesi ne zaman inşa edildi",
                                                                    "Eyfel Kulesi inşaat tarihi"], [], 3)
    assert eyfel == ["Eyfel Kulesi ne zaman inşa edildi", "Eyfel Kulesi inşaat tarihi"]


def test_query_anchor_rejects_single_shared_word_in_broad_student_query():
    anchor = QueryAnchor("Yapay zekâ destekli eğitim araçlarının öğrenci özerkliğine ve akademik dürüstlüğe etkisi")
    query = "Öğrencilerin algılarını anlamak"
    assert not anchor.is_anchored(query)
    assert anchor.coverage(anchor.fix(query)) > anchor.coverage(query)


def test_evidence_agent_suffix_is_short():
    from p04_research.workflow.agents import refine_query

    assert refine_query("evidence", "Eyfel Kulesi yüksekliği", "tr") == "Eyfel Kulesi yüksekliği istatistik"


def test_direct_sub_question_is_added_when_plan_drifts():
    from p04_research.workflow.nodes import _ensure_direct_sub_question

    q = "İstanbul nerenin başkentidir?"
    drift = [SubQuestion(sq_id="SQ1", order_index=1, text="İstiklal Caddesi'nin tarihi nedir?"),
             SubQuestion(sq_id="SQ2", order_index=2, text="Boğaz köprüleri ne zaman yapıldı?")]
    out = _ensure_direct_sub_question(q, drift, QueryAnchor(q), "tr")
    assert out[0].text == "İstanbul nerenin başkentidir?" and [s.sq_id for s in out] == ["SQ1", "SQ2", "SQ3"]
    ok = [SubQuestion(sq_id="SQ1", order_index=1, text="İstanbul hangi ülkenin başkentidir?")]
    assert _ensure_direct_sub_question(q, ok, QueryAnchor(q), "tr") == ok


def test_relevance_tolerates_one_letter_typo():
    score, _ = compute_topical_relevance("istabul nerenin başkentidir", "Ankara is the capital, not Istanbul",
                                         "Is Istanbul the Capital of Turkey?")
    assert score > 0
    assert compute_topical_relevance("istabul nerenin başkentidir", "SPSS faktör analizi", "Faktör")[0] == 0


# --- İddia metni ve birebir aktarım ---------------------------------------------------------------

def test_question_frame_leak_detects_question_glued_to_claim():
    quote = "Beyaz Kutu Damıtma: Öğretmen modelin iç durumlarını kullanarak eğitim şeffaflığını artırır."
    leaky = ("Küçük dil modellerinin (SLMs) bilgi damıtma (knowledge distillation) yöntemleriyle büyük modellere "
             "yakın akıl yürütme performansı göstermesi için, eğitim şeffaflığını artırır.")
    assert question_frame_leak(leaky, quote, SLM_Q)
    # Özneyi sorudan almak (2 sözcük) sızıntı değildir
    assert not question_frame_leak("Eyfel Kulesi 1889'da açıldı.", "Kule 1889'da açıldı.",
                                   "Eyfel Kulesi ne zaman açıldı?")


def test_sub_question_echo_is_not_a_finding():
    sqs = ["SLM'de bilgi damıtma yönteminin temel teorik sınırlarının incelenmesi."]
    assert echoes_sub_question("SLM'de bilgi damıtma yönteminin temel teorik sınırlarının incelenmesi.",
                               "Seçici lazer eritme (SLM) yöntemi karmaşık yapıların üretimine olanak sağlar.", sqs)
    assert not echoes_sub_question("Bilgi damıtma küçük modelin performansını artırır.",
                                   "Bilgi damıtma küçük modelin performansını artırır.", sqs)
    # K12 R23: değeri veren yanıt, alt soruya benzese de yankı değildir
    assert not echoes_sub_question(
        "Everest Dağı'nın güncel yüksekliği 8848,86 metre",
        "Nepal ve Çin, Everest'in yüksekliğini 2020'de ortak bir açıklamayla 8848,86 metre olarak duyurdu.",
        ["Everest Dağı'nın güncel yüksekliği kaç metredir?"])


@pytest.mark.parametrize("statement,expected", [
    ("Zincir-Düşünme (CoT) bilgi damıtma tekniği, küçük modelleri akıl yürütme yapmayı öğretmek için kullanılır.", True),
    ("Zincir-Düşünme (CoT) bilgi damıtma tekniği küçük modellere akıl yürütme öğretmek için kullanılmaz.", False),
    ("Zincir-Düşünme (CoT) bilgi damıtma tekniği 2019'da küçük modellere akıl yürütme öğretti.", False),
    ("Zincir-Düşünme damıtması küçük modellerin akıl yürütmesini olabilir ki geliştirebilir.", False),
])
def test_statement_mirrors_quote_respects_numbers_and_negation(statement, expected):
    quote = "Zincir-Düşünme (CoT) bilgi damıtma tekniği, küçük modelleri akıl yürütme yapmayı öğretmek için kullanılır."
    assert statement_mirrors_quote(statement, quote, f"Giriş. {quote} Sonuç.") is expected


def test_statement_mirror_rejects_dropped_negation_in_quote():
    quote = "İstanbul bugün Türkiye'nin başkenti değildir."
    assert not statement_mirrors_quote("İstanbul bugün Türkiye'nin başkentidir.", quote, quote)
    assert not statement_mirrors_quote("İstanbul bugün Türkiye'nin başkenti.", quote, quote)


def _chunk(cid: str, sid: str, text: str) -> EvidenceChunk:
    return EvidenceChunk(chunk_id=cid, source_id=sid, round_no=1, excerpt_text=text, start_char=0, char_count=len(text),
                         end_char=len(text), retrieval_query="q")


def test_mirrored_claim_upgraded_but_real_contradiction_kept():
    from p04_research.workflow.nodes import _upgrade_mirrored_claim

    text = "Türkiye'nin başkenti olan Ankara, ülkenin en önemli siyasi merkezidir."
    chunks = {"E1": _chunk("E1", "S1", text)}
    claim = ClaimRecord(claim_id="C1", sq_id="SQ1", statement="Türkiye'nin başkenti olan Ankara, ülkenin siyasi merkezidir.",
                        initial_source_id="S1", initial_chunk_id="E1", initial_quote=text)
    raw = VerifiedClaimLLM(claim_id="C1", verdict=VerdictStatus.INSUFFICIENT, rationale="Excerpt does not state it.")
    up = _upgrade_mirrored_claim(claim, raw, chunks, "tr")
    assert up.verdict == VerdictStatus.SUPPORTED and up.evidence_items[0].quote == text
    # Kendi alıntısıyla 'çelişiyor' denmesi tutarsızdır → destekli
    self_contra = raw.model_copy(update={"verdict": VerdictStatus.CONTRADICTED, "evidence_items": [
        VerifierEvidenceLLM(source_id="S1", chunk_id="E1", quote=text, role=EvidenceRole.CONTRADICTING)]})
    assert _upgrade_mirrored_claim(claim, self_contra, chunks, "tr").verdict == VerdictStatus.SUPPORTED
    # Başka kaynaktan farklı değer getiren karşı kanıt korunur
    other = raw.model_copy(update={"verdict": VerdictStatus.CONTRADICTED, "evidence_items": [
        VerifierEvidenceLLM(source_id="S2", chunk_id="E2", quote="Başkent 1923'te değişti.", role=EvidenceRole.CONTRADICTING)]})
    assert _upgrade_mirrored_claim(claim, other, chunks, "tr").verdict == VerdictStatus.CONTRADICTED


def test_foreign_rationale_replaced_with_turkish_template():
    assert localized_rationale("Eklenti 11 excerpt menunjukkan bahwa ...", VerdictStatus.SUPPORTED, "tr") == (
        "Kaynak alıntısı iddiayı doğrudan destekliyor.")
    assert localized_rationale("E8 excerpt does not provide information about SLM.", VerdictStatus.INSUFFICIENT,
                               "tr").startswith("Kaynak alıntısı iddiayı doğrulamak için yeterli değil")
    tr = "Alıntı 1887 yılını açıkça veriyor."
    assert localized_rationale(tr, VerdictStatus.SUPPORTED, "tr") == tr
    assert localized_rationale("The excerpt states it.", VerdictStatus.SUPPORTED, "en") == "The excerpt states it."


# --- Çelişki ------------------------------------------------------------------------------------------

def _src(sid: str) -> SourceRecord:
    return SourceRecord(source_id=sid, url=f"https://ex{sid}.org/a", normalized_url=f"https://ex{sid}.org/a",
                        title=sid, publisher=f"ex{sid}.org", retrieved_at="2026-12-21", content_fingerprint=sid)


def test_same_subject_different_measures_are_not_conflicts():
    """Canlı koşu: '1887'de başladı', '324 metre' ve '1889'da inşa edildi' çelişki sayılıyordu."""
    sources = {s: _src(s) for s in ("S1", "S3", "S4", "S9")}

    def claim(cid, sid, text):
        return ClaimRecord(claim_id=cid, sq_id="SQ1", statement=text, initial_source_id=sid,
                           initial_chunk_id=f"E{sid[1:]}", initial_quote=text)

    claims = [claim("C1", "S4", "Eyfel Kulesi 1887 yılında başlamıştır"),
              claim("C2", "S3", "Eyfel Kulesi'nin yüksekliği 324 metredir"),
              claim("C5", "S1", "Eyfel Kulesi, 1889 yılında Dünya Fuarı için inşa edilmiştir."),
              claim("C6", "S9", "Eyfel Kulesi'nin yüksekliği 330 metredir")]
    vers = [VerificationRecord(claim_id=c.claim_id, round_no=1, verdict=VerdictStatus.SUPPORTED, rationale="ok")
            for c in claims]
    assert find_cross_source_conflicts(claims, vers, sources) == [("C2", "C6")]

    # Başlangıç yılı ("1944 yılında başlamıştır") ile tamamlanma yılı ("1953 yılında tamamlandı") çelişki değildir
    start_end_claims = [
        claim("C7", "S3", "Anıtkabir inşaatı 1953 yılında tamamlandı"),
        claim("C8", "S4", "Anıtkabir'in inşaatı 1944 yılında başlamıştır"),
    ]
    se_vers = [VerificationRecord(claim_id=c.claim_id, round_no=1, verdict=VerdictStatus.SUPPORTED, rationale="ok")
               for c in start_end_claims]
    assert find_cross_source_conflicts(start_end_claims, se_vers, sources) == []


def test_real_run_regressions_source_classification_interrogative_and_url_anchor():
    """Canlı kullanıcı koşularında bulunan 5 somut hata regresyon testi."""
    from p04_research.models import SourceType
    from p04_research.providers.academic_search import academic_source_on_topic
    from p04_research.verification_rules import (
        _is_question_or_distant_projection,
        classify_source_type,
    )
    from p04_research.workflow.query_quality import QueryAnchor, anchored_queries

    # 1) Wikipedia ve Hürriyet makalesi metin içinde 'YouTube' geçti diye VIDEO_SOCIAL_MEDIA sayılmamalı
    assert classify_source_type(
        "https://tr.wikipedia.org/wiki/Do%C4%9Fan_Kabak",
        "Doğan Kabak",
        "tr.wikipedia.org",
        "Doğan Kabak Türk otomobil gazetecisi ve YouTube içerik üreticisidir.",
    ) == SourceType.ENCYCLOPEDIA
    assert classify_source_type(
        "https://www.hurriyet.com.tr/haberler/dogan-kabak-kimdir",
        "Doğan Kabak kimdir?",
        "hurriyet.com.tr",
        "TopGear dergisi yayıncısı Doğan Kabak YouTube kanalında otomobil incelemeleri yayınlıyor.",
    ) != SourceType.VIDEO_SOCIAL_MEDIA

    # 2) Habertürk'te 'TopGear dergisi' veya blogda 'gizemi' geçti diye ACADEMIC / RESEARCH_ORG olmamalı
    assert classify_source_type(
        "https://www.haberturk.com/dogan-kabak-kimdir",
        "Doğan Kabak kimdir?",
        "haberturk.com",
        "Doğan Kabak TopGear dergisi yayıncılığını üstlenmiştir.",
    ) != SourceType.ACADEMIC_PEER_REVIEWED
    assert classify_source_type(
        "https://www.prontotour.com/blog/gizemi-cozulemeyen-misir-piramitleri",
        "Gizemi Çözülemeyen Mısır Piramitleri",
        "prontotour.com",
        "Mısır piramitlerinin gizemi turistlerin ilgisini çekiyor.",
    ) != SourceType.RESEARCH_ORG_REPORT

    # 3) 'Dönemi'ne kadar hüküm süren...' ifadesi 'ne kadar' soru kalıbıyla yanlışlıkla reddedilmemeli
    stmt = "Piramitlerin çoğu Eski Krallık Dönemi'nden Orta Krallık Dönemi'ne kadar hüküm süren firavunların mezarları olarak inşa edilmiştir."
    assert _is_question_or_distant_projection(stmt, stmt, "piramitler hakkında bilgi ver") is None

    # 4) 'otopark.com youtube kanalı...' sorusunda 'TRT Çocuk Kanalında...' makalesi konu dışı elenmeli
    q_otopark = "otopark.com youtube kanalı ne tür videolar çekiyor ve sahibi kimdir."
    assert not academic_source_on_topic(
        q_otopark,
        [q_otopark],
        "TRT Çocuk Kanalında Yayınlanan Çizgi Filmlerin Gelişim Alanlarına Göre Değerlendirilmesi",
        "Türkiye'de en fazla seyredilen kanallar arasında başı çeken TRT Çocuk kanalında çizgi filmler yayınlanmaktadır.",
    )

    # 5) Ham YouTube URL'si içeren soruda kanal adı (@OTOPARKCOM -> OTOPARKCOM) konu çapası olarak korunmalı
    url_q = "https://www.youtube.com/@OTOPARKCOM bu kanalın sahibi kimdir ve ne tür videolar üretir"
    anchor = QueryAnchor(url_q)
    qs = anchored_queries(url_q, ["bu kanalın sahibi kimdir"], None, 2)
    assert "otoparkcom" in anchor.anchor.lower()
    assert all("otoparkcom" in q.lower() and "https://" not in q.lower() for q in qs)


# --- Model yazımı yanıt ve çeviri --------------------------------------------------------------------

def test_grounded_answer_keeps_only_evidence_backed_sentences():
    evidence = {"S7": "Eyfel Kulesi 28 Ocak 1887'de başlamıştır. Başlama 28 Ocak 1887",
                "S3": "Eyfel Kulesi'nin yüksekliği 324 metredir."}
    answer = ("Eyfel Kulesi 28 Ocak 1887'de başlamıştır. [S7] Kulenin yüksekliği 330 metredir [S3]. "
              "Kule Paris'in en çok ziyaret edilen yapısıdır [S3]. Ayrıca turistler bayılır [S9]. "
              "Kulenin rengi hakkında doğrulanmış kanıt bulunamadı.")
    kept, rejected = validate_grounded_answer(answer, evidence)
    assert kept == ("Eyfel Kulesi 28 Ocak 1887'de başlamıştır [S7]. "
                    "Kulenin rengi hakkında doğrulanmış kanıt bulunamadı.")
    assert len(rejected) == 3


def test_grounded_answer_rejects_sentences_in_another_language():
    evidence = {"S6": "In 68% of cases, the extracted important tokens are part of the ground truth. "
                      "Önemli belirteçlerin %68'i doğru yanıtın parçasıdır."}
    answer = ("The effectiveness of knowledge distillation is supported in 68% of cases [S6]. "
              "Önemli belirteçlerin %68'i doğru yanıtın parçasıdır [S6].")
    kept, rejected = validate_grounded_answer(answer, evidence, language="tr")
    assert kept == "Önemli belirteçlerin %68'i doğru yanıtın parçasıdır [S6]." and len(rejected) == 1


def test_faithful_translation_guards_numbers_and_acronyms():
    en = "The SLM distilled with structured CoT achieves an absolute improvement of 8.1% over the baseline."
    good = "Yapılandırılmış CoT ile damıtılan SLM, temel modele göre %8,1 mutlak iyileşme sağlar."
    assert faithful_translation(en, good, "tr") == good
    assert faithful_translation(en, good.replace("%8,1", "%9,1"), "tr") is None
    assert faithful_translation(en, good.replace("SLM", "küçük model"), "tr") is None
    assert faithful_translation(en, en, "tr") is None  # çevrilmemiş


def test_live_wrapper_optional_steps_never_switch_to_fallback(monkeypatch):
    from p04_research.providers.live_extractive import ResilientLiveLLMProvider

    cfg = replace(AppConfig(), llm_provider="local_llm", local_llm_model="qwen2.5:3b", fallback_policy="continue")
    wrapper = ResilientLiveLLMProvider(cfg)

    def boom(*a, **k):
        raise ProviderError("api_error", "şemaya uymadı", False)

    monkeypatch.setattr(wrapper._llm, "translate_statements", boom)
    monkeypatch.setattr(wrapper._llm, "synthesize_report", boom)
    with pytest.raises(ProviderError):
        wrapper.translate_statements(["x"], "tr")
    with pytest.raises(ProviderError):
        wrapper.synthesize_answer(question="q", language="tr", sub_questions=[], claims=[], verifications=[],
                                  sources=[])
    assert wrapper.engine == "local_llm" and wrapper.fallback_reason is None


# --- Uçtan uca: İngilizce kaynak, Türkçe rapor --------------------------------------------------------

EN_TEXT = ("Structured chain-of-thought distillation helps small language models reason. "
           "Our SLM, distilled with structured CoT, achieves an absolute improvement of 8.1% over an unstructured "
           "CoT distillation baseline. ")


class _Search:
    def search(self, query, max_results, depth):
        return SearchResponse(query=query, items=[RawSearchItem(
            url="https://arxiv.example.org/abs/1", title="Knowledge distillation for small language models (SLM)",
            publisher="arxiv.example.org", content=EN_TEXT * 4, published_date="2025-05-01", provider="tavily",
            language="en")])


class _LocalLLM:
    engine = "local_llm"

    def __init__(self, translation: str | None, fail_synthesis: bool):
        self.translation = translation
        self.fail_synthesis = fail_synthesis
        self.translated: list[str] = []

    def plan(self, question, language, depth, max_initial_queries):
        return PlannerOutput(plan_summary="p", key_concepts=["küçük dil modelleri", "bilgi damıtma"],
                             sub_questions=[PlannedSubQuestionLLM(sq_id="SQ1", text=question)],
                             initial_queries=["SLM bilgi damıtma"]), UsageDelta(model_calls=1)

    def extract_claims(self, question, language, round_no, sub_questions, sources, chunks, existing_claims):
        ch = chunks[0]
        quote = ("Our SLM, distilled with structured CoT, achieves an absolute improvement of 8.1% over an "
                 "unstructured CoT distillation baseline.")
        return AnalystOutput(claims=[ExtractedClaimLLM(
            claim_id="C1", sq_id="SQ1",
            statement="The SLM distilled with structured CoT achieves an absolute improvement of 8.1% over an "
                      "unstructured CoT distillation baseline.",
            initial_source_id=ch.source_id, initial_chunk_id=ch.chunk_id, initial_quote=quote,
            initial_quote_language="en")]), UsageDelta(model_calls=1)

    def verify_claims(self, question, language, round_no, claims, sources, chunks):
        c = claims[0]
        return VerifierOutput(verifications=[VerifiedClaimLLM(
            claim_id=c.claim_id, verdict=VerdictStatus.SUPPORTED, rationale="The excerpt states the improvement.",
            evidence_items=[VerifierEvidenceLLM(source_id=c.initial_source_id, chunk_id=c.initial_chunk_id,
                                                quote=c.initial_quote, role=EvidenceRole.SUPPORTING)])]), UsageDelta(model_calls=1)

    def translate_statements(self, statements, language):
        self.translated = list(statements)
        return [faithful_translation(statements[0], self.translation, language) if self.translation else None], \
            UsageDelta(model_calls=1)

    def synthesize_report(self, question, language, sub_questions, claims, verifications, sources):
        if self.fail_synthesis:
            raise ProviderError("api_error", "Yerel LLM yanıtı beklenen yapılandırılmış şemaya uymadı.", False)
        sid = claims[0].initial_source_id
        return ReporterSynthesisOutput(
            title="", short_answer=f"Yapılandırılmış CoT ile damıtılan SLM %8,1 mutlak iyileşme sağlar. [{sid}] "
                                   f"Bu, damıtmanın sınırlarının tamamen aşıldığını kanıtlar [{sid}]."), UsageDelta(model_calls=1)


def _run(tmp_path, llm):
    from p04_research.workflow.graph import execute_research_run

    cfg = replace(AppConfig(db_path=tmp_path / "t.db"), max_search_calls_standard=1)
    bundle, _, _ = execute_research_run(SLM_Q, language="tr", depth="fast", mode="live", config=cfg,
                                        llm_provider=llm, search_provider=_Search())
    return bundle


def test_english_findings_are_translated_and_answer_is_grounded(tmp_path):
    llm = _LocalLLM("Yapılandırılmış CoT ile damıtılan SLM, yapılandırılmamış CoT damıtma tabanına göre %8,1 mutlak "
                    "iyileşme sağlar.", fail_synthesis=False)
    bundle = _run(tmp_path, llm)
    report = bundle.report
    assert bundle.metadata.status.value == "completed"
    finding = report.supported_findings[0]
    assert finding.statement.startswith("Yapılandırılmış CoT ile damıtılan SLM")
    assert finding.quotes[0].quote.startswith("Our SLM, distilled")  # alıntı özgün dilinde
    assert "İngilizce kaynak" not in report.short_answer
    # Model yanıtının kanıtsız ikinci cümlesi atılır, ilki kalır
    assert report.short_answer.startswith("Yapılandırılmış CoT ile damıtılan SLM %8,1 mutlak iyileşme sağlar [S")
    assert "kanıtlar" not in report.short_answer
    claim = next(c for c in bundle.claims if c.claim_id == "C1")
    assert claim.explanatory_note and claim.explanatory_note.startswith("Özgün ifade: The SLM distilled")


def test_local_answer_failure_is_not_partial_and_not_fallback(tmp_path):
    bundle = _run(tmp_path, _LocalLLM(None, fail_synthesis=True))
    assert bundle.metadata.status.value == "completed"
    assert bundle.metadata.llm_engine == "local_llm"
    assert bundle.report.supported_findings
    assert bundle.report.error_notice is None
    messages = [e.message for e in bundle.events if e.node_name == "reporter"]
    assert any("Model yazımı yanıt alınamadı" in m for m in messages)
