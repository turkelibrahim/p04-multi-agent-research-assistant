"""Pydantic v2 veri sözleşmeleri, alan modelleri ve yapılandırılmış LLM çıktıları."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class RunLanguage(StrEnum):
    TR = "tr"
    EN = "en"


class ResearchDepth(StrEnum):
    FAST = "fast"
    STANDARD = "standard"


class RunMode(StrEnum):
    DEMO = "demo"
    LIVE = "live"


class RunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class SubQuestionStatus(StrEnum):
    ANSWERED = "answered"
    PARTIALLY_ANSWERED = "partially_answered"
    CONFLICTING = "conflicting"
    UNANSWERED = "unanswered"


class VerdictStatus(StrEnum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    CONFLICTING = "conflicting"
    INSUFFICIENT = "insufficient"
    INSUFFICIENT_EVIDENCE = "insufficient"
    IRRELEVANT = "irrelevant"


class EvidenceLevel(StrEnum):
    PRIMARY_RECORD = "primary_record"
    OFFICIAL_DOC = "official_doc"
    SECONDARY_REPORT = "secondary_report"
    SNIPPET_ONLY = "snippet_only"


class SourceType(StrEnum):
    ACADEMIC_PEER_REVIEWED = "academic_peer_reviewed"
    ACADEMIC_PREPRINT = "academic_preprint"
    UPLOADED_DOCUMENT = "uploaded_document"
    OFFICIAL_INSTITUTION = "official_institution"
    RESEARCH_ORG_REPORT = "research_org_report"
    CORPORATE_PRIMARY_DATA = "corporate_primary_data"
    TRUSTED_SECONDARY_ANALYSIS = "trusted_secondary_analysis"
    NEWS_BLOG_OPINION = "news_blog_opinion"
    ENCYCLOPEDIA = "encyclopedia"
    VIDEO_SOCIAL_MEDIA = "video_social_media"


class EvidenceRole(StrEnum):
    SUPPORTING = "supporting"
    CONTRADICTING = "contradicting"
    CONFLICTING = "conflicting"
    CONTEXT = "context"


class SubQuestion(BaseModel):
    sq_id: str
    order_index: int
    text: str
    scope_note: str = ""
    search_intent: str = ""
    required_evidence: str = ""
    assigned_agents: list[str] = Field(default_factory=list)
    status: SubQuestionStatus = SubQuestionStatus.UNANSWERED
    findings: list[str] = Field(default_factory=list)
    remaining_gaps: list[str] = Field(default_factory=list)


class ResearchPlan(BaseModel):
    plan_summary: str
    scope_notes: str = ""
    research_purpose: str = ""
    timeframe: str = ""
    key_concepts: list[str] = Field(default_factory=list)
    sub_questions: list[SubQuestion] = Field(default_factory=list)
    initial_queries: list[str] = Field(default_factory=list)


class SearchRoundRecord(BaseModel):
    round_no: int
    query: str
    result_count: int
    source_ids: list[str] = Field(default_factory=list)
    triggered_by_claim_id: str | None = None
    trigger_reason: str | None = None
    missing_info: str | None = None
    error_message: str | None = None


class ResearchMode(StrEnum):
    WEB = "web"
    ACADEMIC = "academic"
    HYBRID = "hybrid"


class SourceCategory(StrEnum):
    WEB = "web"
    ACADEMIC = "academic"
    UPLOADED_DOCUMENT = "uploaded_document"


class AcademicMetadata(BaseModel):
    """Akademik kaynak üst verisi: yalnızca API'den (arXiv/Semantic Scholar/Crossref) gelen değerler."""

    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    venue: str = ""
    abstract: str = ""
    url: str = ""
    pdf_url: str | None = None
    arxiv_id: str | None = None
    s2_paper_id: str | None = None
    citation_count: int | None = None
    # abstract_only | full_text | metadata_only | page_text (yüklenen PDF sayfası)
    content_scope: str = "abstract_only"
    found_in: list[str] = Field(default_factory=list)  # arxiv | semantic_scholar | crossref | uploaded
    document_id: str | None = None
    page_number: int | None = None


class SourceRecord(BaseModel):
    source_id: str
    url: str
    normalized_url: str
    title: str
    publisher: str
    author: str | None = None
    published_date: str | None = None
    retrieved_at: str
    language: str = "tr"
    provider: str = "mock_demo"
    is_mock: bool = False
    evidence_level: EvidenceLevel = EvidenceLevel.SECONDARY_REPORT
    source_type: SourceType = SourceType.TRUSTED_SECONDARY_ANALYSIS
    retrieval_method: str = "search_snippet"  # search_snippet | full_text | primary_record | inaccessible
    retrieved_content: str = ""
    relevance_score: float = 1.0
    relevance_assessment: str = ""
    exclusion_reason: str | None = None
    credibility_score: float = 0.7
    is_accessible: bool = True
    content_fingerprint: str = ""
    duplicate_of_source_id: str | None = None
    source_category: SourceCategory = SourceCategory.WEB
    academic: AcademicMetadata | None = None
    injection_flags: list[str] = Field(default_factory=list)
    found_by_agent: str = ""


class EvidenceChunk(BaseModel):
    chunk_id: str
    source_id: str
    round_no: int
    excerpt_text: str
    char_count: int
    is_truncated: bool = False
    query_used: str = ""


class ClaimRecord(BaseModel):
    claim_id: str
    sq_id: str
    statement: str
    initial_source_id: str
    initial_chunk_id: str
    initial_quote: str
    initial_quote_language: str = "tr"
    explanatory_note: str | None = None
    round_created: int = 1


class VerdictEvidenceItem(BaseModel):
    source_id: str
    chunk_id: str
    quote: str
    role: EvidenceRole = EvidenceRole.SUPPORTING
    quote_language: str = "tr"
    explanatory_note: str | None = None


class VerificationRecord(BaseModel):
    claim_id: str
    round_no: int
    verdict: VerdictStatus
    rationale: str
    missing_info: str | None = None
    follow_up_query: str | None = None
    evidence_items: list[VerdictEvidenceItem] = Field(default_factory=list)
    is_final: bool = True
    causation_warning: str | None = None
    guardrail_notes: list[str] = Field(default_factory=list)
    claim_nature: str = "direct_quote_measurement"
    numeric_context: str = ""
    independent_support_count: int = 1
    single_source_warning: str | None = None


class RunEvent(BaseModel):
    seq: int
    node_name: str
    round_no: int
    status: str  # start | finish | decision | error | info
    started_at: str
    finished_at: str | None = None
    duration_ms: int = 0
    message: str
    payload_summary: str = ""
    model_calls_used: int | None = None


class ReportFindingItem(BaseModel):
    claim_id: str
    sq_id: str
    statement: str
    citation_ids: list[str] = Field(default_factory=list)
    quotes: list[VerdictEvidenceItem] = Field(default_factory=list)
    rationale: str = ""
    causation_warning: str | None = None
    numeric_context: str = ""
    single_source_warning: str | None = None
    independent_support_count: int | None = None
    language_note: str | None = None


class ConflictComparisonItem(BaseModel):
    claim_id: str
    sq_id: str
    statement: str
    explanation: str
    side_a: VerdictEvidenceItem
    side_b: VerdictEvidenceItem


class LimitationItem(BaseModel):
    claim_id: str
    sq_id: str
    statement: str
    verdict: VerdictStatus
    rationale: str
    missing_info: str | None = None
    initial_verdict: VerdictStatus | None = None
    initial_rationale: str | None = None
    counter_evidence: list[VerdictEvidenceItem] = Field(default_factory=list)


class BibliographyItem(BaseModel):
    source_id: str
    title: str
    publisher: str
    author: str | None = None
    published_date: str | None = None
    retrieved_at: str
    url: str
    language: str
    provider: str
    is_mock: bool
    evidence_level: EvidenceLevel
    source_type: SourceType = SourceType.TRUSTED_SECONDARY_ANALYSIS
    retrieval_method: str = "search_snippet"
    relevance_assessment: str = ""
    credibility_score: float = 0.7
    is_accessible: bool = True
    duplicate_of_source_id: str | None = None


class SourcedFact(BaseModel):
    label: str
    value: str
    source_ids: list[str] = Field(default_factory=list)


class TimelineEntry(BaseModel):
    date: str
    event: str
    source_ids: list[str] = Field(default_factory=list)


class ClaimStatusItem(BaseModel):
    """İddia doğruluğu (kanıt eşleşmesi) — kaynak güvenilirliğinden ayrı değerlendirilir."""

    claim_id: str
    statement: str
    status: str  # verified | partially_supported | unsupported | conflicting
    verdict: str
    quote_match: float = 0.0  # iddia ile destekleyici alıntı arasındaki terim örtüşmesi (0-1)
    quote_found_verbatim: bool = False
    source_ids: list[str] = Field(default_factory=list)
    source_credibility: float | None = None  # kaynak güvenilirliği (ayrı eksen)
    reasons: list[str] = Field(default_factory=list)


class SupportGroup(BaseModel):
    group_id: str
    sq_id: str
    theme: str
    claim_ids: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)


class ConflictAnalysisItem(BaseModel):
    conflict_id: str
    sq_id: str
    claim_ids: list[str] = Field(default_factory=list)
    summary: str
    side_a_source_ids: list[str] = Field(default_factory=list)
    side_b_source_ids: list[str] = Field(default_factory=list)
    side_a_quote: str = ""
    side_b_quote: str = ""
    possible_causes: list[str] = Field(default_factory=list)  # yalnızca kaynak üst verisine dayalı
    cause_basis: str = ""


class ResearchGapItem(BaseModel):
    gap_id: str
    description: str
    basis: str  # unanswered_sub_question | insufficient_evidence | single_source | conflict_unresolved | coverage
    evidence_strength: str = "weak"  # weak | moderate — kesin boşluk iddiası yapılmaz
    related_sq_ids: list[str] = Field(default_factory=list)
    related_source_ids: list[str] = Field(default_factory=list)
    suggested_question: str = ""


class AgentRunSummary(BaseModel):
    agent: str
    queries: list[str] = Field(default_factory=list)
    sub_question_ids: list[str] = Field(default_factory=list)
    status: str = "completed"  # completed | failed | skipped
    sources_found: int = 0
    sources_accepted: int | None = None
    search_calls: int = 0
    duration_ms: int = 0
    error: str | None = None


class ThematicSection(BaseModel):
    heading: str
    paragraphs: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    title: str
    language: RunLanguage
    short_answer: str
    executive_summary: str = ""
    key_finding_bullets: list[str] = Field(default_factory=list)
    thematic_sections: list[ThematicSection] = Field(default_factory=list)
    domain_limitations: list[str] = Field(default_factory=list)
    conclusion_paragraph: str = ""
    key_facts: list[SourcedFact] = Field(default_factory=list)
    timeline: list[TimelineEntry] = Field(default_factory=list)
    follow_up_questions: list[SourcedFact] = Field(default_factory=list)
    related_topics: list[SourcedFact] = Field(default_factory=list)
    research_purpose: str = ""
    methodology_and_scope: str = ""
    sub_questions: list[SubQuestion] = Field(default_factory=list)
    supported_findings: list[ReportFindingItem] = Field(default_factory=list)
    quantitative_comparisons: list[str] = Field(default_factory=list)
    conflicts: list[ConflictComparisonItem] = Field(default_factory=list)
    counter_evidence_summary: list[str] = Field(default_factory=list)
    limitations: list[LimitationItem] = Field(default_factory=list)
    overall_assessment: str = ""
    open_questions: list[str] = Field(default_factory=list)
    bibliography: list[BibliographyItem] = Field(default_factory=list)
    report_markdown: str = ""
    error_notice: str | None = None
    research_quality: str = "high"
    quality_score: int | None = None
    quality_breakdown: dict[str, int | float] = Field(default_factory=dict)
    quality_notes: list[str] = Field(default_factory=list)
    support_groups: list[SupportGroup] = Field(default_factory=list)
    conflict_analysis: list[ConflictAnalysisItem] = Field(default_factory=list)
    research_gaps: list[ResearchGapItem] = Field(default_factory=list)
    future_questions: list[str] = Field(default_factory=list)
    gap_evidence_note: str = ""
    claim_statuses: list[ClaimStatusItem] = Field(default_factory=list)
    agent_summary: list[AgentRunSummary] = Field(default_factory=list)


class RunMetadata(BaseModel):
    run_id: str
    idempotency_key: str
    parent_run_id: str | None = None
    question: str
    language: RunLanguage
    depth: ResearchDepth
    mode: RunMode
    model_name: str
    started_at: str
    finished_at: str | None = None
    duration_ms: int = 0
    status: RunStatus = RunStatus.RUNNING
    plan_summary: str = ""
    scope_notes: str = ""
    research_purpose: str = ""
    timeframe: str = ""
    key_concepts: list[str] = Field(default_factory=list)
    model_calls: int = 0
    search_calls: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    token_measurement_type: str = "unmeasured"  # provider | estimated | unmeasured
    estimated_cost_usd: float | None = None
    research_quality: str = "high"
    llm_engine: str | None = None
    fallback_reason: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    research_mode: ResearchMode = ResearchMode.WEB
    plan_origin: str = "auto"  # auto | user_approved
    llm_provider: str | None = None  # evren | local_llm (demo için None)


class RunBundle(BaseModel):
    metadata: RunMetadata
    sub_questions: list[SubQuestion] = Field(default_factory=list)
    search_rounds: list[SearchRoundRecord] = Field(default_factory=list)
    sources: list[SourceRecord] = Field(default_factory=list)
    chunks: list[EvidenceChunk] = Field(default_factory=list)
    claims: list[ClaimRecord] = Field(default_factory=list)
    verifications: list[VerificationRecord] = Field(default_factory=list)
    events: list[RunEvent] = Field(default_factory=list)
    report: FinalReport | None = None


class ClaimProvenanceView(BaseModel):
    claim: ClaimRecord
    sub_question: SubQuestion | None = None
    initial_source: SourceRecord | None = None
    initial_chunk: EvidenceChunk | None = None
    round1_verification: VerificationRecord | None = None
    follow_up_search_round: SearchRoundRecord | None = None
    final_verification: VerificationRecord | None = None
    all_verifications: list[VerificationRecord] = Field(default_factory=list)


# --- LLM Yapılandırılmış Çıktı Sözleşmeleri (serbest dict içermez) ---


class _LLMContract(BaseModel):
    """Model çıktısı sözleşmelerinin tabanı.

    Küçük yerel modeller isteğe bağlı metin alanlarına sıkça ``null`` yazar (ör. ``"numeric_context": null``).
    Varsayılanı olan ve ``None`` kabul etmeyen alanlarda ``null`` değeri yok sayılıp varsayılan kullanılır;
    böylece tek bir boş alan yüzünden tüm doğrulama yanıtı reddedilmez. Zorunlu alanlar yine zorunludur.
    """

    @model_validator(mode="before")
    @classmethod
    def _drop_null_defaults(cls, data):
        if isinstance(data, dict):
            fields = cls.model_fields
            return {
                key: value for key, value in data.items()
                if not (value is None and key in fields and not fields[key].is_required()
                        and fields[key].default is not None)
            }
        return data



class PlannedSubQuestionLLM(_LLMContract):
    sq_id: str
    text: str
    scope_note: str = ""
    search_intent: str = ""
    required_evidence: str = ""
    assigned_agents: list[str] = Field(default_factory=list)


class PlannerOutput(_LLMContract):
    plan_summary: str
    scope_notes: str = ""
    research_purpose: str = ""
    timeframe: str = ""
    key_concepts: list[str] = Field(default_factory=list)
    sub_questions: list[PlannedSubQuestionLLM]
    initial_queries: list[str]


class ExtractedClaimLLM(_LLMContract):
    claim_id: str
    sq_id: str
    statement: str
    initial_source_id: str
    initial_chunk_id: str
    initial_quote: str
    initial_quote_language: str = "tr"
    explanatory_note: str | None = None


class AnalystOutput(_LLMContract):
    claims: list[ExtractedClaimLLM]


class VerifierEvidenceLLM(_LLMContract):
    source_id: str
    chunk_id: str
    quote: str
    role: EvidenceRole
    quote_language: str = "tr"
    explanatory_note: str | None = None


class VerifiedClaimLLM(_LLMContract):
    claim_id: str
    verdict: VerdictStatus
    rationale: str
    missing_info: str | None = None
    follow_up_query: str | None = None
    causation_warning: str | None = None
    claim_nature: str = "direct_quote_measurement"
    numeric_context: str = ""
    evidence_items: list[VerifierEvidenceLLM] = Field(default_factory=list)


class VerifierOutput(_LLMContract):
    verifications: list[VerifiedClaimLLM]


class SubQuestionUpdateLLM(_LLMContract):
    sq_id: str
    status: SubQuestionStatus


class ThematicSectionLLM(_LLMContract):
    heading: str
    paragraphs: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)


class DirectAnswerLLM(_LLMContract):
    """Yerel modelin sıkıştırılmış rapor sentezi sözleşmesi (isteğe bağlı tematik alanlarla)."""

    short_answer: str
    executive_summary: str = ""
    key_finding_bullets: list[str] = Field(default_factory=list)
    thematic_sections: list[ThematicSectionLLM] = Field(default_factory=list)
    domain_limitations: list[str] = Field(default_factory=list)
    conclusion_paragraph: str = ""


class TranslatedStatementLLM(_LLMContract):
    index: int
    text: str


class TranslationOutput(_LLMContract):
    """Destekli iddiaların rapor diline sadık çevirisi (alıntılar özgün dilinde kalır)."""

    items: list[TranslatedStatementLLM] = Field(default_factory=list)


class ReporterSynthesisOutput(_LLMContract):
    title: str
    short_answer: str
    executive_summary: str = ""
    key_finding_bullets: list[str] = Field(default_factory=list)
    thematic_sections: list[ThematicSectionLLM] = Field(default_factory=list)
    domain_limitations: list[str] = Field(default_factory=list)
    conclusion_paragraph: str = ""
    key_facts: list[SourcedFact] = Field(default_factory=list)
    timeline: list[TimelineEntry] = Field(default_factory=list)
    follow_up_questions: list[SourcedFact] = Field(default_factory=list)
    related_topics: list[SourcedFact] = Field(default_factory=list)
    sub_question_updates: list[SubQuestionUpdateLLM] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    limitations_summary: str | None = None
    overall_assessment: str = ""
