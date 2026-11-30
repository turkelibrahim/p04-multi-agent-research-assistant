from p04_research.models import (
    ReporterSynthesisOutput,
    ReportFindingItem,
    SourcedFact,
    SubQuestion,
    TimelineEntry,
)
from p04_research.workflow.report_items import report_items


def test_model_items_use_field_specific_grounding():
    findings = [
        ReportFindingItem(
            claim_id="C1", sq_id="SQ1", statement="Anıtkabir'in temeli 9 Ekim 1944 tarihinde atıldı.",
            citation_ids=["S1"],
        ),
        ReportFindingItem(
            claim_id="C2", sq_id="SQ2", statement="Mimarlar Emin Onat ve Orhan Arda projeyi tasarladı.",
            citation_ids=["S2"],
        ),
    ]
    proposed = ReporterSynthesisOutput(
        title="Anıtkabir", short_answer="",
        timeline=[
            TimelineEntry(date="1944-10-09", event="Temel atma", source_ids=["S1"]),
            TimelineEntry(date="9 Ekim 1944", event="Temel atıldı", source_ids=["S1"]),
            TimelineEntry(date="9 Ekim 1946", event="Temel atma", source_ids=["S1"]),
        ],
        key_facts=[
            SourcedFact(label="Mimarlar", value="Emin Onat, Orhan Arda", source_ids=["S2"]),
            SourcedFact(label="Yapım", value="1945", source_ids=["S1"]),
            SourcedFact(label="Tasarımcılar", value="Emin Onat, Ada Öner", source_ids=["S2"]),
        ],
        follow_up_questions=[
            SourcedFact(label="Soru", value="Anıtkabir tasarımı hangi ölçütlerle seçildi?"),
            SourcedFact(label="Soru", value="Yanardağlar nasıl püskürür?"),
        ],
        related_topics=[SourcedFact(label="Konu", value="Emin Onat")],
    )
    output = report_items(findings, "tr", proposed, question="Anıtkabir hakkında bilgi ver")
    assert [(x.date, x.event) for x in output["timeline"]] == [("1944-10-09", "Temel atma")]
    assert [x.value for x in output["key_facts"]] == ["Emin Onat, Orhan Arda"]
    assert [x.value for x in output["follow_up_questions"]] == ["Anıtkabir tasarımı hangi ölçütlerle seçildi?"]
    assert output["related_topics"][0].value == "Emin Onat"


def test_local_followups_come_only_from_open_questions():
    finding = ReportFindingItem(
        claim_id="C1", sq_id="SQ1", statement="Emin Onat, Anıtkabir projesini tasarladı.", citation_ids=["S1"],
    )
    question = SubQuestion(sq_id="SQ2", order_index=2, text="Anıtkabir proje yarışmasına kimler katıldı?")
    output = report_items([finding], "tr", None, question="Anıtkabir nedir?", sub_questions=[question])
    assert [item.value for item in output["follow_up_questions"]] == [question.text]
    assert all(len(item.value.split()) <= 5 for item in output["related_topics"])
    assert report_items([finding], "tr", None)["follow_up_questions"] == []
