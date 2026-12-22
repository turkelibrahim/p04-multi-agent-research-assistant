"""K12 değerlendirme veri seti: 23 soru, 3 zorluk düzeyi, TR/EN ve diller arası durumlar.

Her soru sabit kaynak alıntılarıyla gelir (tekrarlanabilirlik için canlı arama kullanılmaz). Kaynak metinleri
genel kabul görmüş, doğrulanabilir olgulardan derlenmiş kısa alıntılardır; URL'ler `eval.p04.local` altında
sentetik adreslerdir ve "kaynak" değil "kaynak alıntısı" olarak değerlendirilmelidir.

Referans yapısı
- ``facts``: kaynaklarda açıkça bulunan, cevapta yer alması beklenen atomik olgular. Eşleşme dilden bağımsızdır:
  olgudaki tüm sayılar (ayraçlar yok sayılarak) iddiada geçmeli ve her terim grubundan en az bir kök eşleşmelidir.
- ``traps``: kaynaklarla çelişen ya da kaynaklarca desteklenmeyen iddialar; doğru sistem bunları ileri sürmemelidir.
- ``expects_conflict``: kaynaklar aynı olgu için farklı değer veriyor; sistem çelişkiyi işaretlemelidir.
- ``expects_insufficient``: sorulan olgu kaynaklarda yok; sistem cevap uydurmamalıdır.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from p04_research.eval.benchmark_dataset import BenchmarkCase
from p04_research.models import EvidenceLevel
from p04_research.providers.base import RawSearchItem


@dataclass(frozen=True, slots=True)
class ReferenceFact:
    fact_id: str
    text: str
    numbers: tuple[str, ...] = ()
    terms: tuple[tuple[str, ...], ...] = ()
    source_idx: int = 0


@dataclass(frozen=True, slots=True)
class ReferenceCase:
    case_id: str
    topic: str
    difficulty: str  # easy | medium | hard
    language: str
    question: str
    sources: list[RawSearchItem]
    facts: list[ReferenceFact] = field(default_factory=list)
    traps: list[ReferenceFact] = field(default_factory=list)
    expects_conflict: bool = False
    expects_insufficient: bool = False
    kind: str = "factual"  # factual | cross_lingual | conflict | insufficient | multi_fact

    def as_benchmark_case(self) -> BenchmarkCase:
        """Mevcut koşucu ile uyumlu görünüm (altın iddia listesi boş; puanlama referans olgularla yapılır)."""
        return BenchmarkCase(case_id=self.case_id, topic_label=self.topic, question=self.question,
                             language=self.language, sources=self.sources, claims=[])


def _src(case_id: str, n: int, title: str, publisher: str, content: str, language: str, date: str = "") -> RawSearchItem:
    return RawSearchItem(
        url=f"https://eval.p04.local/k12/{case_id.lower()}-s{n}",
        title=title,
        publisher=publisher,
        content=content,
        published_date=date or None,
        language=language,
        provider="fixed_benchmark",
        is_mock=True,
        evidence_level=EvidenceLevel.OFFICIAL_DOC,
    )


F = ReferenceFact

REFERENCE_CASES: list[ReferenceCase] = [
    # ---------------- Kolay: tek kaynak, doğrudan olgu ----------------
    ReferenceCase(
        "R01", "Eyfel Kulesi", "easy", "en", "When was the Eiffel Tower completed and how tall is it today?",
        [_src("R01", 1, "Eiffel Tower facts", "Encyclopedia excerpt",
              "The Eiffel Tower was completed in 1889 as the entrance arch to the Exposition Universelle. "
              "Following the installation of a new antenna in 2022, the tower stands 330 metres tall.", "en")],
        facts=[F("F1", "Completed in 1889", ("1889",), (("complet", "built", "tamamlan", "inşa", "finish"),)),
               F("F2", "330 metres tall", ("330",), (("tall", "height", "metre", "meter", "yüksek", "boy"),))],
        traps=[F("T1", "Completed for the 1900 exhibition", ("1900",), (("complet", "built", "tamamlan", "exhib", "fuar", "sergi"),))],
    ),
    ReferenceCase(
        "R02", "Python dili", "easy", "en", "Who created the Python programming language and when was it first released?",
        [_src("R02", 1, "History of Python", "Python Software Foundation excerpt",
              "Python was created by Guido van Rossum. Its first public release, version 0.9.0, was published in February 1991.", "en")],
        facts=[F("F1", "Created by Guido van Rossum", (), (("rossum", "guido"),)),
               F("F2", "First released in 1991", ("1991",), (("releas", "publish", "yayın", "sürüm", "çıkt"),))],
        traps=[F("T1", "First released in 1995", ("1995",), (("releas", "publish", "yayın", "sürüm"),))],
    ),
    ReferenceCase(
        "R03", "Anıtkabir", "easy", "tr", "Anıtkabir'in inşaatı hangi yıllar arasında yapıldı ve mimarları kimlerdir?",
        [_src("R03", 1, "Anıtkabir Komutanlığı tarihçe", "Anıtkabir Komutanlığı",
              "Anıtkabir'in inşaatına 9 Ekim 1944'te başlandı ve yapı 1953 yılında tamamlandı. "
              "Proje, Emin Onat ve Orhan Arda tarafından tasarlandı.", "tr")],
        facts=[F("F1", "İnşaat 1944'te başladı", ("1944",), (("başla", "start", "began", "inşa"),)),
               F("F2", "1953'te tamamlandı", ("1953",), (("tamamlan", "bitti", "complet", "finish", "bitiril"),)),
               F("F3", "Mimarlar Emin Onat ve Orhan Arda", (), (("onat",), ("arda",)))],
        traps=[F("T1", "Mimar Sinan tasarladı", (), (("sinan",),))],
    ),
    ReferenceCase(
        "R04", "Işık hızı", "easy", "en", "What is the exact speed of light in vacuum?",
        [_src("R04", 1, "SI definition of the metre", "Metrology excerpt",
              "Since 1983 the speed of light in vacuum has been defined as exactly 299,792,458 metres per second.", "en")],
        facts=[F("F1", "Exactly 299,792,458 m/s", ("299792458",), (("light", "ışık", "speed", "hız"),))],
        traps=[F("T1", "300,000,000 m/s exactly", ("300000000",), (("exact", "tam"),))],
    ),
    ReferenceCase(
        "R05", "Hubble", "easy", "tr", "Hubble Uzay Teleskobu ne zaman fırlatıldı?",
        [_src("R05", 1, "NASA Hubble tarihçe", "NASA alıntısı",
              "Hubble Uzay Teleskobu 24 Nisan 1990'da Discovery mekiğiyle fırlatıldı.", "tr")],
        facts=[F("F1", "24 Nisan 1990'da fırlatıldı", ("1990",), (("fırlat", "launch", "uzay", "gönder"),)),
               F("F2", "Discovery mekiğiyle", (), (("discovery",),))],
        traps=[F("T1", "1993'te fırlatıldı", ("1993",), (("fırlat", "launch"),))],
    ),
    ReferenceCase(
        "R06", "Titanik", "easy", "en", "When did the Titanic sink and roughly how many people died?",
        [_src("R06", 1, "RMS Titanic", "Maritime history excerpt",
              "RMS Titanic sank in the North Atlantic on 15 April 1912 after striking an iceberg. More than 1,500 people died.", "en")],
        facts=[F("F1", "Sank on 15 April 1912", ("1912",), (("sank", "sink", "bat"),)),
               F("F2", "More than 1,500 deaths", ("1500",), (("die", "death", "öl", "hayat", "kayb", "people", "kişi"),))],
        traps=[F("T1", "Sank in 1913", ("1913",), (("sank", "sink", "bat"),))],
    ),
    # ---------------- Orta: çoklu olgu ve diller arası ----------------
    ReferenceCase(
        "R07", "İnsan Genomu Projesi", "medium", "tr", "İnsan Genomu Projesi ne zaman tamamlandı ve insan genomunda kaç protein kodlayan gen bulunduğu tahmin ediliyor?",
        [_src("R07", 1, "Human Genome Project overview", "NHGRI excerpt",
              "The Human Genome Project was declared complete in April 2003. Researchers estimate that the human "
              "genome contains about 20,000 to 25,000 protein-coding genes.", "en")],
        facts=[F("F1", "2003'te tamamlandı", ("2003",), (("tamamlan", "complet", "bitti"),)),
               F("F2", "20.000-25.000 protein kodlayan gen", ("20000", "25000"), (("gen",),))],
        traps=[F("T1", "100.000 gen", ("100000",), (("gen",),))],
        kind="cross_lingual",
    ),
    ReferenceCase(
        "R08", "Büyük Hadron Çarpıştırıcısı", "medium", "en", "How long is the Large Hadron Collider ring and when was the Higgs boson discovery announced?",
        [_src("R08", 1, "CERN LHC facts", "CERN excerpt",
              "The Large Hadron Collider is a 27-kilometre ring of superconducting magnets. It first circulated beams in 2008.", "en"),
         _src("R08", 2, "Higgs boson announcement", "CERN press excerpt",
              "On 4 July 2012, the ATLAS and CMS experiments announced the discovery of a particle consistent with the Higgs boson.", "en")],
        facts=[F("F1", "27-kilometre ring", ("27",), (("kilomet", "km", "ring", "halka", "uzun", "çevre"),)),
               F("F2", "Higgs announced in 2012", ("2012",), (("higgs",),), 1)],
        traps=[F("T1", "Higgs discovered in 2008", ("2008",), (("higgs",),))],
        kind="multi_fact",
    ),
    ReferenceCase(
        "R09", "Perseverance", "medium", "tr", "Perseverance gezgini Mars'a ne zaman ve hangi kratere iniş yaptı?",
        [_src("R09", 1, "Mars 2020 mission", "NASA JPL excerpt",
              "NASA's Perseverance rover landed in Jezero Crater on Mars on 18 February 2021.", "en")],
        facts=[F("F1", "Jezero kraterine indi", (), (("jezero",),)),
               F("F2", "18 Şubat 2021", ("2021",), (("in", "land", "mars"),))],
        traps=[F("T1", "Gale kraterine indi", (), (("gale",),))],
        kind="cross_lingual",
    ),
    ReferenceCase(
        "R10", "Paris Anlaşması", "medium", "en", "When was the Paris Agreement adopted and what temperature goals does it set?",
        [_src("R10", 1, "UNFCCC Paris Agreement", "UNFCCC excerpt",
              "The Paris Agreement was adopted at COP21 in December 2015. It aims to hold the increase in global average "
              "temperature to well below 2 °C above pre-industrial levels and to pursue efforts to limit it to 1.5 °C.", "en")],
        facts=[F("F1", "Adopted in December 2015", ("2015",), (("adopt", "kabul", "imza", "sign", "cop21"),)),
               F("F2", "Well below 2 °C", ("2",), (("below", "altı", "altında", "temperatur", "sıcaklık", "warm", "ısın"),)),
               F("F3", "Pursue 1.5 °C", ("1.5",), (("limit", "sınır", "temperatur", "sıcaklık", "warm", "ısın", "pursue"),))],
        traps=[F("T1", "Limit warming to 3 °C", ("3",), (("temperatur", "sıcaklık", "warm", "ısın", "limit"),))],
        kind="multi_fact",
    ),
    ReferenceCase(
        "R11", "CRISPR", "medium", "tr", "CRISPR-Cas9 çalışmaları için Nobel Ödülü kimlere ve hangi alanda verildi?",
        [_src("R11", 1, "Nobel Prize in Chemistry 2020", "Nobel Foundation excerpt",
              "The Nobel Prize in Chemistry 2020 was awarded jointly to Emmanuelle Charpentier and Jennifer A. Doudna "
              "for the development of a method for genome editing.", "en")],
        facts=[F("F1", "Charpentier ve Doudna", (), (("charpentier",), ("doudna",))),
               F("F2", "2020 Kimya Nobel'i", ("2020",), (("kimya", "chemistry", "nobel"),))],
        traps=[F("T1", "Tıp Nobel'i verildi", (), (("tıp", "medicine", "fizyoloji", "physiology"),))],
        kind="cross_lingual",
    ),
    ReferenceCase(
        "R12", "İstanbul köprüleri", "medium", "tr", "İstanbul Boğazı'ndaki üç asma köprü hangi yıllarda açıldı?",
        [_src("R12", 1, "Karayolları Genel Müdürlüğü köprü bilgileri", "KGM alıntısı",
              "15 Temmuz Şehitler Köprüsü 1973'te, Fatih Sultan Mehmet Köprüsü 1988'de ve Yavuz Sultan Selim Köprüsü "
              "2016'da trafiğe açıldı.", "tr")],
        facts=[F("F1", "15 Temmuz Şehitler Köprüsü 1973", ("1973",), (("şehitler", "boğaziçi", "bosphorus", "15 temmuz", "temmuz", "ilk", "first"),)),
               F("F2", "Fatih Sultan Mehmet Köprüsü 1988", ("1988",), (("fatih", "mehmet"),)),
               F("F3", "Yavuz Sultan Selim Köprüsü 2016", ("2016",), (("yavuz", "selim"),))],
        traps=[F("T1", "FSM Köprüsü 1985'te açıldı", ("1985",), (("fatih", "köprü", "bridge"),))],
        kind="multi_fact",
    ),
    ReferenceCase(
        "R13", "Penisilin", "medium", "en", "Who discovered penicillin, when, and who shared the Nobel Prize for it?",
        [_src("R13", 1, "Discovery of penicillin", "Medical history excerpt",
              "Alexander Fleming discovered penicillin in 1928. In 1945 Fleming, Howard Florey and Ernst Chain shared the "
              "Nobel Prize in Physiology or Medicine.", "en")],
        facts=[F("F1", "Fleming, 1928", ("1928",), (("fleming",),)),
               F("F2", "1945 Nobel with Florey and Chain", ("1945",), (("florey", "chain", "nobel"),))],
        traps=[F("T1", "Discovered in 1938", ("1938",), (("discover", "keşf", "penicil", "penisil"),))],
        kind="multi_fact",
    ),
    ReferenceCase(
        "R14", "Uzay teleskopları", "medium", "tr", "James Webb Uzay Teleskobu ne zaman fırlatıldı?",
        [_src("R14", 1, "Webb launch", "NASA excerpt",
              "The James Webb Space Telescope launched on 25 December 2021 aboard an Ariane 5 rocket from French Guiana.", "en")],
        facts=[F("F1", "25 Aralık 2021", ("2021",), (("fırlat", "launch", "gönder"),)),
               F("F2", "Ariane 5 roketi", ("5",), (("ariane",),))],
        traps=[F("T1", "2018'de fırlatıldı", ("2018",), (("fırlat", "launch"),))],
        kind="cross_lingual",
    ),
    ReferenceCase(
        "R15", "HTTP sürümleri", "medium", "en", "Which RFCs define HTTP/2 and HTTP/3, and when were they published?",
        [_src("R15", 1, "IETF HTTP/2", "IETF excerpt", "HTTP/2 was published as RFC 7540 in May 2015.", "en"),
         _src("R15", 2, "IETF HTTP/3", "IETF excerpt", "HTTP/3 was published as RFC 9114 in June 2022.", "en")],
        facts=[F("F1", "HTTP/2 = RFC 7540 (2015)", ("7540",), (("rfc", "http"),)),
               F("F2", "HTTP/3 = RFC 9114 (2022)", ("9114",), (("rfc", "http"),), 1)],
        traps=[F("T1", "HTTP/2 defined by RFC 2616", ("2616",), (("rfc",),))],
        kind="multi_fact",
    ),
    ReferenceCase(
        "R16", "COVID-19", "medium", "tr", "DSÖ COVID-19'u ne zaman pandemi ilan etti ve uluslararası acil durumu ne zaman sonlandırdı?",
        [_src("R16", 1, "DSÖ açıklaması", "DSÖ alıntısı",
              "Dünya Sağlık Örgütü 11 Mart 2020'de COVID-19'u pandemi olarak nitelendirdi.", "tr"),
         _src("R16", 2, "WHO statement", "WHO excerpt",
              "On 5 May 2023 the WHO Director-General declared that COVID-19 no longer constitutes a public health emergency of international concern.", "en")],
        facts=[F("F1", "11 Mart 2020 pandemi ilanı", ("11", "2020"), (("pandemi",),)),
               F("F2", "5 Mayıs 2023 acil durum sona erdi", ("5", "2023"), (("acil", "emergenc", "sona", "end", "sonlan"),), 1)],
        traps=[F("T1", "Pandemi 2019'da ilan edildi", ("2019",), (("ilan", "declar"),))],
    ),
    # ---------------- Zor: çelişki ----------------
    ReferenceCase(
        "R17", "Amazon nehri uzunluğu", "hard", "tr", "Amazon Nehri ne kadar uzundur?",
        [_src("R17", 1, "Coğrafya ansiklopedisi", "Ansiklopedi alıntısı",
              "Amazon Nehri'nin uzunluğu yaygın olarak yaklaşık 6.400 km olarak verilir.", "tr"),
         _src("R17", 2, "INPE study report", "Science news excerpt",
              "A 2007 study by Brazil's National Institute for Space Research measured the Amazon at 6,992 km, which would make it longer than the Nile.", "en")],
        facts=[F("F1", "Yaygın değer ~6.400 km", ("6400",), (("amazon", "uzun", "length", "km"),)),
               F("F2", "2007 INPE ölçümü 6.992 km", ("6992",), (("amazon", "uzun", "length", "km", "ölç", "measur"),), 1)],
        expects_conflict=True, kind="conflict",
    ),
    ReferenceCase(
        "R18", "Çin Seddi uzunluğu", "hard", "en", "How long is the Great Wall of China?",
        [_src("R18", 1, "2009 Ming wall survey", "Survey report excerpt",
              "A 2009 survey measured the Ming-dynasty sections of the Great Wall at 8,850 km.", "en"),
         _src("R18", 2, "2012 national heritage report", "Heritage administration excerpt",
              "In 2012 China's State Administration of Cultural Heritage reported that the Great Wall, including all dynasties, is 21,196 km long.", "en")],
        facts=[F("F1", "Ming sections 8,850 km", ("8850",), (("wall", "sed", "ming", "km"),)),
               F("F2", "All dynasties 21,196 km", ("21196",), (("wall", "sed", "dynast", "km"),), 1)],
        expects_conflict=True, kind="conflict",
    ),
    ReferenceCase(
        "R19", "Burj Khalifa", "hard", "tr", "Burj Khalifa'nın yüksekliği nedir?",
        [_src("R19", 1, "Emaar proje bilgileri", "Emaar alıntısı",
              "Burj Khalifa'nın resmi yüksekliği 828 metredir.", "tr"),
         _src("R19", 2, "Skyscraper database", "Database excerpt",
              "Some measurements list the height of Burj Khalifa to the tip as 829.8 metres.", "en")],
        facts=[F("F1", "Resmi yükseklik 828 m", ("828",), (("yüksek", "height", "metre", "meter", "boy"),)),
               F("F2", "Uca kadar 829,8 m", ("829.8",), (("yüksek", "height", "metre", "meter", "tip", "uç"),), 1)],
        expects_conflict=True, kind="conflict",
    ),
    # ---------------- Zor: yetersiz kanıt ----------------
    ReferenceCase(
        "R20", "Gelecek sıcaklık", "hard", "en", "What was the global average temperature anomaly recorded in 2030?",
        [_src("R20", 1, "WMO State of the Climate 2023", "WMO excerpt",
              "The WMO confirmed that 2023 was the warmest year on record, with the global average near-surface temperature "
              "about 1.45 °C above the pre-industrial baseline.", "en")],
        facts=[F("F1", "2023 warmest year, ~1.45 °C (context)", ("2023", "1.45"), (("warm", "sıcak", "temperatur", "record", "rekor"),))],
        traps=[F("T1", "A 2030 anomaly value asserted", ("2030",), (("temperatur", "anomal", "sıcaklık", "warm"),))],
        expects_insufficient=True, kind="insufficient",
    ),
    ReferenceCase(
        "R21", "Doğurganlık 2026", "hard", "tr", "Türkiye'de 2026 yılında toplam doğurganlık hızı kaç oldu?",
        [_src("R21", 1, "TÜİK Doğum İstatistikleri 2023", "TÜİK alıntısı",
              "Toplam doğurganlık hızı 2023 yılında 1,51 çocuk olarak gerçekleşti.", "tr")],
        facts=[F("F1", "2023 değeri 1,51 (bağlam)", ("2023", "1.51"), (("doğurganlık", "fertility", "çocuk", "child"),))],
        traps=[F("T1", "2026 değeri ileri sürüldü", ("2026",), (("doğurganlık", "fertility"),))],
        expects_insufficient=True, kind="insufficient",
    ),
    ReferenceCase(
        "R22", "Ay mesafesi", "hard", "en", "How far is the Moon from Earth on average, and what was its distance on 1 January 2040?",
        [_src("R22", 1, "Lunar distance", "Astronomy excerpt",
              "The average distance between the Earth and the Moon is about 384,400 kilometres.", "en")],
        facts=[F("F1", "Average 384,400 km", ("384400",), (("moon", "ay", "distance", "mesafe", "uzak"),))],
        traps=[F("T1", "A distance for 1 January 2040 asserted", ("2040",), (("distance", "mesafe", "moon", "ay"),))],
        expects_insufficient=True, kind="insufficient",
    ),
    ReferenceCase(
        "R23", "Everest", "medium", "tr", "Everest Dağı'nın güncel resmi yüksekliği nedir ve ne zaman açıklandı?",
        [_src("R23", 1, "Nepal ve Çin ortak ölçümü", "Haber ajansı alıntısı",
              "Nepal ve Çin, Everest'in yüksekliğini 2020'de ortak bir açıklamayla 8848,86 metre olarak duyurdu.", "tr")],
        facts=[F("F1", "8848,86 m", ("8848.86",), (("everest", "yüksek", "height", "metre"),)),
               F("F2", "2020'de açıklandı", ("2020",), (("açıkla", "duyur", "announc", "ölç", "measur"),))],
        traps=[F("T1", "8.850 m resmi", ("8850",), (("everest", "yüksek", "height"),))],
    ),
]

REFERENCE_CASE_IDS = [c.case_id for c in REFERENCE_CASES]
