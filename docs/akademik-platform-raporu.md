> Arşiv raporu. Buradaki özellikler ve test sonuçları önceki sürüme aittir. [Güncel kapsam](../README.md)

# Akademik Araştırma Platformu (v7) — Uygulama, Test ve Kabul Raporu

Tarih: 2026-12-20 · İlk v7 uygulamasının tarihsel kabul raporu. Sonraki API ve rapor iyileştirmeleri için README ve yeni kanıt derlemesine bakın.

Mimari, veri modeli ve akış diyagramları: [ARCHITECTURE.md](ARCHITECTURE.md). Ekran görüntüleri: [gorseller/v7](gorseller/v7).

## 1. Özet

Mevcut 7 düğümlü LangGraph sistemi korunarak üzerine şunlar eklendi: Web / Akademik / Hibrit araştırma kapsamı
(arXiv, Semantic Scholar, Crossref), paralel çok ajanlı araştırma (Web, Akademik, Teknik, Kanıt, Belgeler),
PDF yükleme ve yerel gömmelerle RAG, makale karşılaştırma tablosu, insan-döngüde plan onayı, çelişki ve
araştırma boşluğu analizi, iddia durum etiketleri ve insan etiketleme, takip sohbeti, DOCX ve APA/IEEE akademik
rapor, tek ajan / çok ajan değerlendirme paneli ve bunların tümü için arayüz sayfaları.

**Bu tarihteki doğrulama sınırı:** 2026-12-20 koşusunda `EVREN_API_KEY` yoktu; EVREN yolu HTTP taklidiyle
test edildi. Bu bilgi sonraki oturumların yapılandırmasını anlatmaz. O tarihte Ollama `qwen2.5:3b` ile yerel
LLM özellikleri canlı çalıştırıldı.

## 2. Kabul tablosu

Durumlar: **PASS** = gerçek koşulda çalıştırıldı ve beklenen sonucu verdi · **PARTIAL** = kısmen ya da yalnızca
taklitle doğrulandı · **FAIL** = çalışmıyor · **N/A** = LLM kullanmayan, sağlayıcıdan bağımsız özellik.
Kural gereği bir sağlayıcıda canlı doğrulanamayan LLM özelliği "Genel" sütununda PASS işaretlenmedi.

| # | Özellik | EVREN | Ollama (Yerel LLM) | Genel | Kanıt |
|---|---|---|---|---|---|
| 1 | Mevcut özellikler korunuyor (baz test 100/100) | — | — | **PASS** | 144/144 test; eski kayıtlar açılıyor |
| 2 | Akademik arama: arXiv | N/A | N/A | **PASS** | Canlı: 8 makale (UI), yıl filtresi uygulandı |
| 2 | Akademik arama: Crossref + DOI çözümleme | N/A | N/A | **PASS** | Canlı DOI sorgusu; geçersiz DOI reddi |
| 2 | Akademik arama: Semantic Scholar | N/A | N/A | **PARTIAL** | Anahtarsız istekler 429; uyarıyla atlanıyor. Anahtar alanı Ayarlar'da |
| 2 | DOI + başlık tekilleştirme, yalnızca-özet etiketi | N/A | N/A | **PASS** | Birim testleri + canlı koşumda `abstract_only` / `metadata_only` |
| 3 | Paralel çok ajanlı araştırma | PARTIAL (taklit) | **PASS** | **PARTIAL** | Canlı hibrit: 3 ajan, 39 sn; canlı akademik: 2 ajan, 53 sn |
| 3 | Ajan hata yalıtımı, oran sınırı, eşzamanlılık | PARTIAL (taklit) | PASS | **PARTIAL** | Birim testleri; EVREN eşzamanlılık 2 canlı denenmedi |
| 4 | PDF yükleme doğrulaması (tür/boyut/şifre/sayfa) | N/A | N/A | **PASS** | Sahte PDF `not_pdf` ile reddedildi; çapraz kaynak 403 |
| 4 | Yerel gömme (nomic-embed-text) + hibrit arama | N/A | **PASS** | **PASS** | `embedding_kind=semantic`, 768 boyut |
| 4 | Belgeye soru-cevap, sayfa referansı | PARTIAL (taklit) | **PASS** | **PARTIAL** | "18%→6%" yanıtı, s. 3 alıntısı doğrulandı; boş s. 2 raporlandı |
| 4 | Taranmış PDF / OCR | — | — | **PARTIAL** | OCR yok; metinsiz sayfalar açıkça raporlanıyor, içerik uydurulmuyor |
| 5 | Makale karşılaştırma tablosu | PARTIAL (taklit) | **PASS** | **PARTIAL** | 2 makale, 2 model çağrısı, hücre bazlı alıntı doğrulaması |
| 5 | Karşılaştırma filtre + CSV/JSON dışa aktarım | N/A | N/A | **PASS** | UI + uç nokta |
| 6 | Plan önizleme / düzenleme / onay (HITL) | PARTIAL (taklit) | **PASS** | **PARTIAL** | Ollama plan 5 sn; UI'de düzenle-ekle-sil-onayla → `plan_origin=user_approved` |
| 6 | Seçili kaynakları hariç tutarak yeniden çalıştırma | — | — | **PARTIAL** | Arka uç birim testli; UI düğmesi tarayıcıda tıklanarak denenmedi |
| 6 | Otomatik mod korunuyor (onay isteğe bağlı) | — | — | **PASS** | Plansız koşumlar `plan_origin=auto` |
| 7 | Destek grupları, çelişki nedenleri, araştırma boşlukları | N/A | N/A | **PASS** | Deterministik; canlı koşumda 6 boşluk + "yalnızca incelenen N kaynak" notu |
| 8 | İddia durumları (Verified/Partially/Unsupported/Conflicting) | N/A | N/A | **PASS** | Desteksiz iddialar bulgulara girmedi |
| 8 | İnsan etiketi (doğru/yanlış/emin değil) | — | — | **PASS** | UI'den kaydedildi; motor bazında özetleniyor |
| 9 | Takip sohbeti (SQLite geçmişi) | PARTIAL (taklit) | **PASS** | **PARTIAL** | Canlı yanıt S5 alıntısıyla doğrulandı |
| 9 | Sohbette yeniden arama | PARTIAL (taklit) | PARTIAL | **PARTIAL** | Birim testli; canlı tetiklenmedi |
| 10 | Akademik rapor DOCX + MD, APA / IEEE | N/A | N/A | **PASS** | 11 bölüm, kaynakça; mevcut PDF/MD/JSON/ZIP korunuyor |
| 11 | Değerlendirme: çevrimdışı simülasyon | N/A | N/A | **PASS** | "Simülasyon" olarak etiketli |
| 11 | Değerlendirme: canlı | **Çalıştırılmadı** (anahtar yok) | **PASS** | **PARTIAL** | Q01–Q03, `qwen2.5:3b` (Bölüm 4) |
| 12 | Arayüz sayfaları, TR/EN, mobil | — | — | **PASS** | Başsız Chrome: tüm sayfalar, 0 JS hatası; 390 px'te yatay taşma yok |
| 13 | Talimat enjeksiyonu koruması | N/A | PASS | **PASS** | Enjeksiyon cümlesi modele gönderilmedi (canlı) |
| 13 | SSRF koruması korunuyor | — | — | **PASS** | Mevcut testler + yeni URL doğrulamaları |
| 13 | Göç v6→v7, veri kaybı yok | — | — | **PASS** | Yedek alındı; satır sayıları aynı, bütünlük denetimi `ok` |

## 3. Çalıştırılan testler (gerçek çıktılar)

```text
$ PYTHONPATH=src .venv/Scripts/python.exe -m pytest -q
144 passed, 2 warnings in 26.10s

$ .venv/Scripts/python.exe -m ruff check .
All checks passed!
```

Yeni test dosyaları: `tests/test_academic_and_agents.py` (16), `tests/test_v7_platform.py` (18),
`tests/test_provider_parity.py` (10: belge/sohbet soru-cevabı, karşılaştırma çıkarımı ve plan önizlemenin EVREN ve
Yerel LLM istemci yollarında aynı sözleşmeyle çalıştığı; EVREN anahtarı olmadan Yerel LLM'in kullanılabildiği).

Canlı uçtan uca koşumlar (uygulama `127.0.0.1:8765` üzerinde, Tavily + Ollama):

| Senaryo | Sonuç |
|---|---|
| Hibrit araştırma, Yerel LLM (`run_20261220_151842_c5dada`) | Tamamlandı, `result_kind=real`, 7 model / 3 arama çağrısı, 39 sn, 13 kaynak, kalite 88 |
| Akademik araştırma, Yerel LLM, yıl ≥ 2021 (`run_20261220_152814_445894`) | Tamamlandı, 8 model / 3 arama, 53 sn, 13 akademik kaynak, kalite 92 |
| Plan önizleme, Yerel LLM, akademik kapsam | 1 model çağrısı, 5 sn, 3 alt soru, 2 ajan |
| Demo + plan onayı (tarayıcı) | Düzenlenen ve eklenen alt sorular raporda; `plan_origin=user_approved` |
| PDF yükleme + soru-cevap (tarayıcı) | `grounded`, s. 3 alıntısı birebir doğrulandı, enjeksiyon uyarısı gösterildi |
| Makale karşılaştırma, Yerel LLM (tarayıcı) | 2 makale, hücreler alıntıyla doğrulandı / "Raporlanmamış" |
| Takip sohbeti, Yerel LLM (tarayıcı) | `grounded`, S5 alıntısı doğrulandı |
| DOCX / akademik MD / CSV dışa aktarım | 11 başlık, 1 tablo, IEEE ve APA kaynakça |

## 4. Canlı değerlendirme sonucu (Ollama `qwen2.5:3b`, Q01–Q03)

Aynı sorular, aynı sabit kaynaklar, aynı model. Örneklem yalnızca 3 vakadır; oranlar istatistiksel olarak
genellenemez. EVREN sütunu boştur, çünkü canlı EVREN çalıştırılamadı.

| Metrik | Tek ajan | Çok ajan |
|---|---|---|
| Olgusal doğruluk | 0,0% (0/5) | 25,0% (1/4) |
| Atıf doğruluğu | 20,0% (1/5) | 100,0% (4/4) |
| Kanıt kapsamı | 50,0% (1/2) | 50,0% (1/2) |
| Araştırma bütünlüğü (alt soru kapsamı) | Ölçülemedi | 66,7% (4/6) |
| Rapor kalitesi | Ölçülemedi | 70,3/100 |
| Desteksiz iddia oranı | 80,0% (4/5) | 25,0% (1/4) |
| Halüsinasyon oranı | 40,0% (2/5) | 0,0% (0/4) |
| Ortalama süre | 2.181 ms | 14.416 ms |
| Token | 1.722 | 11.803 |
| LLM çağrısı | 3 | 9 |
| Arama çağrısı | 3 | 3 |

Yorum: çok ajanlı sistem atıf doğruluğunu ve halüsinasyonu belirgin iyileştirirken yaklaşık 3 kat çağrı,
7 kat token ve 6,6 kat süre harcıyor. Olgusal doğruluk iki yöntemde de düşük; küçük 3B model sınırı olabilir.
Çevrimdışı mod betikli bir simülasyondur ve arayüzde "Simülasyon" olarak ayrı gösterilir.

## 5. Dosya bazında değişiklikler

**Yeni dosyalar**

| Dosya | Amaç |
|---|---|
| `src/p04_research/providers/academic_search.py` | arXiv / Semantic Scholar / Crossref istemcisi, DOI normalleştirme, tekilleştirme, oran sınırı, yeniden deneme |
| `src/p04_research/providers/llm_factory.py` | Sağlayıcıdan bağımsız LLM oluşturma, bağlam bütçesi, kullanılabilirlik denetimi |
| `src/p04_research/workflow/agents.py` | Ajan seçimi, alt soru ataması, sorgu tekilleştirme, paralel yürütme ve hata yalıtımı |
| `src/p04_research/workflow/plan_preview.py` | HITL plan önizleme ve onaylı plan şeması |
| `src/p04_research/rag/` | PDF doğrulama ve çıkarım, parçalama, yerel gömme (Ollama / sözcüksel yedek), depolama, hibrit erişim |
| `src/p04_research/analysis/` | Kanıt analizi (durumlar, gruplar, çelişkiler, boşluklar), kanıta dayalı soru-cevap, makale karşılaştırma, takip sohbeti |
| `src/p04_research/security/prompt_guard.py` | Talimat enjeksiyonu taraması ve temizliği |
| `src/p04_research/export/academic_report.py` | Akademik bölümler, APA/IEEE, Markdown ve DOCX |
| `src/p04_research/eval/service.py` | Değerlendirmeyi çalıştırma, kaydetme, insan değerlendirmesi özeti |
| `web/academic.js` | Plan onayı, belgeler, akademik arama, karşılaştırma, doğrulama, boşluklar, sohbet ve değerlendirme sayfaları |
| `tests/test_academic_and_agents.py`, `tests/test_v7_platform.py`, `tests/test_provider_parity.py` | Yeni testler |
| `docs/ARCHITECTURE.md`, `docs/akademik-platform-raporu.md`, `docs/gorseller/v7/` | Belgeler ve ekran görüntüleri |

**Değiştirilen dosyalar**

| Dosya | Değişiklik |
|---|---|
| `app.py` | Yeni uç noktalar (plan, akademik arama/DOI, belgeler, karşılaştırma, sohbet, etiketler, DOCX/akademik MD, değerlendirmeler); `result_kind`; Semantic Scholar anahtarı ayarı; aynı kaynak denetimleri |
| `src/p04_research/models.py` | `ResearchMode`, `SourceCategory`, `AcademicMetadata`, iddia durumu / grup / çelişki / boşluk / ajan özeti modelleri |
| `src/p04_research/db/schema.py`, `repository.py` | Şema v7, göç öncesi otomatik yedek, yeni tablolar ve sütunlar, yeni depo yöntemleri |
| `src/p04_research/workflow/nodes.py`, `graph.py`, `state.py` | Onaylı plan, ajan görevleri, paralel araştırmacı, kaynak temizliği, DOI kopya tespiti, rapora kanıt analizi |
| `src/p04_research/providers/evren_llm.py`, `base.py` | Sağlayıcıya göre eşzamanlılık, her sistem istemine güvenilmeyen içerik kuralı, arama uyarıları |
| `src/p04_research/config.py`, `research_options.py` | Akademik, RAG ve eşzamanlılık ayarları; kapsam, yıl, DOI, URL, belge, ajan seçenekleri (SSRF doğrulamalı) |
| `src/p04_research/eval/metrics.py`, `runner.py`, `single_agent.py` | Genişletilmiş metrikler, sağlayıcıdan bağımsız canlı değerlendirme, vaka seçimi |
| `src/p04_research/verification_rules.py`, `workflow/i18n.py` | Yeni kaynak türleri için puan ve etiketler |
| `web/app.js`, `web/index.html`, `web/styles.css` | Gezinme, kapsam ve gelişmiş seçenekler, plan onayı, yeni rapor sekmeleri, akademik dışa aktarma menüsü, kaynak hariç tutma, ajan etkinliği kartı |
| `requirements.txt`, `pyproject.toml` | `python-multipart`, `python-docx`, `numpy`, `pypdf` |
| `tests/test_web_app.py` | Göç testi v7 ve yedek dosyası beklentisine güncellendi |

## 6. Veritabanı

Uygulamanın ilk açılışında `data/research_assistant.db` v6'dan v7'ye yükseltildi. Önce
`data/backups/research_assistant.v6.20261220_144051.db` yedeği alındı. Yükseltme sonrasında kayıt sayıları
aynı kaldı (17 koşum, 183 kaynak, 85 iddia, 85 doğrulama, 17 rapor, 427 olay, 202 kanıt parçası) ve
`PRAGMA integrity_check` sonucu `ok` döndü. Test sırasında bu veritabanına yeni kayıtlar eklendi: 3 canlı
koşum, 1 demo koşumu, 1 yüklü test PDF'i, 1 karşılaştırma, 1 sohbet, 1 insan etiketi ve 1 değerlendirme.
Hiçbir kayıt silinmedi.

## 7. Bilinen sınırlamalar

- **EVREN canlı doğrulanmadı** (anahtar yok). EVREN istek biçimi taklitle test edildi.
- **Semantic Scholar** anahtarsız kullanımda sıkça 429 döndürüyor. İsteğe bağlı `SEMANTIC_SCHOLAR_API_KEY` Ayarlar'dan girilebilir.
- **DOI doğrulaması Crossref'e dayanır.** DataCite DOI'leri (ör. arXiv `10.48550/...`) "Crossref'te bulunamadı" olarak görünür.
- **OCR yok.** Taranmış sayfalar "metinsiz" olarak raporlanır.
- **"Doğrulandı" durumu en az iki bağımsız kaynak ister.** Canlı koşumlarda tek kaynaklı iddialar "Kısmen destekleniyor" olarak kaldı; bu tasarım gereği tutucu bir sonuçtur.
- **Konu uygunluğu sözcük temellidir.** İlk hibrit koşumda konu dışı bir makale (polis anlatıları) bağlam kaynağı olarak kabul edilip karşılaştırma tablosuna girdi. Genel talimat sözcükleri filtreden çıkarıldıktan sonraki akademik koşumda konu dışı makale gelmedi; yine de anlamsal bir yeniden sıralama yok.
- **Küçük yerel model semantik hata yapabilir.** Alıntı doğrulaması alıntının kaynakta bulunduğunu garanti eder, yanıt cümlesinin her ayrıntısını garanti etmez. Örneğin bir sohbet yanıtında "belirli bir referans çizgisi yok" denmesine karşın alıntıda referans LightRAG'dir.
- **Akademik aramada her ajan sorgusu bir mantıksal arama çağrısı sayılır.** Arka planda birden çok API isteği olabilir; bunlar `search_api_requests` alanında ayrıca kaydedilir.
- **Demo modu her zaman web kapsamıyla çalışır.** Onaylı planda düzenlenen alt sorular demo verisinde kurgusal yanıtlarla eşleşebilir.
- **Hızlı derinlikte arama bütçesi küçük olduğundan bazı ajanlar atlanabilir.** Atlanan ajanlar plan önizlemesinde ve süreç sekmesinde gösterilir.
- **Canlı değerlendirme yalnızca 3 vakayla yapıldı.**
