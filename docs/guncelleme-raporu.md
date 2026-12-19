# Güncelleme ve Doğrulama Raporu (PR #3 + Yönetici PDF + Gerçek Yerel LLM)

Bu belge, ana depo (`origin/main` = `7a26257`) üzerine yapılan tüm güncellemeleri, **PR #3** birleştirmesini, **yönetici PDF iyileştirmelerini** ve **cihaz içi Yerel LLM (Ollama + `qwen2.5:3b`)** entegrasyonu ile canlı doğrulama sonuçlarını özetler.

---

## 1. GitHub PR #3 Birleştirmesi (`b83c0f3`)

`samedunal/denetci-ve-kalite-duzeltmeleri` dalından gelen PR #3 değişiklikleri yerel yönetici PDF iyileştirmelerimiz korunarak birleştirildi:

- **Kanıt Denetçisi (`evren_llm.py`):** Bazı modellerin gruptaki yalnızca ilk iddiaya karar döndürmesi sorununa karşı açık `claim_id` talimatı eklendi ve atlanan iddialar 1 kez yeniden sorulur hâle getirildi.
- **Kalite puanı ve etiketi (`workflow/nodes.py`):** Kaynaklar arası çelişkiyi doğru tespit etmek alt soru kapsamına dahil edildi; `80` altı hiçbir rapor artık `"Yüksek"` etiketi almıyor.
- **Okunaklı kalite dökümü (`export/markdown_export.py`):** Ham `answered_sub_question_ratio` gibi alan adları yerine Türkçe/İngilizce okunaklı başlıklar ve `/35`, `/30` gibi üst sınırlar gösteriliyor.
- **Arayüz (`web/app.js`):** Durdurulan koşumlarda yarıda kalan adım `"Çalışıyor"` yerine `"Yarıda kaldı"` olarak işaretleniyor; kalite çubuklarındaki kalemler alt listede tekrarlanmıyor.
- **Çakışma çözümü (`tests/test_exports.py`):** PR #3'ün `test_markdown_quality_lines_use_readable_names` testi ile yerel `test_executive_pdf_omits_debug_metrics_and_cleans_prose_and_title` testinin ikisi de korundu.

---

## 2. Yönetici PDF ve Rapor Temizliği İyileştirmeleri

Web arayüzü detaylı denetim masası olarak bırakıldı; indirilebilir PDF ise paylaşıma hazır temiz bir yönetici raporu hâline getirildi:

- **`src/p04_research/export/pdf_export.py`:**
  - Sistem içi teknik satırlar (`answered_sub_question_ratio`, `coverage_points`, `score_cap_adjustment`, `Motor`, `Token`, `Tahmini maliyet`), `Takip soruları` ve `İlgili konular` PDF'ten kaldırıldı *(web arayüzünde görünmeye devam eder)*.
  - Sade başlık bandı, lacivert ayırıcı çizgi ve okunaklı tarih eklendi (`Araştırma Raporu · 2 Aralık 2026`).
  - **Kısa Yanıt** sol kenarı vurgulu özet kutusuna, **Temel Bilgiler** ve **Zaman Çizelgesi** 2 sütunlu düzenli bilgi tablolarına alındı.
  - **Temel Bulgular** bölümünden uzun ham alıntı tekrarları kaldırıldı; benzer bulgular tek maddede birleştirildi ve tıklanabilir `[S#]` atıfları korundu.
  - **Kaynakça** boş `Tarih` sütunu olmadan kompakt ve URL'si kaynak adına gizli biçime getirildi; altbilgi `Sayfa X / Y` formatına alındı.
- **`src/p04_research/verification_rules.py`, `markdown_export.py`, `workflow/report_items.py`:**
  - Başlıktaki `"hakkında bilgi ver bana"` gibi emir kalıpları ve yaygın Türkçe yazım hataları (`universitesı`, `hakında`, `bılgı`) temizleniyor.
  - Web kazıma kaynaklı `##` / `###` Markdown artıkları ve tekrarlı başlık yankıları temizleniyor.
  - `"Mühendislik ve Mimarlık Fakültesi"` ifadesinden yanlışlıkla `"Mimarlar"` etiketi üretilmesi engellendi (eski kayıtlarda da PDF'te filtreleniyor).

---

## 3. Gerçek Yerel LLM (On-Device Neural Inference) Entegrasyonu

Önceki sürümde kural tabanlı `local_fallback` ve sabit `Demo` dışında gerçek bir cihaz içi sinir ağı sağlayıcısı bulunmuyordu. Appendix C gereksinimi doğrultusunda **tam kapsamlı, bağımsız `LocalLLMProvider`** eklendi:

- **`src/p04_research/providers/local_llm.py` (yeni):**
  - `EvrenLLMProvider` sınıfından türetildi (`engine_name = "local_llm"`).
  - `EVREN_API_KEY` istemez; doğrudan yerel OpenAI-uyumlu uç noktaya (`http://127.0.0.1:11434/v1`) bağlanır.
  - `/v1/models` ve gerekirse Ollama `/api/tags` üzerinden kurulu modelleri otomatik keşfeder (embedding/rerank modellerini atlar).
  - EVREN'e özel `chat_template_kwargs` alanını göndermez; 3 kademeli JSON fallback (`json_schema → json_object → metinden JSON`), PR #3 eksik iddia retry ve Pydantic v2 doğrulamasını yeniden kullanır.
  - `independent_inference_test()` ile senaryosuz bağımsız çıkarım testi sunar.
- **`src/p04_research/config.py` & `app_settings.py`:** `LLM_PROVIDER`, `LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MODEL`, `LOCAL_LLM_API_KEY` alanları eklendi. `local_llm_base_url` için dış adresleri engelleyen localhost/SSRF doğrulaması yazıldı.
- **`src/p04_research/providers/live_extractive.py`, `workflow/graph.py`, `export/markdown_export.py`:** `local_llm` motoru `evren`, `demo` ve `local_fallback` motorlarından ayrı bir seçenek olarak iş akışına bağlandı.
- **`app.py`:**
  - Yeni uç noktalar: `GET /api/health/local-llm`, `GET /api/llm/local/models`, `POST /api/llm/local/test`.
  - `/api/config` ve `/api/settings` yanıtlarına Yerel LLM alanları eklendi; `/api/research` ve `/api/research/stream` istek başına `llm_provider` seçimini destekliyor.
- **`web/app.js`:**
  - Ana ekranda **Model sağlayıcısı** (`EVREN (Uzak API)` / `Yerel LLM (On-Device)`) seçicisi eklendi.
  - Ayarlar ekranına **Yerel LLM** bölümü (uç nokta, model seçici, bağlantı testi ve **Bağımsız çıkarım testi** kutusu) eklendi.
- **`tests/test_local_llm.py` (yeni):** 6 yeni birim ve API testi eklendi.

---

## 4. Doğrulama ve Canlı Yerel LLM Test Kanıtları

### Kod Kalitesi ve Otomatik Testler
- `ruff check src tests app.py` → **`All checks passed!` (0 hata)**
- `pytest -q` → **`96 passed` (96/96 geçti)**

### Canlı Cihaz İçi Yerel LLM Doğrulaması (Appendix C / Slayt 6)
Test `EVREN_API_KEY = None` (harici LLM erişimi kapalı) iken gerçekleştirildi:

| Alan | Doğrulanan Değer |
|---|---|
| **Runtime** | Ollama `v0.40.24` (OpenAI-uyumlu yerel API) |
| **Donanım** | NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB` VRAM), 15.6 GB RAM |
| **Model Kimliği** | `qwen2.5:3b` (1.9 GB) |
| **Yerel Uç Nokta** | `http://127.0.0.1:11434/v1` |
| **Bağımsız Çıkarım Testi** | `ok: true` · **`19750 ms`** · `46` prompt / `61` completion token |
| **Yapılandırılmış Ajan Testi (`plan`)** | Geçerli Pydantic `PlannerOutput` · **2 alt soru**, **2 Türkçe sorgu** · `953` token (`466` prompt / `487` completion, `measurement_type='provider'`) |

**Gözlem (Dürüst Değerlendirme):**
- İlk yükleme (cold load) sırasında modelin CUDA belleğine alınması 2 dakikadan uzun sürdü; ısındıktan sonra yanıt üretimi hızlı çalıştı.
- 3B parametreli küçük model (`qwen2.5:3b`), İngilizce `"verbatim quote verification"` sorusunu intihal/kopya önleme olarak yorumladı. Bu bulgu, küçük yerel modellerin araştırma doğruluğunda büyük uzak modellere (EVREN) kıyasla daha sınırlı kalabildiğini gösterir; deterministik doğrulama kuralları bu nedenle özellikle yerel modellerde kritik önem taşır.

---

## 5. Değiştirilen ve Eklenen Dosyalar

| Dosya | Değişiklik Özeti |
|---|---|
| `README.md` | Başka kullanıcılar için sıfırdan kurulum, `.env`, Ollama, API ve sorun giderme rehberi |
| `docs/guncelleme-raporu.md` | Bu güncelleme ve canlı doğrulama raporu |
| `src/p04_research/providers/local_llm.py` | Yeni `LocalLLMProvider` ve `independent_inference_test()` |
| `src/p04_research/providers/__init__.py` | `LocalLLMProvider` dışa aktarımı |
| `src/p04_research/providers/live_extractive.py` | `ResilientLiveLLMProvider` içinde `local_llm` desteği |
| `src/p04_research/config.py` | Yerel LLM ortam değişkenleri ve `has_local_llm_config()` |
| `src/p04_research/app_settings.py` | `llm_provider`, `local_llm_base_url` (SSRF korumalı), `local_llm_model` |
| `src/p04_research/workflow/graph.py` | `local_llm` model etiketi |
| `src/p04_research/workflow/report_items.py` | Yanlış `"Mimarlar"` eşleşmesinin düzeltilmesi |
| `src/p04_research/verification_rules.py` | Türkçe başlık temizliği ve yazım düzeltmeleri |
| `src/p04_research/export/markdown_export.py` | `clean_report_prose()`, okunaklı kalite başlıkları, `local_llm` adı |
| `src/p04_research/export/pdf_export.py` | Sade, kurumsal yönetici PDF tasarımı |
| `app.py` | `/api/health/local-llm`, `/api/llm/local/models`, `/api/llm/local/test` ve istek bazlı sağlayıcı seçimi |
| `web/app.js` | Ana ekranda sağlayıcı seçici ve Ayarlar ekranında Yerel LLM + bağımsız test paneli |
| `tests/test_local_llm.py` | Yeni Yerel LLM sağlayıcı ve API testleri (6 test) |
| `tests/test_exports.py` | PR #3 ve yönetici PDF testlerinin birleştirilmesi |
