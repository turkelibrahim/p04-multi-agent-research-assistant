# Çok Ajanlı Araştırma Asistanı (Multi-Agent Research Assistant)

Türkçe veya İngilizce araştırma sorularını alt sorulara bölen, canlı web kaynaklarından kanıt toplayan, iddiaları birebir alıntılarla doğrulayan ve tüm geçmişi SQLite üzerinde saklayarak kurumsal **PDF / Markdown / JSON / ZIP** rapor üreten yerel web uygulamasıdır.

- **Öne çıkan özellikler:** 7 düğümlü LangGraph akışı, çift sağlayıcı desteği (**EVREN uzak API** ve **cihaz içi Yerel LLM / Ollama**), deterministik alıntı ve kaynak doğrulama, 0–100 kalite puanlama, canlı SSE ilerleme takibi ve çevrimdışı demo modu.
- **Belgeler:** [PR #1 Önce–Sonra Görselleri](docs/degisiklikler.md) · [Son Güncelleme ve Yerel LLM Doğrulama Raporu](docs/guncelleme-raporu.md)

---

## 1. Mimari ve Çalışma Yolları

Uygulama 7 düğümlü bir **LangGraph `StateGraph`** akışı üzerinde çalışır:

`Planner → Researcher → Analyst → Verifier → (koşullu Follow-up Planner) → Reporter → Quality Gate`

Tüm veriler 12 tablolu yerel **SQLite** veritabanında (`data/research_assistant.db`) saklanır. Arayüz **FastAPI + HTML5/CSS3/Vanilla JS** ile sunulur (`http://127.0.0.1:8000`).

### Çalışma Modları Arasındaki Farklar

| Yol | Motor / Sağlayıcı | İnternet / API Anahtarı | Kullanım Amacı |
|---|---|---|---|
| **EVREN (Canlı Web)** | Uzak EVREN API (`/v1/chat/completions`) + Tavily | Gerekli (`EVREN_API_KEY`, `TAVILY_API_KEY`) | Yüksek kaliteli canlı web araştırması |
| **Yerel LLM (On-Device)** | Cihaz içi sinir ağı (**Ollama**, LM Studio, llama.cpp vb.) | LLM anahtarı gerekmez; web araması için `TAVILY_API_KEY` | Kendi bilgisayarında yerel model çıkarımı |
| **Yerel Yedek (`local_fallback`)** | Kural tabanlı kanıt çıkarıcı | LLM kapalıyken `FALLBACK_POLICY=continue` ile | EVREN/Yerel LLM erişilemezse sınırlı kaliteyle devam |
| **Demo (Çevrimdışı)** | Sabit kurgusal senaryolar (5 hazır örnek) | Gerekmez | İnternetsiz hızlı deneme ve sunum yedeği |

> Not: `Yerel LLM (local_llm)` gerçek cihaz içi sinir ağı çıkarımıdır; kural tabanlı `local_fallback` ve sabit `Demo` modundan tamamen ayrıdır.

---

## 2. Gereksinimler (Başka Bir Bilgisayara Kurulum İçin)

Yeni bir bilgisayarda çalıştırmak için aşağıdakiler gerekir:

1. **Python 3.11 veya üzeri** (`python --version` veya `python3 --version` ile kontrol edin).
2. **Git** (`git --version`).
3. **Canlı web araması için:** [Tavily](https://tavily.com) hesabı ve `TAVILY_API_KEY`.
4. **Dil modeli için (en az biri):**
   - **Uzak API:** Savunma Sanayii Başkanlığı **EVREN** API anahtarı (`EVREN_API_KEY`), **veya**
   - **Cihaz içi Yerel LLM:** [Ollama](https://ollama.com/download) (`v0.40+`, önerilen model: `qwen2.5:3b`, ~2 GB boş disk alanı). GPU (ör. NVIDIA CUDA) performansı artırır; CPU üzerinde de çalışır. İsterseniz LM Studio veya OpenAI-uyumlu başka bir yerel sunucu da bağlayabilirsiniz.
5. **Linux'ta PDF dışa aktarımı için (yalnızca Linux):** Sistemde `DejaVu Sans` yazı tipi yüklü değilse dağıtımınızın paket yöneticisiyle kurun (ör. Ubuntu/Debian: `sudo apt install fonts-dejavu-core`). Windows ve macOS'ta yerleşik yazı tipleri (Segoe UI / Arial / Calibri) otomatik algılanır.

---

## 3. Adım Adım Kurulum

### Windows (PowerShell)

```powershell
git clone https://github.com/turkelibrahim/p04-multi-agent-research-assistant.git
cd p04-multi-agent-research-assistant
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install --upgrade-strategy only-if-needed -r requirements.txt
```

### macOS ve Linux

```bash
git clone https://github.com/turkelibrahim/p04-multi-agent-research-assistant.git
cd p04-multi-agent-research-assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

---

## 4. Yapılandırma (`.env` Dosyası ve Ayarlar Ekranı)

Proje kök dizininde **`.env`** adlı bir dosya oluşturup kullanacağınız anahtarları girin. `.env` güvenlik nedeniyle `.gitignore` içindedir ve GitHub'a gönderilmez. Anahtar ve model seçimlerini uygulamayı açtıktan sonra **`http://127.0.0.1:8000/#/settings`** ekranından da yapabilirsiniz.

```env
# Aktif dil modeli sağlayıcısı: evren | local_llm
LLM_PROVIDER=evren

# --- EVREN (Uzak API, /v1/chat/completions) ---
EVREN_API_KEY=
EVREN_BASE_URL=https://evren-llmapi.ssyz.org.tr/v1
# Boş bırakılırsa EVREN model listesinden uygun bir sohbet modeli otomatik seçilir
EVREN_MODEL=
# Uzun yanıtlar kesilirse artırın
EVREN_MAX_OUTPUT_TOKENS=6000
# Düşünen modellerde iç akıl yürütme; off yanıtları belirgin hızlandırır
EVREN_THINKING=off

# --- Yerel LLM (On-Device: Ollama, LM Studio, llama.cpp) ---
LOCAL_LLM_BASE_URL=http://127.0.0.1:11434/v1
# Boş bırakılırsa kurulu ilk sohbet modeli otomatik seçilir (ör. qwen2.5:3b)
LOCAL_LLM_MODEL=
LOCAL_LLM_API_KEY=ollama

# --- Web Araması ---
TAVILY_API_KEY=

# --- Yedek Motor Politikası ---
# Ana LLM kullanılamazsa: stop (durdur) veya continue (yerel kural tabanlı motorla devam et)
FALLBACK_POLICY=stop
```

**İsteğe bağlı bütçe ve sınır değişkenleri:**

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `MAX_MODEL_CALLS` | `14` | Bir araştırmadaki en fazla LLM çağrısı |
| `FOLLOWUP_DEADLINE_SEC` | `150` | Bu süre geçildiyse 2. arama turu atlanır |
| `MAX_SEARCH_CALLS_FAST` | `1` | Hızlı modda en fazla arama çağrısı |
| `MAX_SEARCH_CALLS_STANDARD` | `4` | Standart modda en fazla arama çağrısı |
| `MAX_INITIAL_QUERIES_STANDARD` | `3` | İlk turda üretilecek azami sorgu sayısı |
| `MAX_RESULTS_PER_QUERY` | `5` | Sorgu başına alınacak web sonucu |
| `MAX_SOURCE_CHARS` | `3500` | Kaynak başına saklanacak metin sınırı |
| `MAX_LLM_INPUT_CHARS` | `50000` | LLM'e gönderilecek azami girdi karakteri |
| `MODEL_TIMEOUT_SEC` | `240` | Tek model çağrısı zaman aşımı (sn) |
| `SEARCH_TIMEOUT_SEC` | `20` | Web araması zaman aşımı (sn) |
| `TOTAL_RUN_TIMEOUT_SEC` | `900` | Toplam araştırma zaman aşımı (sn) |
| `MAX_QUALITY_RETRIES` | `1` | Kalite kapısının raporu geri gönderme sınırı |
| `P04_DB_PATH` | `data/research_assistant.db` | SQLite veritabanı yolu |

**Güvenlik Notu:** `LOCAL_LLM_BASE_URL` alanı SSRF koruması nedeniyle yalnızca yerel adresleri (`127.0.0.1`, `localhost`, `::1`, `host.docker.internal` veya `*.local`) kabul eder. Dış alan adları reddedilir.

---

## 5. Yerel LLM (Ollama — On-Device) Kurulumu ve Kullanımı

### 1) Ollama Kurulumu

- **Windows:**
  ```powershell
  winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements
  ```
  (veya [ollama.com/download](https://ollama.com/download) adresinden yükleyiciyi indirin.)
- **macOS:** [ollama.com/download](https://ollama.com/download) veya `brew install ollama`
- **Linux:** `curl -fsSL https://ollama.com/install.sh | sh`

### 2) Model İndirme

Kurulumdan sonra küçük ve hızlı bir sohbet modeli indirin (~1.9 GB):

```powershell
ollama pull qwen2.5:3b
```

Ollama servisinin çalıştığını doğrulamak için `http://127.0.0.1:11434/api/tags` adresini veya `ollama list` komutunu kontrol edin. Servis kapalıysa `ollama serve` çalıştırın.

### 3) Uygulama İçinde Çalıştırma ve Bağımsız Doğrulama

1. Uygulamayı başlatıp **`http://127.0.0.1:8000/#/settings`** adresine gidin.
2. **Yerel LLM (On-Device / Ollama / LM Studio)** bölümünde:
   - Uç noktanın `http://127.0.0.1:11434/v1` olduğunu ve kurulu modelin (`qwen2.5:3b`) listelendiğini kontrol edin.
   - **Yerel bağlantıyı test et** butonuna basın (`GET /api/health/local-llm`).
   - **Bağımsız çıkarım testi çalıştır** butonuna basarak senaryosuz gerçek yerel model yanıtını, uç noktayı, token sayısını ve geçen süreyi görün (`POST /api/llm/local/test`).
3. Ana ekranda (`http://127.0.0.1:8000`) **Model sağlayıcısı** açılır menüsünden **`Yerel LLM (On-Device)`** seçerek araştırmayı doğrudan yerel modelle başlatabilirsiniz.

> **İlk çalıştırma (Cold Load) notu:** Model diske indirildikten sonra ilk istekte belleğe/GPU'ya yüklenmesi donanıma bağlı olarak 30–120 saniye sürebilir. Sonraki istekler bellekte sıcak tutulduğu için belirgin biçimde hızlanır.

---

## 6. Uygulamayı Başlatma

### Windows
- Proje klasöründeki **`run_app.bat`** dosyasına çift tıklayın, **veya** PowerShell'de:
  ```powershell
  $env:PYTHONPATH = "src"
  .\.venv\Scripts\python.exe app.py
  ```

### macOS ve Linux
```bash
./run_app.sh
```
veya sanal ortam etkinken:
```bash
PYTHONPATH=src python app.py
```

Açılan adresler:
- **Ana Ekran (Araştırma & Geçmiş):** `http://127.0.0.1:8000`
- **Ayarlar (EVREN, Yerel LLM, Tavily, Bütçeler):** `http://127.0.0.1:8000/#/settings`

> **Önemli:** API anahtarlarını değiştirdiğinizde `.env` dosyası doğrudan düzenlendiyse uygulamayı yeniden başlatın. Ayarlar ekranından kaydedilen değişiklikler anında uygulanır.

---

## 7. API Uç Noktaları (Özet)

| Yöntem | Yol | Açıklama |
|---|---|---|
| `GET` | `/api/config` | Varsayılan modlar, aktif LLM sağlayıcısı ve sağlık özetleri |
| `GET` / `PUT` | `/api/settings` | Ayarları okuma ve güncelleme (API anahtarları maskeli döner) |
| `GET` | `/api/health/llm` · `/api/health/search` · `/api/health/local-llm` | EVREN, Tavily ve Yerel LLM sağlık kontrolleri |
| `GET` | `/api/llm/models` · `/api/llm/local/models` | EVREN ve Yerel LLM model katalogları |
| `GET` / `POST` | `/api/llm/terms` · `/api/llm/terms/accept` | EVREN kullanım şartlarını görüntüleme ve onaylama |
| `POST` | `/api/llm/local/test` | Bağımsız (senaryosuz) yerel LLM çıkarım testi |
| `POST` | `/api/research` · `/api/research/stream` | Senkron veya SSE canlı akışlı araştırma başlatma |
| `GET` / `DELETE` | `/api/runs` · `/api/runs/{run_id}` | Geçmiş listeleme, detay alma ve silme |
| `POST` | `/api/runs/{run_id}/cancel` · `/api/runs/{run_id}/retry-save` | Koşum durdurma ve başarısız kaydı yeniden deneme |
| `GET` | `/api/runs/{run_id}/export/pdf` · `/export/md` · `/export/json` | Yönetici PDF, Markdown ve ham JSON dışa aktarımı |
| `GET` | `/api/history/export.zip` | Tüm geçmişi ZIP olarak indirme |

---

## 8. Testler, Lint ve Değerlendirme (K11)

### Windows (PowerShell)
```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m ruff check src tests app.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m p04_research.eval.runner --mode offline
```

### macOS ve Linux
```bash
ruff check src tests app.py
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m p04_research.eval.runner --mode offline
```

Mevcut doğrulama durumu:
- **Ruff:** `0` hata (`All checks passed!`)
- **pytest:** `96/96` çevrimdışı test başarılı (yeni `tests/test_local_llm.py` dahil)

---

## 9. Sık Karşılaşılan Sorunlar

- **`EVREN kullanım şartlarını kabul etmeniz gerekiyor` hatası:** `http://127.0.0.1:8000/#/settings` adresine gidip **EVREN** bölümündeki **Kullanım şartlarını oku** butonuna tıklayın, kutucuğu işaretleyip onaylayın.
- **EVREN yoğunluk (`429` / `503`) yanıtları:** Uygulama artan aralıklarla yeniden dener; `EVREN_MODEL` boşsa otomatik olarak sıradaki sohbet modeline geçer. Hesap başına eşzamanlı istek sınırı olduğu için aynı anda birden fazla araştırma başlatmayın.
- **Yerel LLM sunucusuna ulaşılamıyor:** Ollama'nın çalıştığından (`ollama list` / `http://127.0.0.1:11434/api/tags`) ve en az bir sohbet modelinin indirildiğinden (`ollama pull qwen2.5:3b`) emin olun.
- **Port 8000 zaten kullanımda:** Daha önce açılmış `app.py` penceresini kapatın veya mevcut işlemi sonlandırın (PowerShell: `Get-NetTCPConnection -LocalPort 8000`).
- **EVREN maliyet göstergesi:** EVREN'in yayımlanmış bir token tarifesi olmadığından maliyet `"Ölçülmedi"` olarak gösterilir.
- **Yedek motor uyarısı:** `FALLBACK_POLICY=stop` varsayılanıdır ve ana LLM erişilemezse koşumu gerekçesiyle durdurur. `FALLBACK_POLICY=continue` yapıldığında kural tabanlı yerel kanıt çıkarıcı devreye girer ve rapor sınırlı kalite olarak işaretlenir.

---

## 10. Proje Klasör Yapısı

```text
app.py                          # FastAPI sunucusu, REST & SSE API uç noktaları
run_app.bat / run_app.sh        # Windows / macOS-Linux tek tık başlatıcılar
web/                            # Çerçevesiz HTML5/CSS3/JS arayüz ve SVG simgeler
src/p04_research/
  config.py                     # .env yükleme, doğrulama, gizli anahtar maskeleme
  app_settings.py               # Kalıcı ayarlar ve yerel URL (SSRF) doğrulaması
  models.py                     # Pydantic v2 veri sözleşmeleri
  verification_rules.py         # Alıntı eşleştirme, istatistik/tarih/konu kuralları
  providers/
    evren_llm.py                # EVREN uzak LLM sağlayıcısı
    local_llm.py                # Yerel LLM (Ollama / LM Studio) sağlayıcısı
    tavily_search.py            # Tavily web arama sağlayıcısı
    live_extractive.py          # ResilientLiveLLMProvider + yerel kanıt çıkarıcı
    mock_demo.py                # 5 çevrimdışı demo senaryosu
  workflow/                     # LangGraph akışı, düğümler, rapor öğeleri, i18n
  db/                           # 12 tablolu SQLite şeması, göçler ve repository
  export/                       # Yönetici PDF (ReportLab) ve Markdown dışa aktarımı
  eval/                         # K11 tek ajan vs. çok ajan değerlendirme koşucusu
tests/                          # 96 otomatik çevrimdışı test
docs/                           # Değişiklik raporları ve ekran görüntüleri
```
