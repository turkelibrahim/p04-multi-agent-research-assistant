# Çok Ajanlı Araştırma Asistanı

Türkçe veya İngilizce araştırma sorularını alt sorulara bölen, web kaynaklarından kanıt toplayan, iddiaları birebir alıntılarla doğrulayan ve tüm geçmişi SQLite üzerinde saklayarak Markdown / PDF rapor üreten yerel web uygulamasıdır.

Python 3.11 veya üzeri gerekir.


[Önce–sonra ekran görüntüleri ve değişiklik dökümü](docs/degisiklikler.md).

## Kurulum ve Başlatma (Windows)

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install --upgrade-strategy only-if-needed -r requirements.txt
```

Uygulamayı başlatmak için `run_app.bat` dosyasına çift tıklayın veya terminalden çalıştırın:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe app.py
```

Uygulama `http://127.0.0.1:8000` adresinde açılır. Çevrimdışı demo modu internet ve API anahtarı olmadan çalışır.

## Kurulum ve Başlatma (macOS ve Linux)

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=src python app.py
```

`./run_app.sh` ile de başlatabilirsiniz. PDF dışa aktarımı macOS’ta Arial kullanır. Linux’ta DejaVu Sans bulunmuyorsa dağıtımınızın DejaVu yazı tipi paketini kurun.

## Canlı Web Araştırması (.env)

Canlı araştırma, dil modeli olarak **EVREN**'i (Savunma Sanayii Başkanlığı milli yapay zekâ platformu) ve web araması için **Tavily**'yi kullanır. Proje kökünde `.env` adlı bir dosya oluşturup aşağıdaki değerleri girin. `.env` git'e gönderilmez. Değişikliklerin okunması için uygulamayı yeniden başlatın. Anahtarlar ve model, uygulamadaki **Ayarlar** ekranından da girilebilir.

```env
# EVREN dil modeli (standart sohbet API'si, /v1/chat/completions)
EVREN_API_KEY=
EVREN_BASE_URL=https://evren-llmapi.ssyz.org.tr/v1
# Boş bırakılırsa EVREN model listesinden uygun bir sohbet modeli otomatik seçilir
EVREN_MODEL=
# Uzun yanıtlar kesilirse artırın
EVREN_MAX_OUTPUT_TOKENS=6000
# Düşünen modellerde iç akıl yürütme; off yanıtları belirgin hızlandırır
EVREN_THINKING=off

# Web araması
TAVILY_API_KEY=

# EVREN kullanılamazsa: stop (durdur) veya continue (yerel motorla devam et)
FALLBACK_POLICY=stop
```

İsteğe bağlı sınırlar: `MAX_MODEL_CALLS` (14), `FOLLOWUP_DEADLINE_SEC` (150, bu süre geçtiyse ikinci arama turu atlanır), `MAX_SEARCH_CALLS_FAST` (1), `MAX_SEARCH_CALLS_STANDARD` (4), `MAX_RESULTS_PER_QUERY` (5), `MAX_SOURCE_CHARS` (3500), `MAX_LLM_INPUT_CHARS` (50000), `MODEL_TIMEOUT_SEC` (240), `SEARCH_TIMEOUT_SEC` (20), `TOTAL_RUN_TIMEOUT_SEC` (900), `P04_DB_PATH` (`data/research_assistant.db`).

EVREN yoğunken "model dolu" veya "eşzamanlı istek sınırı" yanıtı verebilir. Uygulama bu durumda artan aralıklarla bekleyip yeniden dener; `EVREN_MODEL` boşsa (otomatik mod) yoğun veya zaman aşımına uğrayan modelin yerine sıradaki sohbet modeline geçer. Hesap başına eşzamanlı istek sınırı olduğu için aynı anda birden fazla araştırma başlatmayın.

EVREN'in yayımlanmış bir token tarifesi olmadığı için maliyet "Ölçülmedi" olarak gösterilir. Kullanılabilir modeller Ayarlar ekranında ve `/api/llm/models` adresinde listelenir.

Canlı araştırmada varsayılan `FALLBACK_POLICY=stop`, EVREN erişimi başarısız olursa nedeni göstererek koşumu durdurur. Yerel kanıt çıkarıcıyla devam etmek için `FALLBACK_POLICY=continue` ayarlayın. Bu koşumlar sınırlı kalite olarak işaretlenir.

`/api/health/llm` ve `/api/health/search` küçük servis istekleri yapar. Sağlık sonucu 10 dakika saklanır ve `/api/config` bu sonucu gösterir.

## Doğrulama ve Testler

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m ruff check src tests app.py
.\.venv\Scripts\python.exe -m pytest -v
```

macOS ve Linux için sanal ortam etkinken:

```bash
ruff check src tests app.py
PYTHONPATH=src python -m pytest -q
```

## Araştırma çalışma alanı

Ana ekran, ayarlar ve rapor bölümleri hash bağlantılarıyla açılır. Bir rapor bağlantısı aynı SQLite kaydını kullanır. PDF, Markdown ve JSON çıktıları rapordaki indirme bağlantılarından alınabilir. Ayarlardaki ZIP, kaydedilmiş tüm araştırmaları ayrı JSON dosyaları olarak içerir.

Ayarlar SQLite'da saklanır. API anahtarları yalnızca yerel `.env` dosyasına yazılır ve ayar yanıtlarında sabit bir maske gösterilir. Araştırma sırasında verilen durdurma isteği, devam eden sağlayıcı çağrısından sonra bir sonraki ajan adımında etkili olur. Bağlantı kesilirse tarayıcı koşum kimliğiyle durumu yeniden sorgular. Sunucu yeniden başlatıldığında devam eden işler ve kaydedilmemiş raporlar bellekten silinir.

Maliyet tavanı, bilinen model tarifesi ve çağrı başına tahmini kullanım üzerinden uygulanır. Bu değer sağlayıcının kesin fatura tutarı değildir.
