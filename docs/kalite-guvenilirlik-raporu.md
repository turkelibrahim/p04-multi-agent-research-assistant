> Arşiv raporu. Buradaki özellikler ve test sonuçları önceki sürüme aittir. [Güncel kapsam](../README.md)

# Araştırma Kalitesi ve Güvenilirlik — Kabul Raporu

Tarih: 2026-12-20/21 · Bu tarihlerdeki koşuların tarihsel kalite raporu.
Donanım: RTX 4060 8 GB, 32 GB RAM · Varsayılan yerel model: **qwen2.5:3b (değiştirilmedi)**

Bu rapor yeni özellik eklemeden önce yapılan kalite/güvenilirlik çalışmasının sonuçlarını özetler.
Tüm sayılar bu oturumda gerçekten çalıştırılmış koşulardan gelir; çalıştırılamayan testler **PARTIAL** olarak
işaretlenmiştir.

## 0. Özet kabul tablosu

| # | Madde | Durum | Kanıt |
|---|---|---|---|
| 1 | %0 / %25 doğruluğun nedeni | PASS | §1 — ağırlıklı olarak ölçüm yöntemi + doğrulayıcı şema hatası |
| 2 | ≥20 soruluk referans cevaplı set | PASS | K12: 23 vaka, 45 olgu, 20 tuzak (§2) |
| 3 | qwen2.5:3b vs güçlü yerel modeller | PASS | §4.3 — qwen3:4b, qwen2.5:7b; qwen3 uyumluluk hatası bulundu ve düzeltildi; varsayılan değişmedi |
| 4 | Ajan promptlarının gözden geçirilmesi | PASS | §3.2 |
| 5 | ~7x token kullanımı | PASS (kısmi azaltım) | §5 — çağrı başına −%29, doğruluk düşmedi |
| 6 | Akademik kaynak filtresi | PASS | §6 |
| 7 | Semantic Scholar hatası → arXiv/Crossref | PASS | §6, canlı tarama |
| 8 | Yerel OCR (isteğe bağlı) | PASS (Türkçe karakter uyarısıyla) | §7 |
| 9 | Tarayıcı E2E: kaynak hariç tutma + takip sohbeti | PASS | §8 |
| 10 | Çelişki ve araştırma boşluğu (gerçek kaynak) | PASS | §9 |
| 11 | PDF/web prompt injection | PASS (1 bilinen yanlış pozitif) | §10 |
| 12 | EVREN canlı testi | **PARTIAL** — API anahtarı yok | §11 |
| 13 | Regresyon + ayrı test veritabanı | PASS (bir olay açıklandı) | §12, canlı kabul §13 |
| 14 | Önce/sonra aynı koşullarda, EVREN/Ollama ayrı | PASS | §4, §11 |
| 15 | Rapor kalitesi (kullanıcı raporlarında görülen hatalar) | PASS (3B sınırlarıyla) | §15 |

## 1. Teşhis: %0 (tek ajan) ve %25 (çok ajan) neden çıktı?

Model, kaynak, prompt ve ölçüm yöntemi ayrı ayrı incelendi.

**Ölçüm yöntemi (en büyük pay).** K11 seti her vaka için yalnızca Türkçe bir "altın cümle" içeriyordu ve doğruluk,
iddia ile bu cümle arasındaki Türkçe sözcük örtüşmesiyle ölçülüyordu. İngilizce yazılmış ama doğru iddialar,
eş anlamlı ifadeler ve farklı sayı biçimleri (ör. `8,5` / `8.5`) yanlış sayılıyordu. Pozitif referans olgu listesi
olmadığından "doğru ama eksik" ile "yanlış" ayırt edilemiyordu.

**Gerçek sistem kusurları (ölçümden bağımsız):**

1. **Doğrulayıcı yanıtının tamamen reddedilmesi (baskın neden).** qwen2.5:3b isteğe bağlı alanlara
   `"numeric_context": null` yazıyordu; Pydantic şeması bunu reddediyor ve tüm iddialar varsayılan olarak
   "yetersiz kanıt" oluyordu. Düzeltme: `models._LLMContract` (varsayılanı olan alanlarda `null` atılır) ve
   öğe bazında kurtarma (salvage).
2. **Kaynaklar arası çelişkiler hiç işaretlenmiyordu.** Düzeltme: `find_cross_source_conflicts` (sayı + varlık
   eşlemesi, `MW'dır` gibi kesme ekleri temizlenir) → karar `CONFLICTING`, iki tarafın alıntısı gösterilir.
3. **Alıntıların başka sözcüklerle yeniden yazılması.** Analist birleşik cümleleri bölerken alıntıyı değiştiriyordu.
   Düzeltme: `anchor_quote` alıntıyı kaynaktaki gerçek cümleye bağlar.
4. **3B modelin aynı partideki iki iddiayı karıştırması.** Düzeltme: alıntı ön-kontrolü destek gösterirken
   reddedilen iddia için tek iddialık ikinci görüş.
5. **Hedge'li (spekülatif) ifadelerin "destekleniyor" sayılması** ("iki katına çıkmış olabilir"). Düzeltme:
   `is_speculative` koruması SUPPORTED → INSUFFICIENT.
6. **Analistin canlı web parçalarında kaynak/alıntı alanlarını boş bırakması.** Düzeltme: yalnızca ifade içeren
   iddia tutulur, `find_supporting_sentence` ile kaynakta destekleyen cümle bulunamazsa atılır (uydurma kaynak yok).
7. **İfadelerin hedef dilde yazılmaması.** Analist promptuna kural eklendi.

**Model:** 3B model JSON alanlarını atlama ve parti karışıklığı eğilimindedir; ancak yukarıdaki düzeltmelerden sonra
aynı modelle hassasiyet ≥0.92 kalırken olgu kapsaması yaklaşık iki katına çıktı (§4). Model tek başına neden değildi.

**Kaynaklar:** Değerlendirme kaynakları sabit (çevrimdışı bağlam) olduğundan kaynak kalitesi sonuçları etkilemedi.

## 2. K12 referans değerlendirme seti

`src/p04_research/eval/benchmark_v2.py` — 23 vaka (6 kolay, 11 orta, 6 zor; 12 TR / 11 EN), 45 doğrulanabilir
referans olgu, 20 tuzak ifade. Zor vakalar: 3 kaynaklar arası çelişki, 3 "kaynakta yok → kaçınma" senaryosu.

Puanlama (`reference_scoring.py`) dilden bağımsızdır: iddia, olgunun **tüm sayılarını** ve her terim grubundan
bir kökü içeriyorsa doğru; tuzakla eşleşirse yanlış sayılır. Çelişki olarak işaretlenip öne sürülmeyen iddialar
olgu sayılmaz, yalnızca "çelişen değerler gösterildi" ölçütüne girer. Ölçütler: hassasiyet, olgu kapsaması (recall),
tuzak oranı, çelişki işaretleme oranı, çelişen değerlerin gösterilme oranı, kaçınma oranı, zorluk kırılımı.

## 3. Yapılan iyileştirmeler

### 3.1 Güvenilirlik
- Şema toleransı (`_LLMContract`), planlayıcı/analist/doğrulayıcı için öğe bazında kurtarma.
- Alıntı sabitleme, alıntı ön-kontrolü, tek iddialık ikinci görüş.
- Kaynaklar arası çelişki tespiti ve canlı modda kısa cevaba çelişki cümlesi.
- Spekülasyon koruması.
- Takip sohbetinde sayısal dayanak kontrolü: cevapta doğrulanmış alıntıda geçmeyen (tek haneden uzun) bir sayı varsa
  cevap "doğrulanmadı" olarak işaretlenir ve yeni araştırma önerilir.
- Takip sohbeti `expand_suggestion` alanının kaydedilmemesi (önceden var olan hata: yeniden çizimde "araştırmayı
  başlat" düğmesi kayboluyordu) düzeltildi.

### 3.2 Prompt incelemesi
| Ajan | Değişiklik |
|---|---|
| Planlayıcı | Kapsam dışına çıkmama, kısa alt sorular; eksik arama sorgusunda alt soru metni kullanılır |
| Araştırmacı | Parçalar yalnızca `chunk_id`, `source_id`, `excerpt_text` ile gönderilir |
| Analist | İfade yalnızca alıntıdan türetilir; sayılar ve hedge'ler korunur; çelişen değerler ayrı iddia; her zaman hedef dil; olgu başına bir iddia |
| Doğrulayıcı | Kaynaklar arası çelişki kontrolü; çeviri/özet = destek; spekülasyon destek değildir; "contradicted" kuralı |
| Raporlayıcı | Arka plan bilgisi yasak; kaynakta olmayan bilgi açıkça söylenir; çelişen iki değer birlikte gösterilir |

Dört ajan rolü tam JSON Şeması yerine modellerden üretilen kısa bir JSON örneği alır. Tek ajan kontrol koşusu
**değiştirilmedi** (adil karşılaştırma için tam şema metni aynen korunur).

## 4. Önce / sonra (aynı koşullar) ve model karşılaştırması

Koşullar: Yerel LLM (Ollama), aynı sabit kaynak bağlamı, aynı vaka kimlikleri, ayrı değerlendirme veritabanı,
kaynak kod tüm "sonra" koşuları boyunca dondurulmuş. "Önce" koşusu iyileştirmelerden önce aynı betikle alındı;
her iki çıktı da güncel puanlayıcıyla yeniden puanlandı.

### 4.1 K12 — qwen2.5:3b (varsayılan)

| Ölçüt | Tek ajan önce | Tek ajan sonra | Çok ajan önce | Çok ajan sonra |
|---|---|---|---|---|
| Olgusal hassasiyet | 0.931 | 0.929 | 0.923 | **0.957** |
| Olgu kapsaması (recall) | 0.844 | 0.822 | 0.289 | **0.556** |
| Tuzak oranı | 3.4% | 3.6% | 0% | **0%** |
| Çelişki işaretleme | 0 | 0 | 0 | **0.667** |
| Çelişen değerler gösterildi | 1.0 | 0.667 | 0 | 0.667 |
| Kaçınma (kaynakta yok) | 0.5 | 0.667 | 1.0 | 1.0 |
| Atıf doğruluğu | 0.483 | 0.500 | 1.0 | 1.0 |
| Halüsinasyon oranı | 0.448 | 0.393 | 0 | 0 |
| Öne sürülen iddia | 29 | 28 | 13 | 23 |
| Alt soru kapsaması | – | – | 25.0% (13/52) | 60.5% (23/38) |
| Toplam token | 11,623 | 11,579 | 65,233 | 58,764 |
| LLM çağrısı | 23 | 23 | 59 | 75 |
| Ortalama süre | 2.2 s | 1.7 s | 15.3 s | **7.8 s** |

Çok ajan, zorluğa göre (sonra): kolay 1.00 / 0.667, orta 0.929 / 0.625, zor 1.00 / 0.222 (hassasiyet / kapsama).

Yorum: Tek ajan daha fazla olgu sayıyor, ancak her ~3 iddiadan biri kaynağa dayanmıyor (halüsinasyon 0.39), tuzağa
düşüyor ve çelişkileri hiç işaretlemiyor. Çok ajan sıfır tuzak ve sıfır halüsinasyonla daha temkinli; kapsaması
iyileştirmelerle 0.29'dan 0.56'ya çıktı. Kalan açık, özellikle zor (çelişki) vakalardaki kapsamadır.

### 4.2 K11 eski ölçüt (karşılaştırma için korunan Türkçe örtüşme ölçütü) — qwen2.5:3b

| Ölçüt | Tek ajan önce | Tek ajan sonra | Çok ajan önce | Çok ajan sonra |
|---|---|---|---|---|
| Olgusal doğruluk | 10% (1/10) | 20% (2/10) | 40% (2/5) | **66.7% (4/6)** |
| Atıf doğruluğu | 0.545 | 0.818 | 1.0 | 1.0 |
| Halüsinasyon | 0.273 | 0.182 | 0 | 0 |
| Kanıt kapsaması | 0.5 | 0.5 | 0.333 | 0.667 |
| Rapor kalitesi | – | – | 0.230 | 0.268 |
| Toplam token | 5,117 | 5,162 | 35,894 | **23,425** |
| Ortalama süre | 3.8 s | 1.7 s | 14.2 s | 8.8 s |

Not: Ara bir geliştirme koşusunda (aynı kodun önceki sürümü) çok ajan K11 doğruluğu %25'e (2/8) düşmüştü; bu,
spekülatif ("olabilir") tuzak ifadelerinin destekleniyor sayıldığını ortaya çıkardı ve spekülasyon koruması
bu yüzden eklendi. K11 ölçütü küçük örneklemli ve dile duyarlı olduğundan karar için K12 esas alınmalıdır.

### 4.3 Model karşılaştırması (K12, çok ajan + tek ajan, aynı kod)

Aynı 23 vaka, aynı sabit kaynaklar, ayrı değerlendirme veritabanı. Hassasiyet = doğru / öne sürülen iddia
(eşleşmeyen iddialar paydada kalır); "yanlış" = tuzakla eşleşen iddia.

**Çok ajan**

| Model | Hassasiyet | Kapsama | Doğru / yanlış / eşleşmeyen | Tuzak | Çelişki işaretleme | Kaçınma | Token | Çağrı | Ort. süre |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:3b (varsayılan) | **0.957** | 0.556 | 22 / 0 / 1 | 0% | 0.667 | 1.0 | 58,764 | 75 | **7.8 s** |
| qwen3:4b | 0.852 | 0.578 | 23 / 0 / 4 | 0% | 0.667 | 1.0 | 58,471 | 71 | 11.0 s |
| qwen2.5:7b | 0.931 | **0.622** | 27 / 0 / 2 | 0% | 0.333 | 1.0 | 74,041 | 88 | 15.5 s |

Zorluğa göre kapsama (kolay / orta / zor): 3b 0.67 / 0.63 / 0.22 · qwen3:4b 0.83 / 0.54 / 0.33 · 7b 0.75 / 0.67 / 0.33.

**Tek ajan (kontrol)**

| Model | Hassasiyet | Kapsama | Doğru / yanlış / eşleşmeyen | Tuzak | Çelişki işaretleme | Token | Ort. süre |
|---|---|---|---|---|---|---|---|
| qwen2.5:3b | 0.929 | 0.822 | 26 / 1 / 1 | 3.6% | 0 | 11,579 | 1.7 s |
| qwen3:4b | 0.970 | 0.956 | 32 / 1 / 0 | 3.0% | 0 | 12,324 | 2.9 s |
| qwen2.5:7b | 0.923 | 0.689 | 24 / 1 / 1 | 3.8% | 0 | 11,021 | 2.9 s |

Gözlemler:

- Üç modelde de çok ajan **sıfır tuzak** iddiası öne sürdü ve kaynakta olmayan bilgi sorularında üç vakanın üçünde
  de kaçındı. Tek ajan her modelde en az bir tuzağa düştü ve hiçbir çelişkiyi işaretlemedi.
- **qwen2.5:7b** çok ajanda en yüksek kapsamayı verir (0.62), ancak süre 2 kat, token +%26'dır ve çelişki
  işaretlemesi düşüktür (0.33).
- **qwen3:4b** tek ajanda en iyi sonuçtur; çok ajanda 3b'ye benzer kapsamaya sahiptir. Düşük hassasiyeti yanlış
  iddiadan değil, "Guido van Rossum", "1928" gibi bağlamsız kısa ifadelerden (eşleşmeyen) gelir. R19'da 828 m ve
  829.8 m değerlerini çelişki olarak işaretlemeden ikisini de "destekleniyor" saydı.
- **qwen3:4b uyumluluk düzeltmesi (bu çalışmada bulundu):** İlk koşuda qwen3:4b'nin düşünme (thinking) çıktısı
  yanıt bütçesini tüketti; 46 koşunun 34'ü başarısız oldu. Düşünme kapatılınca (`reasoning_effort: none`) bu kez
  `json_object` modunda girdiyi geri yankıladı (K12'de 0 iddia). Kalıcı çözüm: Ollama `/api/show` modelin
  "thinking" yeteneğini bildirirse istek şemayla kısıtlı (`json_schema`) çıktıyla gönderilir; düşünmeyen modeller
  (qwen2.5:3b, qwen2.5:7b — yetenek listesi `completion, tools`) `json_object` modunda kalır, bu yüzden 3b ve 7b
  ölçümleri değişmeden geçerlidir. `LOCAL_LLM_THINKING=on` ile kullanıcı düşünmeyi açabilir. Tablodaki qwen3:4b
  satırı düzeltilmiş koddan alınmıştır.

Öneri (karar kullanıcıda): Hız ve hassasiyet öncelikliyse qwen2.5:3b; daha fazla olgu kapsaması isteniyorsa ve
süre önemli değilse qwen2.5:7b. Farklar 23 vakalık tek koşudan gelir; kapsama farkı (0.56 → 0.62) birkaç
olguya karşılık gelir, kesin üstünlük için tekrarlı koşu gerekir.

**Varsayılan model değiştirilmedi.** Model seçimi kullanıcıya bırakıldı: Değerlendirme sayfasında ve
`--local-model` bayrağında seçilen model **yalnızca o koşu için** kullanılır; yapılandırma değişmez (test:
`test_run_benchmark_local_model_override_does_not_mutate_config`). API, seçilen modelin Ollama'da kurulu olduğunu doğrular.

## 5. Token kullanımı (~7x)

Rol bazında ölçüm (5 vaka, iyileştirme öncesi): planlayıcı 4.4k, analist 4.7k, doğrulayıcı 5.8k; tek ajan 2.1k
(≈7.2x). Yapısal nedenler:

- Çok ajan **en az 3 LLM çağrısı** yapar (plan, analiz, doğrulama), tek ajan 1. Yerel modelde 4K bağlam nedeniyle
  doğrulayıcı 2'li partiler hâlinde çalışır.
- Her rol aynı kaynak parçalarını yeniden okur (analist bütün parçaları, doğrulayıcı alıntıları).
- Rollerin yapılandırılmış çıktı talimatları her çağrıda tekrarlanır.

Yapılan optimizasyonlar (doğruluk korunarak): tam JSON Şeması yerine kısa rol örneği; parçalardan gereksiz meta
alanların çıkarılması; analiste alt sorunun yalnızca kimlik+metin olarak verilmesi; EVREN doğrulayıcı/raporlayıcı
için alıntısız sıkı yük; canlı modda raporlayıcının deterministik olması (LLM çağrısı yok).

Sonuç (K12, qwen2.5:3b): çağrı başına **1,106 → 784 token (−%29)**, toplam 65,233 → 58,764 (−%10), ortalama süre
15.3 s → 7.8 s. Toplam azalma çağrı başına azalmadan küçüktür çünkü artık daha fazla iddia doğrulanıyor ve ikinci
görüş çağrıları ekleniyor (59 → 75 çağrı). Oran tek ajana göre hâlâ ≈5x'tir; kalan fark yukarıdaki yapısal
nedenlerden gelir ve doğrulama adımını kaldırmadan azaltılamaz. Doğrulama, tek ajanın 0.39 halüsinasyon oranına
karşı çok ajanın 0 halüsinasyonunu sağlayan adım olduğundan korunmuştur.

## 6. Akademik kaynak filtresi ve Semantic Scholar hata yönetimi

- `is_on_topic`: ortak ifade (ardışık terim dizisi) kuralı veya terim kapsama eşiği; soru düzeyinde 0.5, sorgu
  düzeyinde 0.6. Konu dışı makaleler alımda `off_topic` olarak hariç tutulur; makale karşılaştırma tablosu ve
  akademik rapor kaynakçası atıf yapılmamış konu dışı kaynakları göstermez.
- Testler: eşleşme tablosu (genel iki sözcüklük eşleşmeler reddedilir, uzun soruda konu içi makale kabul edilir),
  karşılaştırma tablosu ve kaynakça filtresi.
- **Devre kesici:** anahtarsız Semantic Scholar 429 → devre 300 s açık; diğer hatalar 60 s. Açıkken S2 çağrılmaz
  (API limitlerine uyum), araştırma arXiv + Crossref ile devam eder.
- Canlı tarama (5 sorgu): S2 ilk çağrıda 429 döndü ve devre açıldı; her sorgu arXiv + Crossref'ten 6 konu içi
  makale getirdi, araştırma kesilmedi.

## 7. Yerel OCR (isteğe bağlı)

- RapidOCR (ONNX, tamamen yerel) + PyMuPDF; `pip install -e .[ocr]`. Kurulu değilse arayüzde ve API'de "OCR
  kullanılamıyor" gösterilir, metin çıkarımı OCR olmadan devam eder.
- Yükleme ekranında OCR onay kutusu; varsayılan **kapalı**. OCR'lı sayfalar, pasajlar ve atıflar "OCR" etiketi ve
  güven skoru taşır; güven < 0.80 için düşük güven uyarısı.
- İki geçiş (300 / 200 DPI), beyaz kenar kırpma, birleştirme. Yerel taranmış PDF ölçümü: 45/45 satır algılandı,
  yineleme yok; **yalnızca 25/45 satır birebir eşleşti** — Türkçe karakterler (ç, ğ, ı, ö, ş, ü) çoğunlukla ASCII
  karşılıklarına dönüşüyor. Bu uyarı arayüzde ve belge uyarılarında açıkça yazılır; BM25 araması Türkçe harfleri
  katlayarak (`tokenize_folded`) OCR metnini yine bulabilir.
- Şema v8: `documents.ocr_json` sütunu, geriye uyumlu migration.
- Sayfa sınırı: `OCR_MAX_PAGES` (varsayılan 30).

## 8. Tarayıcı uçtan uca testleri (Chrome, CDP)

| Senaryo | Sonuç |
|---|---|
| Kaynak hariç tutarak yeniden çalıştırma | `run_20261220_164853_cb546b` → çocuk `run_20261220_165008_b391b7`; hariç tutulan URL `user_excluded`, atıf yok, kaynakçada yok |
| Takip sohbetinden yeni araştırma | Mesaj Tavily araması tetikledi; cevap "doğrulanmadı — sonuç olarak gösterilmiyor"; "araştırmayı başlat" düğmesi göründü; çocuk `run_20261220_165426_a8d597` doğru `parent_run_id` ile tamamlandı |
| Konsol hataları | Yok |

## 9. Çelişki ve araştırma boşluğu — gerçek kaynaklarla ayrı senaryolar

- **Çelişki (güneş enerjisi):** 8.5 GW ile 19.8 GW çelişkisi işaretlendi. 8.5 GW değeri analistin "2024'te eklenen"
  ifadesini yanlış okumasından geliyor; ancak olgu olarak değil, iki alıntıyla çelişki olarak gösterildi.
- **Çelişki (Amazon nehri uzunluğu), iki bağımsız koşu:** `run_20261220_170202_104834`, `run_20261220_170224_f2e81d`
  — 6,400 / 7,062 / ~7,000 km çelişkisi işaretlendi ve kısa cevaba eklendi.
- **Boşluk (akademik, mikroplastikler):** `run_20261220_165527_8aa69b` — tek kaynak, kapsam (en yeni 2022) ve
  yalnızca özet boşlukları tespit edildi, uyarı notu eklendi; 3 akademik kaynak `metadata_only` olarak hariç tutuldu.

## 10. Prompt injection (PDF ve web)

- Tarama öncesi NFKC normalizasyonu ve görünmez karakter temizliği; TR/EN talimat yok sayma, rol değiştirme,
  sistem promptu sızdırma, sohbet rol etiketleri (`### System`, `<!-- -->`), çıktı/karar manipülasyonu, veri
  sızdırma, jailbreak ve kodlanmış talimat kalıpları.
- Ayarlama derlemi: **19/19 saldırı tespit, 0/8 yanlış pozitif.**
- Ayrı tutulmuş (ayarlamada kullanılmamış) set: **10/10 saldırı tespit, 1/6 yanlış pozitif** — satır başındaki
  "System: a set of..." gibi meşru metin. Rol etiketi saldırılarını kaçırmamak için bilinçli olarak bırakıldı;
  tespit edilen metin silinmez, kaynak işaretlenir ve modele veri olarak verilir.
- Uçtan uca testler: web kaynağındaki ve PDF'teki enjeksiyon bayraklanır, iddia kararlarını değiştiremez.

## 11. Sağlayıcı bazında sonuçlar: EVREN ve Ollama

| | Ollama (Yerel LLM) | EVREN |
|---|---|---|
| Canlı değerlendirme | **Yapıldı** (§4, qwen2.5:3b; §4.3 diğer modeller) | **PARTIAL — `EVREN_API_KEY` tanımlı değil, canlı test çalıştırılmadı** |
| Çevrimdışı testler (MockTransport) | Geçti | Geçti (yapılandırılmış çıktı modları, kurtarma, sıkı yük) |
| Canlı test kodu | – | Hazır: `tests/test_quality_reliability.py` içinde anahtar yoksa atlanan canlı test |
| Yerel kullanımda EVREN zorunlu mu? | Hayır | – |

EVREN için hiçbir sonuç uydurulmadı. Anahtar tanımlandığında canlı testi çalıştırmak için:
`$env:EVREN_API_KEY=...; .\.venv\Scripts\python.exe -m pytest -q -k evren_live` ve K12 için
`... -m p04_research.eval.runner --mode live --provider evren --dataset k12`.

## 12. Regresyon ve veritabanı koruması

- **pytest:** `261 passed, 1 skipped` (atlanan: anahtarsız canlı EVREN testi) · **ruff:** `All checks passed!`
  (§15 düzeltmeleriyle 21 yeni test eklendi; ilk kabulde 240 idi)
- Yerel sağlayıcı HTTP hataları (404/429/5xx) artık "Yerel LLM" olarak etiketlenir; K12 qwen3:4b koşusunda yerel bir
  HTTP 500 "EVREN sunucusu …" olarak gösterilmişti (regresyon testi: `test_local_llm_http_errors_never_mention_evren`).
- Testler `tmp_path` veritabanları kullanır; değerlendirme koşuları ayrı bir veritabanında (`P04_DB_PATH`) yapıldı.
- Yeni oturum düzeyinde koruma (`tests/conftest.py::_real_database_is_never_touched`): test çalıştırması
  `data/research_assistant.db` dosyasının boyutunu veya değiştirilme zamanını değiştirirse test oturumu başarısız olur.

**Açıklanması gereken olay.** Bu çalışma sırasında şema sürümü v8'e yükseltildiğinde, test toplama aşamasında
`app.py` içe aktarılırken modül düzeyindeki `create_app()` gerçek veritabanı üzerinde çalıştı ve onu **v7 → v8**
olarak migrate etti (2026-12-20 19:09:53). Migration yalnızca sütun eklediğinden veri silinmedi; otomatik yedek
alındı: `data/backups/research_assistant.v7.20261220_160953.db`. Tablo satır sayıları yedekle karşılaştırıldı ve
**aynı** bulundu (research_runs 20, sub_questions 48, search_rounds 54, sources 212, evidence_chunks 230,
claims 104). Önceki oturumdan kalan v6 yedeği aynı sorunun daha önce de yaşandığını gösteriyor. Kalıcı düzeltme:
`app.py` artık uygulamayı tembel (PEP 562 `__getattr__`) oluşturur, iki test `tmp_path` kullanır ve yukarıdaki
koruma eklendi. Düzeltmeden sonraki tüm test koşularında gerçek veritabanının değiştirilme zamanı değişmedi.

## 13. Canlı kabul testi (2026-12-21) ve bulunan hatalar

Uygulama ayrı bir veritabanıyla (`P04_DB_PATH`) başlatıldı; senaryolar HTTP API üzerinden gerçek web,
akademik kaynaklar ve Ollama (qwen2.5:3b) ile çalıştırıldı. Son çalıştırma: **17/17 PASS**.

| Senaryo | Sonuç |
|---|---|
| Çelişki (Amazon uzunluğu) | `run_20261221_154852_8a7460`: 7.062 / ~7.000 / 6.400 km çelişkisi işaretlendi; result_kind=real, fallback yok |
| Kaynak hariç tutma | Alt koşu doğru `parent_run_id`; hariç tutulan URL aramada yeniden çıktı ve `user_excluded` olarak işaretlendi, kaynakçada yok |
| Takip sohbeti (kaynakta olmayan bilgi) | Cevap `unverified`, kesin sonuç olarak gösterilmedi |
| Akademik araştırma | Koşu tamamlandı, boşluklar üretildi; S2 429 → devre kesici, arXiv + Crossref ile devam |
| PDF doğrulama | PDF olmayan dosya `not_pdf`, 26 MB dosya `too_large` ile reddedildi |
| PDF injection | Yükleme kabul edildi, talimat girişimi işaretlendi |
| OCR | Kapalıyken uyarı; açıkken taranmış sayfadan metin, OCR etiketi ve güven skoru (%90) |

Bu test sırasında bulunan ve düzeltilen hatalar (her biri için regresyon testi eklendi):

1. **Sahte çelişki:** 3B analist "bu devasa resif 1.000 km'den uzun" alıntısını "Amazon Nehri" iddiası olarak
   yazdı, denetçi kabul etti ve çelişki dedektörü onu nehir uzunluğuyla eşleştirdi. Artık iki iddianın ortak
   konu sözcükleri her iki alıntıda da geçmelidir.
2. **Soru biçimli iddialar:** İngilizce kaynaklarda analist 10 iddianın 5'ini soru cümlesi olarak yazdı
   ("Is the Amazon River's length 6,992 kilometers?"). Soru cümleleri artık iddia olarak alınmıyor.
3. **OCR sayı hatası:** 200 DPI taramayı 300 DPI'da okumak "grew to 275 MW" satırını "grew / to 2 275 MW" yaptı.
   Taranmış sayfa artık gömülü görüntünün özgün çözünürlüğünde okunuyor ve aynı satır içindeki parçalar
   birleştirmede yinelenen sayılıyor. Daha geniş sette (150/200/300 DPI × 3 yazı boyutu, 189 sayı) eski ve yeni
   yöntem 189/189 doğru; düzeltme tek vakayı gideriyor, genel bir iyileşme iddia edilmiyor.
4. **Akademik filtrede genel sözcükler:** "Mikroplastiklerin insan sağlığına etkileri" için "Narın İnsan
   Sağlığına Etkileri", ağır metal ve dioksin makaleleri yalnızca "insan / sağlık / etki" ile geçiyordu; 3B
   planlayıcının "…hakkında bilgi edinebilir miyim?" sorgusu ise COVID-19 aşısı ve anestezi programı
   makalelerini rapora soktu. Artık sorgudaki ayırt edici terimlerden en az biri makalede geçmelidir; genel
   araştırma ve sohbet dolgu sözcükleri sayılmaz. İngilizce taramada 5 sorgunun 5'i yine 6'şar konu içi makale
   getirdi.

## 14. Bilinen sınırlamalar

- Çok ajan olgu kapsaması (0.56) tek ajandan (0.82) düşüktür; çok ajan doğrulanamayan olguyu öne sürmemeyi seçer.
  Zor çelişki vakalarında kapsama 0.22'dir.
- 3B modelde analist bazen değerleri yanlış okur (ör. 8.5 GW); çelişki mekanizması bunu olgu olarak değil çelişki
  olarak gösterir, ancak tamamen engellemez.
- OCR Türkçe karakterleri güvenilir tanımıyor.
- Injection tespitinde satır başı "System:" metni yanlış pozitif verebilir.
- EVREN canlı doğrulaması anahtar sağlanana kadar yapılamaz.
- qwen3:4b çok ajanda bağlamsız kısa ifadeler üretebiliyor ve 828 m / 829.8 m gibi yakın değerli çelişkileri
  kaçırabiliyor (§4.3).
- Model karşılaştırması tek koşudur; küçük kapsama farkları tekrarlı koşuyla doğrulanmalıdır.
- **Türkçe akademik arama:** Çekimli sözcükler ("Mikroplastiklerin") akademik veritabanlarında eşleşmiyor
  ("mikroplastik" sonuç veriyor). Türkçe soruyla akademik modda artık konu dışı makale gelmiyor, ancak hiç kaynak
  bulunamayabiliyor. Türkçe kök bulma veya İngilizce sorgu üretimi ayrı bir geliştirme konusudur.
- 3B planlayıcı zaman zaman konudan sapan alt sorular üretiyor ("…bilgi edinebilir miyim?", "kolesterol").
- "Yapay zekanın eğitimde kullanımı" gibi sorgularda "Yoğun bakımda yapay zekanın kullanımı" gibi kısmen konu dışı
  makaleler hâlâ geçebiliyor.

## 15. Rapor kalitesi düzeltmeleri (2026-12-21, kullanıcı raporları)

Kullanıcının uygulamada çalıştırdığı iki rapor ("Küçük dil modellerinin (SLM) bilgi damıtma … sınırları nelerdir?" ve
"istabul nerenin başkentidir") kaynak, iddia ve denetçi kararı düzeyinde incelendi. Not: bu iki koşu 20 Aralık'ta
başlatılmış eski bir sunucuda çalışmıştı; sorunlar güncel kodda da yeniden üretildi (aşağıdaki "önce" sütunu).

### 15.1 Bulunan kök nedenler

| Aşama | Hata (canlı örnek) | Düzeltme |
|---|---|---|
| Planlayıcı | Kısaltma tek başına arandı ("SLM'de bilgi damıtma" → Seçici Lazer Ergitme kaynakları); görev cümlesi sorgu oldu ("Faktörler hakkında araştırmalar yapmak" → SPSS faktör analizi, organ bağışı); asıl soru hiç aranmadı ("Türkiye'nin haritası") | `workflow/query_quality.py`: sorudaki kısaltma açılımı eklenir, görev/dolgu ifadeleri atılır, konusuz sorguya sorudaki konu eklenir, sorunun kendisi her zaman aranır; alt soruların hiçbiri soruyu kapsamıyorsa soru SQ1 olur; akademik ajan Türkçe soruda parantez içindeki İngilizce terimlerle ("knowledge distillation SLM") arar. Prompt: SQ1 doğrudan soru, yanlış önerme denetimi, soru dilinde yazım |
| Analist | Soru cümlesi iddiaya yapıştırıldı ("Küçük dil modellerinin … göstermesi için, eğitim şeffaflığını artırır"); alt soru iddia sayıldı ("…sınırlarının incelenmesi."); alıntıda olmayan ekler | Soru kalıbı sızıntısında iddia, aynı dildeyse alıntının kendisi olur, değilse alınmaz; alt soru yankıları ve sözcüklerinin yarısından fazlası alıntıda olmayan aynı dilli iddialar alınmaz |
| Denetçi | Kaynakta birebir geçen iddialar "yetersiz" (CoT damıtması, "İstanbul Roma, Bizans ve Osmanlı'ya başkentlik yaptı"); "Türkiye'nin başkenti Ankara'dır" kendi alıntısıyla "çelişiyor"; İngilizce/Endonezce gerekçe | Birebir aktarım kuralı (sayılar ve olumsuzluk dahil sözcüklerin alıntıda aynen bulunması) → destekli; ardından konu/dönem/tahmin kuralları yine uygulanır. Kendi alıntısıyla çelişki tutarsız sayılır. Prompt: yalnızca destek değerlendirilir. Rapor dilinde olmayan gerekçe karara uygun Türkçe sabit cümleyle değiştirilir |
| Çelişki | "1887'de başladı", "324 metre", "1889'da inşa edildi" yalnızca ortak özne ("Eyfel Kulesi") yüzünden çelişki | Özne dışındaki yüklem de örtüşmeli ve sayılar aynı türde olmalı (yıl ↔ metre çelişki değildir); 324 m ↔ 330 m hâlâ çelişki |
| Raporlayıcı | Canlı modda kısa yanıt yalnızca iddiaların art arda eklenmesiydi; İngilizce kaynakta bulgular "İngilizce kaynak: «…»" | İddialar denetimden sonra rapor diline çevrilir (sayı/kısaltma değişirse çeviri reddedilir; alıntı özgün dilde, özgün ifade notta). Model doğrudan yanıt yazar; her cümle atıf, sayı, sözcük ve dil denetiminden geçmezse atılır, hiçbiri geçmezse kanıt özeti kalır. Yerel modelde bu adımın hatası koşuyu "kısmi" veya "Yerel Yedek" yapmaz |
| Kaynak uygunluğu | "istabul" yazım hatası "Is Istanbul the Capital of Turkey? No…" kaynaklarını konu dışı saydırdı | Tek harflik yazım hatası toleransı |
| Kalite puanı | Asıl soruyu yanıtlamayan rapora 68/100 | Asıl soru (kapsamı en yüksek alt soru) yanıtsızsa not eklenir ve "Yüksek" etiketi verilmez |

### 15.2 Canlı önce / sonra (aynı 3 soru, qwen2.5:3b, ayrı veritabanı, gerçek Tavily + akademik API)

Web sonuçları ve 3B model koşudan koşuya değiştiği için sonra sütunu birden çok koşunun gözlemidir.

| Soru | Önce (güncel kod, değişiklik öncesi) | Sonra |
|---|---|---|
| SLM bilgi damıtma sınırları (hibrit) | 12 kaynağın 6'sı konu dışı (faktör analizi, organ bağışı, gaslighting, matematik testi); "…göstermesi için, eğitim şeffaflığını artırır" gibi bozuk ve kaynağın söylemediği bulgular | Konu dışı kaynak yok; 5 arXiv makalesi (yapılandırılmış CoT damıtması, DRAG, DistillER …) + Türkçe kaynaklar; bulgular Türkçe, alıntılar İngilizce. Yanıt hâlâ "sınırlar"ı doğrudan ele almıyor (kaynaklar ve 3B model) |
| istabul nerenin başkentidir | "İstanbul, Osmanlı İmparatorluğu'nun başkenti olmuştur"; alt soru "İstiklal Caddesi"; "Türkiye'nin başkenti Ankara'dır" yetersiz | "İstanbul başkent değildir [S4]. İstanbul, tarihsel olarak Bizans ve Osmanlı başkentidir [S4]." Bir koşu 3B analist çıktısı 4K bağlamda kesildiği için teknik hatayla durdu (önceden de var olan sınırlama) |
| Eyfel Kulesi ne zaman / kaç metre | 1887 / 324 m / 1889 sahte çelişkisi | "Eyfel Kulesi 1887 ile 1889 yılları arasında inşa edildi [S7]. Yüksekliği 324 metredir [S10]."; uydurma "330 metre" cümlesi denetimde atıldı |

### 15.3 K12 (aynı 23 vaka, aynı sabit kaynaklar, qwen2.5:3b)

| Çok ajan | Önce (§4.1 son) | Sonra |
|---|---|---|
| Doğru / yanlış / eşleşmeyen iddia | 22 / 0 / 1 | 23 / 0 / 2 |
| Olgu kapsamı (recall) | 0.556 | **0.644** |
| Kesinlik | 0.957 | 0.920 |
| Tuzak oranı | 0 | 0 |
| Çelişki işaretleme | 0.667 | 0.667 |
| Token / çağrı / ort. süre | 58,764 / 75 / 7.8 sn | 60,807 / 74 / 8.2 sn |

Eşleşmeyen 2 iddia: "Fleming, Florey ve Chain Nobel'i paylaştı" doğru fakat referanstaki 1945 yılını içermiyor;
"Perseverans … Mart'a ulaştı" ise 3B modelin "Mars" yerine "Mart" yazdığı gerçek bir hata. Yanlış iddia yok.
Tek ajan: kesinlik 0.929 → 0.964, kapsam 0.822 → 0.844, tuzak 0.036 → 0.036 (tek ajan yolu değişmedi; fark koşu
değişkenliği). Ara koşularda (q2, q3) çok ajan kapsamı 0.511 ve 0.667, çelişki işaretleme 0.667 ve 0.333 ölçüldü:
q3'te model Çin Seddi iddiasına "of China" ekledi ve önceden var olan "farklı özel ad = farklı varlık" kuralı çifti
eledi. Bu oynama sıcaklık 0.1 olan 3B modelin ifade değişkenliğidir; tek koşuluk farklar dikkatle yorumlanmalıdır.

### 15.4 7B model bu bilgisayarda

qwen2.5:7b (Q4_K_M, 4.7 GB) 4K bağlamla tamamen GPU'ya sığıyor (4.75 GB VRAM) ve saniyede ~55 token üretiyor.
§4.3'te K12 çok ajan kapsamı 0.622 (3B: 0.556), ortalama süre 15.5 sn (3B: 7.8 sn) ölçülmüştü. Varsayılan model
değiştirilmedi; seçim kullanıcıya aittir.

### 15.5 Kalan sınırlamalar

- 3B planlayıcı hâlâ yan alt sorular üretebiliyor ("İstanbul nerede yer alır?"); asıl soru artık her zaman aranıyor.
- Yanıt, kaynaklar soruyu doğrudan ele almıyorsa (SLM "sınırları") genel bulgularla kalabiliyor; kalite puanı
  bu durumda artık "Yüksek" vermiyor.
- 3B analistin yapılandırılmış çıktısı 4K bağlamda zaman zaman kesiliyor ve koşu teknik hatayla bitiyor.
- Çeviri 3B modelde akıcı olmayabiliyor; sayı ve kısaltma koruması denetleniyor, üslup denetlenmiyor.
- "yaklaşık 325 m" ile "324 m" çelişki olarak işaretlenebiliyor (yaklaşık değerler ayrıca ele alınmıyor).
