# P04 dönem projesi doğrulama raporu

18 Aralık 2026 · macOS ARM64 · Python 3.12.16 · Chrome

## Proje kapsamı

Paylaşılan listede P04 uygulama odaklı bir çok ajanlı araştırma asistanı. Excel yönergeleri kayıt sürecini tarif ediyor. Ayrıntılı puanlama anahtarı paylaşılmadığı için bu inceleme sunumda gösterilebilen işlevleri esas alıyor.

LangGraph içinde planlayıcı alt soruları üretir, araştırmacı kaynakları toplar, analist iddiaları çıkarır, doğrulayıcı alıntıları denetler ve raporlayıcı sonuçları birleştirir. İki ek düğüm takip aramasını ve kalite kontrolünü yönetir. Standart mod gerekirse ikinci tura geçer. Yedi düğümün tamamı bağımsız birer dil modeli değildir. FastAPI ilerlemeyi SSE ile iletir. SQLite araştırma, kaynak, metin parçası, iddia ve doğrulama ilişkilerini saklar.

## Test sonuçları

| Kontrol | Sonuç |
|---|---|
| Otomatik testler | 89 mevcut ve 22 yeni test geçti. app.py ve src için Python satır kapsamı %89. |
| Statik denetimler | Ruff, pip check ve node --check web/app.js geçti. |
| Demo | Kütüphane, çelişkili yemekhane verileri, iki dilli videolar, eksik tarih ve tekrar, sıfır sonuç. Beş senaryo × iki dil × iki derinlik ile 20/20 tamamlandı. Sıfır sonuçta kaynak sayısı 0. |
| Çıktılar | 20 koşum için JSON ayrıştırıldı, Markdown içeriği ve PDF sayfalarında metin bulundu. 22 kayıtlı ZIP arşivinde CRC hatası yok. |
| Chrome | 1366 ve 390 piksel genişlikte kütüphane demosu, rapor, kaynaklar, kanıt zinciri, süreç ve kalite, ayarlar ve sayfa yenileme denendi. Sayfa genişliğinde taşma veya JavaScript istisnası görülmedi. |
| SQLite | Geçici veritabanında integrity_check sonucu ok, foreign_key_check ihlal sayısı 0. |
| Hata yolları | Mevcut testler geçersiz soru, anahtar maskeleme, bütçe, sağlayıcı hataları, iptal, kayıt ve şema geçişlerini kapsıyor. |

## Canlı denemeler

EVREN ve Tavily ile kişisel geçmişten ayrı bir veritabanında çalışıldı. Her iki soruda da model zorunlu tutuldu. PDF, JSON ve Markdown uçları başarıyla yanıt verdi.

| Soru | Mod | Süre | Model / arama | Kaynak | Destekli bulgu | Eşleşen kanıt |
|---|---|---:|---:|---:|---:|---:|
| Python programlama dilinde sanal ortamların kullanım amacı nedir? | TR hızlı | 49,35 sn | 6 / 1 | 5 | 11 | 11/11 |
| How do Python lists and tuples differ in mutability and use as dictionary keys? | EN standart, SSE | 40,50 sn | 6 / 3 | 15 | 8 | 9/9 |

Nihai kanıtların metni SQLite içinde aynı araştırma, kaynak ve parça kimlikleriyle eşleştirildi. Bir bulgunun birden fazla kanıtı olabilir. İki koşumda da uygulama puanı 80/100, güvenilir sayılan kaynak oranı 0 çıktı. Bu puan doğruluk yüzdesi olarak sunulmamalı. Kaynakların tam sayfaları ve iddiaların bilimsel doğruluğu bağımsız bir uzman tarafından doğrulanmadı.

## K11 ve sunum

Sabit verili deneyde her yöntem 10 soruyu tamamladı. Tek ajan 10 iddiayı kabul etti, 7 alıntı eşleşti. Çok ajanlı sistem 6 iddiayı destekli buldu, incelenen 10 alıntı eşleşti. İkinci grupta 11 geçerli kaynak atfı bulunuyor. Ölçüm her iddia için ilk kanıtı veya başlangıç alıntısını kullanıyor. İnsan değerlendirmesi yapılmadı.

- **Slayt 2** — Tek ajan simülasyonu üç durumda alıntı alanını boş bırakıyor. Kaynakta bulunamayan üç uydurma alıntı üretildiği sonucuna varılamaz. Önerilen başlık “The simulated baseline supplied a matching quotation for 7 of 10 claims.” Alt metin “All citation IDs were valid, but three claims had no quotation.”
- **Slayt 8** — Sayılar yeniden üretildi. Model ve arama çağrıları simüle edildi. “These are simulated calls on ten fixed cases.” ifadesini ekleyin. İki canlı deneme yöntemler arası bir karşılaştırma oluşturmuyor.
- **Slayt 10** — “86 offline tests” ifadesini “111 automated tests” olarak güncelleyin. Planlanan bağımsız değerlendirmeyi gelecek çalışma olarak anlatın.

## Düzeltilen sorunlar

- Açıkça 0 bildirilen erişilebilir kaynak sayısı artık toplam kaynak sayısına dönüşmüyor.
- K11 puan dosyasında yalnızca JSON true, false ve null değerleri kabul ediliyor. Metin olarak yazılan “false” olumlu puan sayılmıyor. Belirtilmiş ama bulunamayan dosya hata veriyor.
- K11 komutundaki modülün iki kez yüklenmesi uyarısı giderildi. Çevrimdışı özet simülasyonun sınırını açıklıyor.
- Web testleri dışarıdan tanımlı P04_DB_PATH değerinden ve başlangıçta kişisel veritabanının açılmasından yalıtıldı.

## Sunum provası

1. Proje kökünde `./run_app.sh` çalıştırın ve `http://127.0.0.1:8000` adresini açın.
2. Demo, Türkçe ve Standart seçenekleriyle kütüphane örneğini başlatın. Hafta sonu ziyaretlerinin 100’den 120’ye çıkmasının %20 artış olduğunu ve iki katına çıkma iddiasının reddedildiğini kanıt zincirinde gösterin.
3. Kaynak metnini açın, süreç sekmesinden ajan geçişlerini gösterin, PDF indirin ve geçmişten aynı raporu yeniden açın.
4. Canlı modu ayrıca gösterirken sağlayıcı gecikmesi için zaman ayırın. Demo sabit örnekler kullanır. API anahtarlarını ve .env içeriğini ekrana yansıtmayın.

## Tekrarlama

```bash
source .venv/bin/activate
python -m pip check
ruff check src tests app.py
node --check web/app.js
python -m pytest -q
PYTHONPATH=src python -m p04_research.eval.runner --mode offline --output-dir "$(mktemp -d)"
```

Windows, Linux, Safari, fiziksel telefon, büyük eşzamanlı yük ve uzun süreli kesinti senaryoları bu incelemede çalıştırılmadı. Canlı sağlayıcıların süreleri ve yanıtları değişebilir.
