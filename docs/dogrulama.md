# Araştırma asistanı doğrulama raporu

22 Aralık 2026 · macOS · Python 3.12 · Chrome

## Kapsam

Sol menüde Yeni araştırma ve Ayarlar bulunur. Geçmiş araması ve rapor sekmeleri korunur.
Web, Akademik ve Hibrit kapsamları araştırma formunda seçilir. Değerlendirme terminalden
veya API üzerinden yapılır. Yükleme, OCR ve belge arama kaldırıldı. Eski kullanıcı verileri silinmedi.
LLM bağlantı ayarları değiştirilmedi.

## Sunum öncesi kontrol · 22 Aralık 2026

Testler ayrı veritabanlarında yürütüldü. Mevcut kullanıcı veritabanı salt okunur bütünlük
kontrolünden geçti. SQLite yabancı anahtar ihlali bulunmadı.

| Kontrol | Sonuç |
|---|---|
| Otomatik testler | 258 geçti. Ortam anahtarı gerektiren EVREN testi ayrı çalıştırıldı ve geçti. |
| Statik kontroller | Ruff, pip check, JavaScript sözdizimi ve Git boşluk denetimi geçti. |
| Demo | 5 senaryo × 2 dil × 2 derinlik ile 20 araştırma tamamlandı. |
| Dosyalar | 20 raporda JSON, Markdown, APA ve IEEE biçimlerinde akademik Markdown, DOCX ve PDF olmak üzere 160 çıktı okundu. Geçmiş ZIP bütünlüğü geçti. |
| Chrome | İki tema, 360–1440 piksel form düzeni, plan onayı, 8 rapor sekmesi, sohbet, etiketler, indirme, silme ve silmeyi iptal etme denendi. |
| Arka plan | Ayarlar'a erken ve geç geçiş ile olay akışının kesilmesi denendi. Üçünde de aynı rapora ulaşıldı. |
| Kısa yük denemesi | 6 eşzamanlı istemciyle 30 farklı demo kaydı oluşturuldu ve geri okundu. |
| K11 | Çevrimdışı simülasyonda iki yöntem de 10/10 vakayı bitirdi. |

Canlı hızlı araştırmalar ilk denemede beşer kaynakla tamamlandı. Web 31,1 saniye,
Hibrit 76,7 saniye, Akademik 46,8 saniye sürdü. Bunlar tekil sürelerdir.
Tüm yanıtlar bağımsız doğruluk incelemesinden geçirilmedi.

### Düzeltilen sorunlar ve sınırlar

- Geciken sohbet yanıtı açık Kaynaklar sekmesinin içeriğini değiştiriyordu.
  Düzeltme geciktirilmiş yanıtla Chrome'da tekrar sınandı.
- Bir web araştırmasında 330 metre ölçüsünü tek başına bildiren bir alıntı, yılı da
  destekliyormuş gibi değerlendirilmişti. İlk yanıt [resmî zaman çizelgesiyle](https://www.toureiffel.paris/en/news/history-and-culture/300-330-meters-story-towers-height)
  uyuşmuyordu. Yıl ve değeri birlikte desteklemeyen alıntılar artık bu tür iddialar için
  bağımsız doğrulama sayılmıyor. Tek haber veya blog kaynağına dayanan bu tür iddialar
  yetersiz kanıt olarak ayrılıyor. Geçmişteki yapı ölçülerinin güncel gibi sunulmasına
  karşı ek bir dil kontrolü var. Kayıtlı örnek yeniden denetlendi.
- Web sorusunun canlı tekrarında hatalı yıl kısa yanıtta yer almadı, güncel yükseklik
  de eksik kaldı. Kontroller metinsel kurallara dayandığından canlı yanıtlar için
  kaynak incelemesi gerekir. Eski kayıtlar otomatik olarak yeniden değerlendirilmez.
- Yerel LLM, tam canlı K12 ve uzun süreli yük testi bu turda çalıştırılmadı.

### Sunum akışı

Demo modunda **Kampüs Kütüphanesi Pilotu (Karşı Kanıt & 2. Tur)** örneğini Türkçe
ve Standart derinlikte seçin. Planı onaylayın. Raporda Kanıt zinciri ve Doğrulama
sekmelerini açın, ardından PDF indirin. Bu senaryo kurgu verilerle çevrimdışı çalışır.

## Önceki sürümün sonuçları

| Kontrol | Sonuç |
|---|---|
| Python testleri | 255 geçti. Ortam anahtarı gerektiren EVREN testi ayrıca çalıştırıldı ve geçti. |
| Statik kontroller | Ruff, JavaScript sözdizimi ve Git boşluk denetimi geçti. |
| Chrome | 360, 390 ve 1280 pikselde araştırma formu ve ayarlarda yatay taşma görülmedi. Plan onayı ve sekiz rapor sekmesi tarayıcı hatası vermedi. |
| Canlı hızlı akademik araştırma | 115,0 saniye, 5 kaynak, 14.282 token |
| Canlı hızlı hibrit araştırma | 85,1 saniye, 5 kaynak, 12.911 token |
| K11 çevrimdışı karşılaştırma | Her yöntem 10/10 vaka tamamladı. Alıntı eşleşmesi tek ajanda 7/10, çok ajanda 9/9. |
| Kısa yük testi | 6 eşzamanlı istemciyle 30 demo araştırması yaklaşık 1,19 saniyede kaydedildi ve geri okundu. |
| Yeniden başlatma | Tarayıcıdaki örnek dahil 31 kayıt okundu. SQLite bütünlük denetimi başarılı, yabancı anahtar ihlali yok. |

K11 simülasyonu gerçek model başarısını ölçmez. Canlı denemelerde aynı İngilizce soru kullanıldı.
Hizmet gecikmeleri değişebileceği için bu iki süre performans kazancının kanıtı olarak kullanılamaz.
Yük testi uzun süreli dayanıklılığı veya canlı servis kapasitesini ölçmez.

## Kanıt hazırlama

Aynı kaynağa ait 100 parçalık örnekte 20 tekrar vardı. Zorunlu alıntı kimlikleri korunarak
tekrarlar çıkarıldı. Önceki sürümle karşılaştırıldığında cl100k_base sayımı 13.035'ten
10.435'e düştü. On çağrılık üç ölçümün en hızlı grubunda çağrı başına hazırlık süresi
8,90 ms'den 0,46 ms'ye düştü. Ölçüm yalnızca JSON girdisinin hazırlanmasını kapsar.
Tekrarsız araştırmalarda aynı token tasarrufu beklenmemelidir.

## Tekrar çalıştırma

Proje kökünde sanal ortamı etkinleştirdikten sonra aşağıdaki komutlar kullanılabilir.

```bash
python -m pytest -q -rs
ruff check .
node --check web/app.js
node --check web/academic.js
PYTHONPATH=src python -m p04_research.eval.runner --mode offline
```

EVREN testi için anahtarın süreç ortamında bulunması gerekir. Geçersiz vaka seçimi
kayıt oluşturmaz. Olmayan araştırmanın etiketlerine erişim HTTP 404 döndürür.
Semantic Scholar hız sınırı, dış servise yük oluşturmadan sahte HTTP yanıtlarıyla sınandı.
