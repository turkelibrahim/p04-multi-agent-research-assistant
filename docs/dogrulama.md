# Araştırma asistanı doğrulama raporu

22 Aralık 2026 · macOS · Python 3.12 · Chrome

## Kapsam

Sol menüde Yeni araştırma ve Ayarlar bulunur. Geçmiş araması ve rapor sekmeleri korunur.
Web, Akademik ve Hibrit kapsamları araştırma formunda seçilir. Değerlendirme terminalden
veya API üzerinden yapılır. Yükleme, OCR ve belge arama kaldırıldı. Eski kullanıcı verileri silinmedi.
LLM bağlantı ayarları değiştirilmedi.

## Sonuçlar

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
