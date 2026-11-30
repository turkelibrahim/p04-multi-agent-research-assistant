# Öncesi ve sonrası

Bu belge, Fevzi Samed ÜNAL'ın (`@samedunal`) [PR #1](https://github.com/turkelibrahim/p04-multi-agent-research-assistant/pull/1) ile sunduğu katkıları özetler. Başlangıç noktası ana deponun `937ee41` commit'idir.

Karşılaştırma iki sürümde de aynı **Kampüs Kütüphanesi Pilotu** sorusuyla, Türkçe ve Standart Demo modunda yapıldı. Her sürüm ayrı bir yerel veritabanı kullandı.

## Ana ekran

| Önce | Sonra |
|---|---|
| ![Önceki ana ekran](gorseller/once-ana-ekran.png) | ![Yeni ana ekran](gorseller/sonra-ana-ekran.png) |

## Araştırma raporu

| Önce | Sonra |
|---|---|
| ![Önceki demo raporu](gorseller/once-rapor.png) | ![Yeni demo raporu](gorseller/sonra-rapor.png) |

## Yeni çalışma ekranları

| Kaynaklar | Kanıt zinciri |
|---|---|
| ![Kaynaklar ve kaynak ayrıntıları](gorseller/sonra-kaynaklar.png) | ![İddialar ve kanıt adımları](gorseller/sonra-kanit-zinciri.png) |

| Süreç ve kalite | Ayarlar |
|---|---|
| ![Ajan süreleri, arama turları ve kalite puanı](gorseller/sonra-surec-ve-kalite.png) | ![Bağlantı ve araştırma ayarları](gorseller/sonra-ayarlar.png) |

## Katkı dökümü

| Alan | Bu PR ile gelen değişiklikler |
|---|---|
| **Model sağlayıcısı** | EVREN bağlantısı, model kataloğu ve otomatik model seçimi. Yoğunlukta bekleme veya model değiştirme. Şartları inceleme ve onaylama, bağlantı testi, yedek motor politikası. Önceki sağlayıcının bağımlılığı kaldırıldı. |
| **Araştırma akışı** | Paralel analist ve denetçi çalışması, çağrı ve süre bütçeleri, koşullu ikinci tur, canlı ilerleme, durdurma ve bağlantı koptuğunda koşum kimliğiyle yeniden bağlanma. |
| **Soru ve kaynak seçimi** | Konu çıkarımı, ayrıntı isteği tespiti, daha odaklı sorgular, kaynak türleri ve ilgililik değerlendirmesi. Tavily için tercih edilen ve hariç tutulan alan adları, tarih aralığı ve kaynak önceliği. |
| **Kanıt ve kalite** | Birebir alıntı ve kaynak kimliği denetimi, aynı olguya ait bağımsız kanıtların birleştirilmesi, alıntının dilinin korunması, alt soru dağılımı ve kalite puanının gerekçeleri. |
| **Rapor** | Kısa yanıt, temel bilgiler, zaman çizelgesi, alt sorular, çelişkiler, sınırlılıklar ve kaynakça. Atıflar, izlenebilir alıntılar, takip soruları ve ilgili konulardan türeyen araştırmalar. |
| **Çalışma alanı** | Hash tabanlı gezinme, Türkçe ve İngilizce ekranlar, arama yapılabilen geçmiş, gelişmiş seçenekler, kaynak tablosu ve filtreleri, kanıt zinciri, süreç ve kalite sekmesi, mobil düzen ve klavye erişimi. |
| **Ayarlar ve veri** | SQLite ayarları ve güvenli şema göçleri, maskeli anahtar alanları, araştırma bütçeleri, model ve dil varsayılanları, geçmişi ZIP olarak indirme ve onaylı silme. |
| **Dışa aktarma ve tasarım** | Zenginleştirilmiş Markdown ve PDF, ham JSON, kaynakçayı kopyalama, özgün logo ve sekme simgeleri. macOS ve Linux başlatma adımları, PDF yazı tipi desteği. |
| **Doğrulama** | 86 ağsız test, Ruff kontrolü ve iki sürümün aynı demo sorusuyla tarayıcıda karşılaştırılması. |

Mevcut rapor bağlamında takip sorularını yeni araştırma oluşturmadan yanıtlama çalışması [issue #2](https://github.com/turkelibrahim/p04-multi-agent-research-assistant/issues/2) kapsamında takip ediliyor.
