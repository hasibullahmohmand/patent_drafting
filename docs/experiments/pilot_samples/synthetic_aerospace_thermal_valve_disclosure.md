# Buluş Bildirim Formu — Sentetik Pilot Belgesi (Açık / Gizli Olmayan Örnek)

**Belge Türü:** Sentetik Havacılık / Endüstriyel Termal Kontrol Sistemi Buluş Bildirimi  
**Gizlilik Sınıfı:** Açık Sentetik Pilot Verisi (TUSAŞ veya DaVinci gizli verisi içermez)  
**Teknik Alan:** Havacılık yakıt ve hidrolik hatlarında aktif termal basınç dengeleme sistemleri

## 1. Teknik Problem

Yüksek irtifa uçuşlarında yakıt ve hidrolik hatlarında ani sıcaklık düşüşleri ve basınç dalgalanmaları meydana gelmektedir. Mevcut pasif çek valfler belirli bir eşik basıncında mekanik olarak açılmakta, ancak hat sıcaklığındaki hızlı değişimlere göre akış kesitini dinamik biçimde ayarlayamamaktadır. Bu durum soğuk çalıştırma sırasında basınç kaybına ve hat yorulmasına yol açmaktadır.

## 2. Buluşun Teknik Yapısı ve Unsurları

Buluş, bir yakıt hattında termal genleşmeyi ve akış basıncını birlikte dengeleyen bir aktif termal basınç dengeleme düzeneği ile ilgilidir.

- **Gövde (10):** Alüminyum alaşımdan üretilmiş olup, giriş portu ve çıkış portu arasında ana akış kanalını barındırır.
- **Sıcaklık Sensörü (20):** Gövde (10) içerisindeki ana akış kanalına doğrudan bağlıdır ve yakıt sıcaklığını -55 °C ile +125 °C aralığında ölçer.
- **Basınç Sensörü (30):** Giriş portu tarafında konumlandırılmış olup, hat basıncını 0 bar ile 40 bar aralığında ölçer.
- **Oransal Valf (40):** Gövde (10) içerisindeki ana akış kanalında yer alır ve akış kesitini kademesiz olarak değiştirir.
- **Kontrol Ünitesi (50):** Sıcaklık sensörü (20) ve basınç sensörü (30) ile elektriksel olarak bağlıdır; ölçülen sıcaklık ve basınç verilerini işleyerek oransal valf (40) için tahrik sinyali üretir.
- **Tahrik Mekanizması (60):** Kontrol ünitesi (50) tarafından üretilen tahrik sinyali ile oransal valf (40) konumunu ayarlar.

## 3. Çalışma Prensibi ve Süreç Adımları

1. Sıcaklık sensörü (20) akışkanın anlık sıcaklığını ölçer ve kontrol ünitesine (50) iletir.
2. Basınç sensörü (30) giriş portundaki anlık basıncı ölçer ve kontrol ünitesine (50) iletir.
3. Kontrol ünitesi (50), sıcaklık ve basınç değerlerini referans çalışma haritası ile karşılaştırarak gerekli valf açıklığını hesaplar.
4. Tahrik mekanizması (60), oransal valf (40) açıklığını ayarlayarak çıkış portundaki basıncı hedef aralıkta sabit tutar.

## 4. Alternatif Uygulamalar ve Eksik/Açık Noktalar

Alternatif bir uygulamada tahrik mekanizması (60) elektromanyetik bobin yerine piezoelektrik eyleyici olarak gerçekleştirilebilir.  
Not: Acil durum enerji kesintisi halinde oransal valf (40) emniyet konumu (normalde açık veya normalde kapalı) henüz belirlenmemiştir ve uzman kararı gerektirmektedir.

## 5. Teknik Etki

Sıcaklık ve basınç verilerinin birlikte işlenmesi sayesinde soğuk çalıştırma sırasında basınç dalgalanmaları azaltılmakta ve yakıt hattının çalışma kararlılığı artırılmaktadır.
