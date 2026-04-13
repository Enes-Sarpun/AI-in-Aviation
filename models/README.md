# 🤖 Kullanılan Modeller (`/models`)

Bu klasör, projenin temelini oluşturan yapay zeka mimarilerinin tanımlarını içerir.

## 📋 Model Listesi
1. **YOLO (Nesne Tespiti):** Ana görevdeki nesnelerin (araç, insan vb.) tespiti için kullanılır.
2. **ORB-SLAM + Özellik Artırıcı (Konum Kestirimi):** Konum belirleme algoritmasıdır. Deniz gibi takibi zor yüzeylerde çalışabilmesi için üzerine özel "Özellik Artırıcı" katman eklenmiştir.
3. **CNN (Sınıflandırma):** Hedeflerin detaylı sınıflandırılması için kullanılan derin öğrenme modelidir.

## 📤 Dosyalar Nasıl Yüklenir?
1. Bilgisayarındaki model konfigürasyon (YAML veya Python) dosyalarını seç.
2. GitHub'da bu klasöre gel ve "Add file -> Upload files" diyerek sürükle.
3. *Not: Büyük boyutlu eğitim dosyalarını (.pt, .weights) buraya yüklemek yerine Drive linki olarak README'ye ekle.*