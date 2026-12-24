# Sistem Mimarisi

Ön Tasarım Raporu'ndaki (ÖTR) mimarinin koddaki karşılığı.

## Görev 1: Nesne Tespiti

```mermaid
flowchart TD
    A([Kare]) --> B[RAFT optik akış<br/>kamera hareketi kestirimi]
    B --> C[YOLO tespiti]
    C --> D{BoT-SORT:<br/>eşleşme var mı?}
    B -- kamera telafisi --> D
    D -- evet --> E[İzi güncelle]
    D -- hayır --> F[Yeni iz ekle]
    E --> G[Taşıt: kameradan arındırılmış akış<br/>hareketli / hareketsiz]
    F --> G
    E --> H{UAP/UAİ:<br/>engelle çakışma var mı?}
    F --> H
    H -- evet --> K[İnilemez]
    H -- hayır --> I{PatchCore:<br/>anomali var mı?}
    I -- evet --> K
    I -- hayır --> L[İnilebilir]
    G --> M([JSON çıktı])
    K --> M
    L --> M
```

| ÖTR | Bileşen | Dosya |
|---|---|---|
| 3.1 | %70/15/15 bölme, artırılmış karelerin eklenmesi | `models/training/prepare_dataset.py` |
| 3.1 | VisDrone aktarımı | `models/training/visdrone_to_voc.py` |
| 3.1 | Kar, yağmur, sis, karanlık | `models/Albumentations/src/albumentation.py` |
| 3.2.1 | YOLO + BoT-SORT | `models/pipeline/src/detector.py`, `botsort_raft.yaml` |
| 4.1 | GMC yerine RAFT yoğun akışı | `models/pipeline/src/ego_motion.py`, `raft_flow.py` |
| 4.1 | Hareketli / hareketsiz kararı | `models/pipeline/src/motion_analyzer.py` |
| 4.1 | IoU denetimi + PatchCore | `models/pipeline/src/landing_analyzer.py` |
| 4.1 | PatchCore bankası | `models/training/build_patchcore_bank.py` |

**Notlar**

- GPU yoksa RAFT yerine Farneback akışı kullanılır. Kareler arası büyük kaymada (deneyde 640 piksellik karede 92 piksel) Farneback kamera hareketini bulamadı, RAFT 1 pikselden küçük hatayla buldu. Yarışma ortamında GPU önerilir.
- PatchCore bankası (`weights/patchcore_bank.pt`) oluşturulmadıysa kenar yoğunluğuna bakan basit bir yedek çalışır. Rapordaki davranış için bankanın oluşturulması gerekir.

## Görev 2: Pozisyon Tahmini

```mermaid
flowchart TD
    A([Kare]) --> B[Kalite analizi<br/>ortalama, std sapma, Laplacian varyansı]
    B --> C{Düşük kontrast mı?}
    C -- evet --> D[CLAHE<br/>şiddet kalite skoruna bağlı]
    C -- hayır --> E[Ham kare]
    D --> F[Deniz yüzeyi segmentasyonu]
    E --> F
    F --> G[ORB-SLAM3]
    G --> H{Takip kaybı var mı?}
    H -- evet --> I[Çoklu harita:<br/>yeni harita, sonra birleştirme]
    H -- hayır --> J[Metreye çevirme]
    I --> J
    J --> K([x, y, z])
```

| ÖTR | Bileşen | Dosya |
|---|---|---|
| 4.2 | Dinamik Çerçeve Kalite Analizi | `models/ORB-SLAM3/include/frame_quality.hpp` |
| 4.2 | Adaptif CLAHE | `models/ORB-SLAM3/include/adaptive_clahe.hpp` |
| 6.2 | Deniz yüzeyi segmentasyonu | `models/ORB-SLAM3/include/sea_segmentation.hpp` |
| 3.2.2 | Debug Overlay Render | `models/ORB-SLAM3/include/debug_overlay.hpp` |
| 3.2.2 | ORB-SLAM3 programı, çoklu harita | `models/ORB-SLAM3/src/mono_teknofest.cc` |
| 3.2.2 | Metreye çevirme, takip kaybı yönetimi | `models/pipeline/src/position_estimator.py` |

Ölü hesap ekstrapolasyonu raporda sonraki adım olarak geçer ve henüz yoktur: takip kaybında son güvenilir konum korunur.

## Görev 3: Görüntü Eşleme

```mermaid
flowchart TD
    A([Referans görsel]) --> B[BLIP: İngilizce açıklama]
    B --> C[Metin bellekte tutulur]
    D([Drone karesi]) --> E[OWLv2 çıkarımı]
    C --> E
    E --> F{Skor > %35 mi?}
    F -- evet --> G([Koordinatlar])
    F -- hayır --> H([Hedef bulunamadı])
```

| ÖTR | Bileşen | Dosya |
|---|---|---|
| 3.2.3 | BLIP + OWLv2 | `models/OWL-ViT/OWL-ViT.py` |
| 3.3 | Eşik ve model ayarları | `models/OWL-ViT/config_owl.py` |

Raporun ardından referans görsel de OWLv2'ye doğrudan sorgu olarak eklendi. Karar metin skoruna göre verilir; görsel sorgu yalnızca teyit eder.

## Model Seçimi

| Seçilen | Karşılaştırılan | Gerekçe |
|---|---|---|
| YOLO | Faster R-CNN, SSD | Tek adımda tespit, düşük gecikme, küçük nesnelerde başarı |
| ORB-SLAM3 | ORB-SLAM2, SVO, VINS-Fusion | Tablo 3'teki 9 EuRoC sekansının 5'inde tek başına en düşük hata, 1'inde eşit; çoklu harita desteği |
| OWLv2 | SIFT, SURF, YOLO | Sıfır atım tespit; RGB/termal ve irtifa farkına dayanıklılık |
