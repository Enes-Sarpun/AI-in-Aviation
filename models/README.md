# Teknofest - Havacılıkta Yapay Zeka | Modeller

## Proje Yapısı

```
models/
├── Albumentations/          # Veri artırma scriptleri
├── OWL-ViT/                 # Görev 3: BLIP + OWLv2 ile referans nesne eşleme
├── ORB-SLAM3/               # Görev 2: ön işleme katmanı + ORB-SLAM3 (kendi README'si var)
├── tests/                   # Birim testleri
│
├── pipeline/                # Ana çalışma zamanı pipeline (YOLO + BoT-SORT + RAFT)
│   ├── config.py            # Tüm ayarlar (eşikler, class ID'ler, sunucu URL)
│   ├── botsort_raft.yaml    # BoT-SORT ayarı (kamera telafisi RAFT'tan)
│   ├── main_tracking.py     # Giriş noktası: kare klasörü veya video işle
│   ├── requirements.txt     # pip bağımlılıkları
│   ├── src/
│   │   ├── detector.py          # YOLO + BoT-SORT takip
│   │   ├── raft_flow.py         # RAFT optik akış (GPU) / Farneback (CPU)
│   │   ├── ego_motion.py        # Yoğun akıştan kamera hareketi, BoT-SORT telafisi
│   │   ├── tracker.py           # Ana orchestrator
│   │   ├── motion_analyzer.py   # Hareketli/hareketsiz analizi
│   │   ├── landing_analyzer.py  # İniş uygunluğu: IoU denetimi + PatchCore
│   │   ├── output_formatter.py  # Teknofest JSON çıktısı
│   │   ├── position_estimator.py     # Görev 2: ORB-SLAM3 köprüsü, metreye çevirme
│   │   └── translation_estimator.py  # ORB-SLAM3 yokken kaba öteleme tahmini
│   └── weights/
│       ├── best.pt              # Eğitilmiş YOLO ağırlığı (buraya koy)
│       └── patchcore_bank.pt    # build_patchcore_bank.py üretir
│
└── training/                # Eğitim altyapısı
    ├── data/                # Ham veri seti
    │   ├── Images/          # .webp görüntüler
    │   └── Annotations/     # Pascal VOC XML etiketler
    ├── Teknofest_1.ipynb    # ← Eğitim notebook'u (arkadaşının görevi)
    ├── visdrone_to_voc.py   # VisDrone → VOC XML (data/ altına ekler)
    ├── prepare_dataset.py   # VOC XML → YOLO TXT, %70/15/15 bölme
    ├── build_patchcore_bank.py  # PatchCore bellek bankası
    ├── train.py             # YOLO eğitim scripti (CLI)
    ├── visualize_test.py    # Görsel test: bbox + hareket/iniş badge'leri
    └── data.yaml            # Dataset konfigürasyonu (prepare_dataset.py üretir)
```

---

## Hızlı Başlangıç

### 1. Dataset Hazırla
```bash
cd training
# İsteğe bağlı: VisDrone karelerini ekle
python visdrone_to_voc.py --src yol/VisDrone2019-DET-train --limit 2000

# İsteğe bağlı: hava koşulu artırma
python ../Albumentations/src/albumentation.py --input data/Images --output ../Albumentations/data/augmented

python prepare_dataset.py --augmented ../Albumentations/data/augmented
```
→ `training/dataset/` altında `train/`, `val/`, `test/` oluşur (%70/15/15). Bir karenin artırılmış kopyaları orijinaliyle aynı bölüme gider.

### 2. Eğit
```bash
python train.py --cls_pw 0.5   # nadir sınıf telafisi: 0 = kapalı, 1 = tam ters-frekans
```
→ En iyi ağırlık otomatik olarak `pipeline/weights/best.pt`'ye kopyalanır.

**Veya:** `Teknofest_1.ipynb` ile eğit, sonra `best.pt`'yi `pipeline/weights/` altına koy.

### 3. PatchCore Bankasını Oluştur
```bash
python build_patchcore_bank.py
```
→ Etiketlerde "İnilebilir = true" olan UAP/UAİ alanlarından `pipeline/weights/patchcore_bank.pt` üretilir.

### 4. Pipeline'ı Test Et
```bash
cd pipeline
python main_tracking.py --frames ../training/data/Images --limit 30
```

### 5. Görsel Test
```bash
cd training
python visualize_test.py --start 1272 --limit 50 --save
```
→ `training/viz_output/` altında annotated JPG'ler üretilir.

---

## Sınıf Haritası

| ID | Sınıf  | Renk  | Durum Bilgisi         |
|----|--------|-------|-----------------------|
| 0  | Taşıt  | Mavi  | HAREKET / DURUYOR     |
| 1  | İnsan  | Yeşil | —                     |
| 2  | UAP    | Turuncu | İNİLEBİLİR / İNİLEMEZ |
| 3  | UAİ    | Mor   | İNİLEBİLİR / İNİLEMEZ |

---

## Pipeline Bileşenleri

| Modül | Görev |
|---|---|
| YOLO + BoT-SORT | Gerçek zamanlı tespit + çoklu nesne takibi |
| RAFT Optik Akış | GPU'da hassas hareket vektörleri; CPU'da Farneback yedek |
| Kamera Telafisi | RAFT akışından dönme, ölçek ve öteleme; BoT-SORT ve hareket analizi kullanır |
| Hareket Analizi | Kamera hareketi çıkarılmış akışla gerçek nesne hareketini ayırır |
| İniş Denetimi | Önce Taşıt/İnsan ile IoU, sonra PatchCore anomali tespiti |
| Pozisyon | ORB-SLAM3 derlenmişse metrik konum, değilse kaba öteleme |
| Çıktı Formatlayıcı | Teknofest sunucu formatında JSON payload |