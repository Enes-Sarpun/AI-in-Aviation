# Teknofest - Havacılıkta Yapay Zeka | Birinci Görev

## Proje Yapısı

```
models/
├── Albumentations/          # Veri artırma scriptleri
├── OWL-ViT/                 # OWL-ViT tabanlı tespit deneyleri (GitHub'dan çekeceksin)
│
├── pipeline/                # Ana çalışma zamanı pipeline (YOLO + BoT-SORT + RAFT)
│   ├── config.py            # Tüm ayarlar (eşikler, class ID'ler, sunucu URL)
│   ├── main_tracking.py     # Giriş noktası: kare klasörü veya video işle
│   ├── requirements.txt     # pip bağımlılıkları
│   ├── src/
│   │   ├── detector.py          # YOLO + BoT-SORT takip
│   │   ├── raft_flow.py         # RAFT optik akış (GPU) / Farneback (CPU)
│   │   ├── tracker.py           # Ana orchestrator
│   │   ├── motion_analyzer.py   # Hareketli/hareketsiz analizi
│   │   ├── landing_analyzer.py  # İniş alanı anomali tespiti (PatchCore)
│   │   ├── output_formatter.py  # Teknofest JSON çıktısı
│   │   └── translation_estimator.py  # Kamera öteleme tahmini
│   └── weights/
│       └── best.pt          # Eğitilmiş YOLO ağırlığı (buraya koy)
│
└── training/                # Eğitim altyapısı
    ├── data/                # Ham veri seti
    │   ├── Images/          # .webp görüntüler
    │   └── Annotations/     # Pascal VOC XML etiketler
    ├── Teknofest_1.ipynb    # ← Eğitim notebook'u (arkadaşının görevi)
    ├── prepare_dataset.py   # VOC XML → YOLO TXT dönüştürücü
    ├── train.py             # YOLO eğitim scripti (CLI)
    ├── visualize_test.py    # Görsel test: bbox + hareket/iniş badge'leri
    └── data.yaml            # Dataset konfigürasyonu (prepare_dataset.py üretir)
```

---

## Hızlı Başlangıç

### 1. Dataset Hazırla
```bash
cd training
python prepare_dataset.py
```
→ `training/dataset/train/` ve `training/dataset/val/` oluşur.

### 2. Eğit
```bash
python train.py --cls_pw "1,1,4,4"   # UAP/UAİ nadir ise 4x ağırlık
```
→ En iyi ağırlık otomatik olarak `pipeline/weights/best.pt`'ye kopyalanır.

**Veya:** `Teknofest_1.ipynb` ile eğit, sonra `best.pt`'yi `pipeline/weights/` altına koy.

### 3. Pipeline'ı Test Et
```bash
cd pipeline
python main_tracking.py --frames ../training/data/Images --limit 30
```

### 4. Görsel Test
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
| Hareket Analizi | Kamera ego-motion'ı çıkararak gerçek nesne hareketini ayırır |
| PatchCore | UAP/UAİ iniş alanı anomali tespiti (bellek bankası fit edilmeli) |
| Çıktı Formatlayıcı | Teknofest sunucu formatında JSON payload |