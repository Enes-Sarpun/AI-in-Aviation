<p align="center">
  <img src="docs/images/banner.svg" alt="Şahin Gözü: İHA kamerasından tespit, konum ve eşleme" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/TEKNOFEST-2026-c8402f?style=flat-square" alt="TEKNOFEST 2026">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/C++-14-00599C?style=flat-square&logo=cplusplus&logoColor=white" alt="C++14">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/ORB--SLAM3-2b7a62?style=flat-square" alt="ORB-SLAM3">
</p>

<p align="center">
  <a href="#-üç-görev-tek-kamera">Görevler</a> ·
  <a href="#-nasıl-çalışır">Mimari</a> ·
  <a href="#-sonuçlar">Sonuçlar</a> ·
  <a href="#-başlangıç">Başlangıç</a> ·
  <a href="#-veri-seti">Veri seti</a> ·
  <a href="#-depo-yapısı">Depo yapısı</a> ·
  <a href="#-kaynakça">Kaynakça</a>
</p>

Bu depo, **from Duzce import University** takımının TEKNOFEST 2026 Havacılıkta Yapay Zeka yarışması için geliştirdiği Şahin Gözü projesinin kaynak kodlarını, model mimarilerini ve dokümantasyonunu içerir. Sistem, zorlu hava ve zemin koşullarında uçan bir İHA'nın kamera görüntüsüyle çalışır.

## 🎯 Üç Görev, Tek Kamera

| | Görev | Yaklaşım | Kod |
|:---:|---|---|---|
| 🚗 | **Nesne tespiti**<br/>Taşıt, İnsan, UAP, UAİ | YOLO + BoT-SORT + RAFT, iniş alanı için IoU + PatchCore | [`models/pipeline`](models/pipeline) |
| 🧭 | **Pozisyon tahmini**<br/>GPS olmadan x, y, z | Adaptif ön işleme + ORB-SLAM3 | [`models/ORB-SLAM3`](models/ORB-SLAM3) |
| 🔍 | **Görüntü eşleme**<br/>Referans nesneyi karede bulma | BLIP + OWLv2 (OWL-ViT2) | [`models/OWL-ViT`](models/OWL-ViT) |

### Bizi farklı kılan ne?

- **Yoğun akışla kamera telafisi.** BoT-SORT'un seyrek noktalara dayanan telafisi yerine RAFT'ın yoğun optik akışı kullanılır. İHA dönerken veya alçalırken duran araç "hareketli" sayılmaz.
- **İki aşamalı iniş denetimi.** Önce IoU, alanın üstündeki taşıt ve insanı yakalar. Ardından PatchCore, eğitim setinde hiç olmayan cisimleri arar.
- **Kareye göre ön işleme.** Her karenin kalitesi ölçülür; CLAHE yalnızca düşük kontrastta çalışır. Deniz yüzeyi maskelenir, dalgalar SLAM'i yanıltmaz.
- **Metin yazmadan arama.** BLIP referans görseli kendisi tarif eder, OWLv2 o tarifle nesneyi arar.

## 🔧 Nasıl Çalışır

```mermaid
flowchart LR
    K([📷 İHA karesi]) --> A
    K --> B
    K --> C
    R([🖼️ Referans görsel]) --> C1

    subgraph G1[Görev 1 · Nesne tespiti]
        A[RAFT akışı] --> A1[YOLO + BoT-SORT] --> A2[Hareket kararı<br/>IoU + PatchCore]
    end
    subgraph G2[Görev 2 · Pozisyon]
        B[Kalite analizi<br/>adaptif CLAHE] --> B1[Deniz maskesi] --> B2[ORB-SLAM3]
    end
    subgraph G3[Görev 3 · Eşleme]
        C1[BLIP: açıklama] --> C[OWLv2] --> C2{Skor > %35}
    end

    A2 --> O1([Sınıf, kutu, durum])
    B2 --> O2([x, y, z])
    C2 --> O3([Hedef kutusu])
```

Her görevin ayrıntılı akış şeması ve rapor bölümlerinin koddaki karşılığı: **[docs/mimari.md](docs/mimari.md)**

<details>
<summary><b>Neden YOLO?</b> Hız ve doğruluk karşılaştırması</summary>

<br/>

COCO doğrulama değerleri, [13] numaralı kaynaktan:

| Model | Varyant | mAP50-95 (%) | CPU ONNX (ms) | T4 TensorRT (ms) | Parametre (M) | FLOPs (B) |
|---|:---:|---:|---:|---:|---:|---:|
| YOLOv8 | n | 37.3 | 80.4 | 0.99 | 3.2 | 8.7 |
| | s | 44.9 | 128.4 | 1.90 | 11.2 | 25.9 |
| | m | 50.5 | 197.5 | 3.30 | 25.9 | 63.3 |
| YOLO11 | n | 39.5 | 56.1 | 1.5 | 2.6 | 6.5 |
| | s | 47.0 | 90.0 | 1.9 | 9.2 | 16.7 |
| | m | 50.3 | 171.0 | 3.0 | 20.0 | 44.8 |
| | l | 52.2 | 308.7 | 4.8 | 24.8 | 53.4 |
| YOLO26 | n | 39.8 | 38.9 | 1.7 | 2.4 | 5.4 |
| | s | 47.2 | 87.2 | 2.7 | 9.5 | 20.7 |
| | m | 51.5 | 220.0 | 4.9 | 20.4 | 68.2 |
| | l | 53.0-53.4 | 286.2 | 6.5 | 24.8 | 86.4 |

</details>

<details>
<summary><b>Neden ORB-SLAM3?</b> EuRoC MAV üzerinde konum hatası</summary>

<br/>

Monoküler ATE, metre; düşük olan iyidir. Değerler [5] numaralı kaynaktan:

| Sekans | ORB-SLAM3 | ORB-SLAM2 | SVO | VINS-Fusion |
|---|---:|---:|---:|---:|
| MH01 | **0.029** | 0.035 | 0.040 | 0.540 |
| MH02 | 0.019 | **0.018** | 0.070 | 0.460 |
| MH03 | **0.024** | 0.028 | 0.270 | 0.330 |
| MH04 | **0.085** | 0.119 | 0.170 | 0.780 |
| MH05 | **0.052** | 0.060 | 0.120 | 0.500 |
| V101 | **0.035** | **0.035** | 0.040 | 0.550 |
| V102 | 0.025 | **0.020** | 0.040 | 0.230 |
| V201 | 0.041 | **0.037** | 0.050 | 0.230 |
| V202 | **0.028** | 0.035 | 0.090 | 0.200 |

</details>

## 📊 Sonuçlar

Ön Tasarım Raporu'ndaki (Nisan 2026) değerlerdir.

### 🚗 Nesne tespiti

| Sınıf | Doğru tespit oranı | |
|---|---:|---|
| UAİ | **0.96** | `███████████████████░` |
| UAP | **0.95** | `███████████████████░` |
| Taşıt | **0.93** | `███████████████████░` |
| İnsan | **0.73** | `███████████████░░░░░` |

En zayıf sınıf İnsan: örneklerin %27'si arka plan sayılıp kaçırıldı. Hedef, İnsan etiketlerini gözden geçirmek ve epoch sayısını artırmak.

<p align="center">
  <img src="docs/images/gorev1_yolo_sonuclari.jpg" alt="YOLO confusion matrix ve precision-confidence eğrisi" width="720">
</p>

### 🧭 Pozisyon tahmini

ORB-SLAM3 ağaçlık ve kentsel alanlarda kararlı takip yaptı. Deniz ve tek tip orman gibi homojen alanlarda anlık konum kayıpları görüldü; çoklu harita ve deniz maskesi bu yüzden kullanılır.

<p align="center">
  <img src="docs/images/gorev2_orb_slam3.jpg" alt="ORB-SLAM3 nokta takibi ve harita çıktısı" width="720">
</p>

### 🔍 Görüntü eşleme

2026 örnek referans görselinde hedef %55,92 güven skoruyla bulundu. Amaç, skoru %90'ın üzerine çıkarmak.

<p align="center">
  <img src="docs/images/gorev3_goruntu_esleme.jpg" alt="Referans nesnenin drone karesinde bulunması" width="560">
</p>

## 🚀 Başlangıç

```bash
git clone https://github.com/Enes-Sarpun/AI-in-Aviation.git
cd AI-in-Aviation
```

**Görev 1: nesne tespiti**

```bash
pip install -r models/pipeline/requirements.txt
cd models/pipeline
python main_tracking.py --frames "kare/klasoru"
```

**Görev 2: pozisyon tahmini** (Ubuntu veya WSL)

```bash
bash models/ORB-SLAM3/scripts/setup.sh
cd models/pipeline
python main_tracking.py --frames "kare/klasoru" --gt konum.csv --limit 2250
```

**Görev 3: görüntü eşleme**

```bash
pip install -r models/OWL-ViT/requirements.txt
cd models/OWL-ViT
python OWL-ViT.py --referans "ref.jpg" --drone "Drone/"
```

> [!NOTE]
> Model ağırlıkları ve veri seti depoda tutulmaz. `best.pt` yoksa Görev 1, COCO ağırlığıyla deneme modunda çalışır; UAP ve UAİ'yi tanımaz.

> [!TIP]
> GPU önerilir. GPU yoksa RAFT yerine daha hızlı ama daha az hassas olan Farneback akışı kullanılır.

Eğitim adımları [`models/README.md`](models/README.md), SLAM ayrıntıları [`models/ORB-SLAM3/README.md`](models/ORB-SLAM3/README.md) içinde.

## 💾 Veri Seti

| | |
|---|---|
| **Boyut** | Artırılmış görüntülerle birlikte 10.000'den fazla görsel |
| **Kaynaklar** | Geçmiş TEKNOFEST verileri, video kareleri, VisDrone'un uygun kısımları |
| **Bölme** | %70 eğitim · %15 doğrulama · %15 test |
| **Hava koşulları** | ❄️ kar · 🌧️ yağmur · 🌫️ sis · 🌙 karanlık (Albumentations) |

## 📂 Depo Yapısı

```text
AI-in-Aviation/
├── models/
│   ├── pipeline/            Görev 1 çalışma zamanı ve Görev 2 köprüsü
│   ├── ORB-SLAM3/           Görev 2: ön işleme katmanı ve ORB-SLAM3 programı (C++)
│   ├── OWL-ViT/             Görev 3: BLIP + OWLv2
│   ├── training/            Veri hazırlama, YOLO eğitimi, PatchCore bankası
│   ├── Albumentations/      Hava koşulu veri artırma
│   └── tests/               Birim testleri: python -m pytest models/tests
├── docs/
│   ├── mimari.md            Akış şemaları, rapor ile kod eşlemesi
│   └── config/              Yarışma sunucusu arayüzü
├── Kalibrasyon Parametreleri/   2026 kamera kalibrasyonu (RGB 1080p, RGB 4K, termal)
└── ai_core.py, api_runner.py, tracker.py   Görev 3 yarışma istemcisi
```

> [!IMPORTANT]
> `ai_core.py` ve `api_runner.py` rapordan sonra, Temmuz 2026'da eklendi. Rapordaki BLIP + OWLv2 zinciri yerine OWL-ViT + DINOv2 kullanır.

## 📚 Kaynakça

<details>
<summary>Kullanılan temel yöntemler</summary>

<br/>

Numaralar Ön Tasarım Raporu'ndaki kaynakçayla aynıdır.

- [1] Redmon vd., *You Only Look Once: Unified, Real-Time Object Detection*, CVPR 2016
- [2] Aharon vd., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, [arXiv:2206.14651](https://arxiv.org/abs/2206.14651)
- [3] Teed ve Deng, *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow*, [ECCV 2020](https://doi.org/10.1007/978-3-030-58536-5_24)
- [4] Roth vd., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022
- [5] Campos vd., *ORB-SLAM3*, [IEEE Transactions on Robotics, 2021](https://doi.org/10.1109/TRO.2021.3075644)
- [6] Minderer vd., *Scaling Open-Vocabulary Object Detection* (OWLv2), NeurIPS 2023
- [7] Li vd., *BLIP: Bootstrapping Language-Image Pre-training*, [ICML 2022](https://proceedings.mlr.press/v162/li22n.html)
- [8] Buslaev vd., *Albumentations: Fast and Flexible Image Augmentations*, [Information, 2020](https://doi.org/10.3390/info11020125)
- [10] [VisDrone veri seti](https://github.com/VisDrone/VisDrone-Dataset)
- [13] Sapkota ve Karkee, *Ultralytics YOLO Evolution*, [arXiv:2510.09653](https://arxiv.org/abs/2510.09653)

</details>

---

<p align="center">
  Düzce Üniversitesi Bilgisayar ve Elektrik-Elektronik Mühendisliği öğrencileri tarafından geliştirilmiştir.
</p>
