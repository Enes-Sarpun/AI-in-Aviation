# 🦅 Şahin Gözü  - Teknofest 2026 Havacılıkta Yapay Zeka

**Takım:** from Duzce import University 
**Kategori:** Havacılıkta Yapay Zeka 

Bu depo, Teknofest 2026 yarışması için geliştirilen "Şahin Gözü" projesinin kaynak kodlarını, model mimarilerini ve dokümantasyonunu içermektedir. Proje, zorlu hava ve zemin koşullarında uçan bir İHA'nın kamera görüntüsünden nesne tespiti, pozisyon kestirimi ve referans nesne eşleme yapar.

## 🧠 Görevler ve Mimari

| Görev | Yaklaşım | Kod |
|---|---|---|
| **1. Nesne tespiti** (Taşıt, İnsan, UAP, UAİ) | YOLO + BoT-SORT. BoT-SORT'un kamera telafisi RAFT yoğun optik akışıyla değiştirildi; taşıtın hareketli olup olmadığına kameradan arındırılmış akışla karar verilir. İniş uygunluğu iki aşamalıdır: IoU ile engel denetimi, ardından PatchCore ile etiketsiz cisim denetimi. | [`models/pipeline`](models/pipeline) |
| **2. Pozisyon tahmini** (x, y, z) | ORB-SLAM3. Kareler önce Adaptif Ön İşleme Katmanı'ndan geçer: kalite analizi, yalnızca düşük kontrastta CLAHE, deniz yüzeyi maskeleme. | [`models/ORB-SLAM3`](models/ORB-SLAM3) |
| **3. Görüntü eşleme** (referans nesne) | BLIP referans görselden metin üretir, OWLv2 (OWL-ViT2) bu metinle nesneyi drone karesinde arar. Karar eşiği %35. | [`models/OWL-ViT`](models/OWL-ViT) |

Akış şemaları ve rapor bölümlerinin koddaki karşılıkları: [`docs/mimari.md`](docs/mimari.md)

## 📊 Sonuçlar (Ön Tasarım Raporu, Nisan 2026)

**Görev 1:** Sınıf bazında doğru tespit oranı:

| Taşıt | İnsan | UAP | UAİ |
|---|---|---|---|
| 0.93 | 0.73 | 0.95 | 0.96 |

En zayıf sınıf İnsan: örneklerin %27'si arka plan sayılıp kaçırıldı. Hedef, İnsan etiketlerini gözden geçirmek ve epoch sayısını artırmak.

![YOLO confusion matrix ve precision eğrisi](docs/images/gorev1_yolo_sonuclari.jpg)

**Görev 2:** Ağaçlık ve kentsel alanlarda ORB-SLAM3 kararlı takip yaptı. Deniz ve tek tip orman gibi homojen alanlarda anlık konum kayıpları görüldü; çoklu harita ve deniz maskeleme bu yüzden eklendi.

![ORB-SLAM3 takip ve harita çıktısı](docs/images/gorev2_orb_slam3.jpg)

**Görev 3:** 2026 örnek referans görselinde hedef %55,92 güven skoruyla bulundu. Hedef %90 üzeri.

![Görüntü eşleme çıktısı](docs/images/gorev3_goruntu_esleme.jpg)

## 🗂️ Veri Seti

Geçmiş TEKNOFEST verileri, videolardan çıkarılan kareler ve VisDrone'un uygun kısımları. Albumentations ile kar, yağmur, sis ve karanlık koşulları simüle edilir. Artırılmış görüntülerle birlikte 10.000'den fazla görsel; %70 eğitim, %15 doğrulama, %15 test. Veri seti ve model ağırlıkları depoda tutulmaz.

## 🚀 Başlangıç

```bash
pip install -r models/pipeline/requirements.txt

# Görev 1 (ve ORB-SLAM3 derlenmişse Görev 2)
cd models/pipeline && python main_tracking.py --frames "kare/klasoru"

# Görev 2: ORB-SLAM3 kurulumu (Ubuntu / WSL)
bash models/ORB-SLAM3/scripts/setup.sh

# Görev 3
pip install -r models/OWL-ViT/requirements.txt
cd models/OWL-ViT && python OWL-ViT.py --referans "ref.jpg" --drone "Drone/"
```

Eğitim adımları: [`models/README.md`](models/README.md) 

## 📂 Depo Yapısı

| Yol | Açıklama |
|---|---|
| `models/pipeline` | Görev 1 çalışma zamanı ve Görev 2 köprüsü |
| `models/ORB-SLAM3` | Görev 2: ön işleme katmanı ve ORB-SLAM3 programı (C++) |
| `models/OWL-ViT` | Görev 3: BLIP + OWLv2 |
| `models/training` | Veri hazırlama, YOLO eğitimi, PatchCore bankası |
| `models/Albumentations` | Hava koşulu veri artırma |
| `models/tests` | Birim testleri (`python -m pytest models/tests`) |
| `ai_core.py`, `api_runner.py`, `tracker.py` | Görev 3 yarışma istemcisi (Temmuz 2026, OWL-ViT + DINOv2). Rapordan sonra eklendi; rapordaki BLIP + OWLv2 zincirini kullanmaz. |
| `docs` | Mimari dokümanı ve yarışma sunucusu arayüzü (`docs/config`) |
| `Kalibrasyon Parametreleri` | 2026 kamera kalibrasyonu (RGB 1080p, RGB 4K, termal) |

---
*Düzce Üniversitesi Bilgisayar ve Elektrik-Elektronik Mühendisliği öğrencileri tarafından geliştirilmiştir.*
