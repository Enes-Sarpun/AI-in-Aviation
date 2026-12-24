# Görev 2: Pozisyon Tahmini (ORB-SLAM3)

Konum bilgisi kesildiğinde yalnızca alt görüş kamerasından x, y, z kestirir. ORB-SLAM3 değiştirilmeden kullanılır; önüne başlık dosyalarından oluşan Adaptif Ön İşleme Katmanı eklenir.

| Dosya | Görev |
|---|---|
| `include/frame_quality.hpp` | Ortalama yoğunluk, standart sapma, Laplacian varyansı → 0-1 kalite skoru |
| `include/adaptive_clahe.hpp` | Yalnızca düşük kontrastlı karede CLAHE; şiddeti skora bağlı |
| `include/sea_segmentation.hpp` | Su yüzeyini bulup düzleştirir, orada ORB noktası oluşmaz |
| `include/debug_overlay.hpp` | Noktaları, su maskesini ve metrikleri kareye çizer |
| `src/mono_teknofest.cc` | ORB-SLAM3 programı |
| `config/*.yaml` | 2026 kalibrasyonundan kamera ayarları (1080p, 4K, termal) |

## Kurulum

Ubuntu 22.04 / 24.04 veya WSL:

```bash
bash scripts/setup.sh
```

ORB-SLAM3 ve Pangolin `third_party/` altına iner, derlenir ve testler çalışır. ORB-SLAM3 GPLv3 lisanslıdır.

Yalnızca ön işleme testleri için OpenCV yeterlidir:

```bash
cmake -S . -B build && cmake --build build && ctest --test-dir build
```

## Kullanım

Derlendikten sonra `models/pipeline` bunu kendiliğinden kullanır:

```bash
cd ../pipeline
python main_tracking.py --frames "kareler" --gt konum.csv --limit 2250
```

`konum.csv`, konum bilgisinin sağlıklı olduğu kareleri içerir (`frame_id,x,y,z`, metre). Monoküler SLAM'in ölçeği keyfi olduğu için metreye çevirme bu karelerden öğrenilir: en az 30 kare gerekir ve uçuşun düz bir çizgi olmaması gerekir. `--gt` verilmezse çıktı akış tabanlı kaba ötelemeye düşer. Kamera ayarı `pipeline/config.py` içindeki `SLAM_SETTINGS` ile seçilir.

Tek başına çalıştırma ve kare kare görselleştirme:

```bash
mkdir -p debug
./build/mono_teknofest third_party/ORB_SLAM3/Vocabulary/ORBvoc.txt config/rgb_1080p.yaml kareler --debug debug
```

## Doğrulama

Konumu bilinen sentetik bir uçuşta (300 kare, binalı zemin, irtifa 52-68 m) ilk 120 kare sağlıklı verildi, kalan 180 karelik 119 m'lik yol kestirildi: üç çalıştırmada ortalama hata 0,12 / 0,40 / 0,19 m, en yüksek hata 0,63 m, iki CPU çekirdeğinde yaklaşık 23 FPS. Bu katman gerçek yarışma videosuyla henüz ölçülmedi.

## Bilinen Sınırlar

- Deniz maskesi renge dayanır; termal karede çalışmaz. Eşikler gerçek deniz görüntüsüyle ayarlanmalıdır.
- Tamamen düz ve yükseltisiz zeminde ORB-SLAM3 yanlış başlayabilir.
- Takip kaybında harita birleşene kadar son güvenilir konum döner; ölü hesap yoktur.
