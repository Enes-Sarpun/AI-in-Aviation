"""
TEKNOFEST Görev 3 — Yabancı Nesne Tespiti | Konfigürasyon
==========================================================
Tüm eşikler, model seçimleri ve augmentasyon ayarları buradan yönetilir.
Modeller iyileştirildikçe yalnızca bu dosya güncellenir.
"""
from pathlib import Path
import torch

# ============================================================
# DOSYA YOLLARI
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent

# Referans görseller klasörü (yarışmada hakemlerin teslim ettiği)
REFERANS_KLASORU = PROJECT_ROOT / "Referans_Görseller"

# Drone görselleri klasörü
DRONE_KLASORU = PROJECT_ROOT / "Drone"

# Çıktı klasörü (annotated görseller buraya kaydedilir)
CIKTI_KLASORU = PROJECT_ROOT / "Sonuclar"

# ============================================================
# MODEL SEÇİMİ
# ============================================================
# OWLv2 modeli:
#   "google/owlv2-base-patch16-ensemble"  → Dengeli (hızlı, iyi doğruluk)
#   "google/owlv2-large-patch14-ensemble" → En yüksek doğruluk (daha yavaş, ~2x)
OWL_MODEL = "google/owlv2-large-patch14-ensemble"

# BLIP modeli (referans görselden metin açıklaması üretimi için):
#   "Salesforce/blip-image-captioning-base"  → Hafif
#   "Salesforce/blip-image-captioning-large" → Daha zengin caption
BLIP_MODEL = "Salesforce/blip-image-captioning-large"

# ============================================================
# CİHAZ
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# TESPİT EŞİKLERİ
# ============================================================
# MİMARİ NOTU (fine-tuning sonucu, 4-kare test seti):
#   OWLv2 image-guided skorları KALİBRE DEĞİLDİR — her görüntüde alakasız
#   bir bölge ~1.0 skor alır, hedef ile çöp ayrışmaz (baseline %50).
#   Buna karşılık text-guided skorları semantik ve kalibredir:
#   hedef olan karelerde 0.45–0.62, hedef olmayan karelerde 0.01–0.28.
#   Bu yüzden KARAR text-guided'a dayanır, image-guided yalnızca teyit eder.

# --- Text-guided (BİRİNCİL karar verici) ---
# Bir karede hedef "var" sayılması için gereken minimum text skoru.
# ÖTR akış şemasındaki karar eşiği: %35. Test setindeki ayrım aralığının
# içindedir (pozitif kareler ≥0.45, negatif kareler ≤0.28).
TEXT_SCORE_THRESH = 0.35

# --- Image-guided (İKİNCİL / teyit) ---
# Image-guided ham havuz ön filtresi (yalnızca teyit amaçlı kullanılır).
IMAGE_SCORE_THRESH = 0.85

# NMS IoU eşiği (bu üstündeki örtüşen kutular birleşir)
NMS_IOU_THRESH = 0.3

# Her karede tutulacak maksimum tespit sayısı (yabancı nesne genelde tekildir).
MAX_DETECTIONS_PER_FRAME = 5

# ============================================================
# GEOMETRİK ARTEFAKT FİLTRESİ
# ============================================================
# Image-guided detection tüm-görüntü ("self-match") ve dejenere şerit
# kutular üretir (alan≈%95, en/boy>80). Bunlar geometrik olarak elenir.
# Kutu, kare alanının bu oranından büyükse artefakt sayılır ve atılır.
GEO_MAX_AREA_RATIO = 0.40
# Kutu, kare alanının bu oranından küçükse gürültü sayılır ve atılır.
GEO_MIN_AREA_RATIO = 0.0008
# En/boy oranı bu sınırın dışındaysa (veya 1/sınır altındaysa) dejenere sayılır.
GEO_MAX_ASPECT_RATIO = 8.0

# ============================================================
# IMAGE-GUIDED TEYİT
# ============================================================
# Text-guided bir hedef bulduğunda, image-guided havuzunda aynı bölgeyi
# (IoU ≥ eşik) gören bir kutu varsa tespit "teyitli" işaretlenir.
# Teyit, tespiti ELEMEZ; yalnızca güven raporlamasını zenginleştirir
# (text-guided tek başına %100 ayrım sağladığı için zorunlu değildir).
IMAGE_CONFIRM = True
IMAGE_CONFIRM_IOU = 0.3

# ============================================================
# TESPİT MODU
# ============================================================
# "text"   : Yalnızca text-guided — birincil karar (en yüksek doğruluk)
# "image"  : Yalnızca image-guided — kalibre değil, tek başına önerilmez
# "hybrid" : Text birincil + image teyit (VARSAYILAN, önerilen)
DEFAULT_MODE = "hybrid"

# ============================================================
# REFERANS GÖRSEL AUGMENTASYONU
# ============================================================
# Referans görseller her açıdan gelebilir (90° dikte, telefon kamerası vb.)
# Augmentasyon ile farklı oryantasyonları kapsayarak recall artırılır.
AUGMENT_REFERENCE = True

# Döndürme açıları (derece). Yarışmada referans görseller dönük gelebilir.
AUGMENT_ROTATIONS = [0, 90, 180, 270]

# Yatay çevirme (ayna görüntü — sağ/sol belirsizliğini çözer)
AUGMENT_HFLIP = True

# Merkez kırpma (referans görselde fazla arka plan varsa nesneye odaklanır)
AUGMENT_CENTER_CROP = True
AUGMENT_CENTER_CROP_RATIO = 0.7  # Merkezin %70'ini kırp

# ============================================================
# METİN SORGUSU (BLIP + sabit jenerik)
# ============================================================
# Text-guided karar verici olduğu için sorgu kalitesi kritiktir.
# BLIP caption'ları bazen hatalıdır (ör. termal görseli "adam-kamyon"
# sanar) ama OWLv2 birden çok sorguyu OR'ladığı için tek doğru caption
# bile yeterli ayrım sağlar. Yine de her zaman jenerik sorgular eklenir.
# Jenerik nesne sorguları (referans ne olursa olsun zemin oluşturur):
GENERIC_TEXT_QUERIES = ["an object", "a vehicle", "a machine"]
# OWLv2 text encoder'ı 16 token sınırlıdır; uzun BLIP caption'ları için
# padding+truncation ZORUNLUDUR (yoksa tensor hatası).

# ============================================================
# GÖRÜNTÜ UZANTILARI
# ============================================================
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".JPG", ".PNG"}
