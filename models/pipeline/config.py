"""
TEKNOFEST Havacilikta Yapay Zeka - Birinci Gorev
Merkezi yapilandirma dosyasi.

Buradaki tum esikler, sinif kodlari ve sunucu ayarlari tek noktadan yonetilir.
Modeller egitildikce / sartname kesinlestikce yalnizca bu dosya guncellenir.
"""
from pathlib import Path

# ============================================================
# DOSYA YOLLARI
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent

# Egitilmis YOLO agirligi. best.pt henuz yoksa pipeline FALLBACK_WEIGHTS ile
# (COCO on-egitimli model) calisir; bu sayede sistem best.pt gelmeden de test edilebilir.
YOLO_WEIGHTS = PROJECT_ROOT / "weights" / "best.pt"
FALLBACK_WEIGHTS = "yolo11n.pt"  # best.pt yoksa COCO modeliyle iskelet testi

# ============================================================
# SINIFLAR  (notebook'taki CLASS_MAP ile birebir ayni olmali)
# ============================================================
CLASS_NAMES = {0: "Tasit", 1: "Insan", 2: "UAP", 3: "UAI"}
NUM_CLASSES = 4

# Sunucuya gonderilen "cls" alanindaki sinif kimligi (gerekirse sartnameye gore degistir)
SERVER_CLASS_IDS = {0: 0, 1: 1, 2: 2, 3: 3}

# Hangi siniflarda hangi yan-gorev calisir
VEHICLE_CLASS_ID = 0          # Tasit  -> hareket analizi (motion_status)
LANDING_CLASS_IDS = {2, 3}    # UAP, UAI -> inis analizi (landing_status)

# ============================================================
# DURUM KODLARI
# NOT: 0/1 polaritesini guncel sartnameye gore mutlaka dogrulayin.
# Asagidaki en yaygin Teknofest konvansiyonudur.
# ============================================================
# Hareket durumu (yalnizca Tasit icin anlamli)
MOTION_STATUS_NA = -1          # Tasit degil / uygulanamaz
MOTION_STATUS_STATIONARY = 0   # Hareketsiz
MOTION_STATUS_MOVING = 1       # Hareketli

# Inis durumu (yalnizca UAP/UAI icin anlamli)
LANDING_STATUS_NA = -1         # Inis alani degil / uygulanamaz
LANDING_STATUS_NOT_LANDABLE = 0  # Inilemez
LANDING_STATUS_LANDABLE = 1      # Inilebilir

# ============================================================
# TESPIT (YOLO) ESIKLERI
# ============================================================
DETECT_CONF = 0.25            # Tespit guven esigi
DETECT_IOU = 0.7              # NMS IoU esigi
DETECT_IMGSZ = 960            # Cikarim goruntu boyutu (kucuk/uzak hedefler icin yuksek)

# BoT-SORT takip yapilandirmasi (ultralytics dahili)
TRACKER_CFG = "botsort.yaml"

# ============================================================
# RAFT (OPTIK AKIS) AYARLARI
# ============================================================
# RAFT'i tam cozunurlukte (4K) calistirmak cok yavastir; bu boyuta kucultulur.
# 8'in kati olmalidir.
RAFT_SIZE = (520, 520)        # (yukseklik, genislik)

# ============================================================
# HAREKET ANALIZI ESIKLERI (motion_analyzer)
# ============================================================
# Nesnenin kendi akisi ile arka plan (kamera ego-hareketi) akisi arasindaki
# kalan (residual) hizin piksel/kare cinsinden esigi. Bunun ustu = hareketli.
MOTION_RESIDUAL_THRESH = 1.5  # piksel/kare (RAFT_SIZE olceginde)

# ============================================================
# INIS ANALIZI ESIKLERI (landing_analyzer / PatchCore)
# ============================================================
# PatchCore bellek bankasi dosyasi. Yoksa heuristik yedek devreye girer.
PATCHCORE_BANK = PROJECT_ROOT / "weights" / "patchcore_bank.pt"
PATCHCORE_THRESH = 0.5        # anomali skoru bu degerin ustunde -> inilemez
# Heuristik yedek esikleri (kenar/doku yogunlugu): yuzey ne kadar puruzluyse inilemez
HEURISTIC_EDGE_THRESH = 0.08

# ============================================================
# OTELEME (TRANSLATION) AYARLARI
# ============================================================
# RAFT global akisindan piksel kaymasini metrik otelemeye cevirmek icin olcek.
# Telemetri yoksa kaba bir tahmindir; gercek olcek kalibrasyon ister.
TRANSLATION_SCALE_XY = 0.001  # piksel -> metre (kaba)
TRANSLATION_SCALE_Z = 0.01    # akis diverjansi -> z otelemesi (kaba)

# ============================================================
# SUNUCU / JSON CIKTI AYARLARI
# ============================================================
SERVER_BASE_URL = "http://localhost"          # Yarisma sunucusu kok adresi
SERVER_SEND_ENDPOINT = "/api/object_detection/"  # POST hedefi (sartnameye gore)
SERVER_USER_URL = "http://localhost/users/4/"    # Takim kullanici URL'si
SERVER_AUTH_TOKEN = ""                          # Gerekliyse "Token xxx"
SERVER_TIMEOUT = 5.0                            # saniye

# "cls" alani URL formatinda mi yoksa duz id mi gonderilsin?
CLS_AS_URL = True
CLASS_URL_TEMPLATE = SERVER_BASE_URL + "/classes/{id}/"
FRAME_URL_TEMPLATE = SERVER_BASE_URL + "/frames/{id}/"

# ============================================================
# CIHAZ
# ============================================================
import torch
DEVICE = 0 if torch.cuda.is_available() else "cpu"
TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
