import torch
import torchvision
from ultralytics import YOLO

def check_environment():
    print("\n=== Ortam Kontrolü Başladı ===")
    print(f"PyTorch Versiyonu: {torch.__version__}")
    print(f"CUDA (GPU Desteği) Mevcut mu?: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Aktif GPU Modeliniz: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ UYARI: CUDA bulunamadı! İşlemler CPU üzerinde dönecek, bu da sistemi yavaşlatabilir.")
    
    # 1. RAFT Kontrolü (Torchvision üzerinden otomatik indirir)
    print("\n1. RAFT Modeli Kontrol Ediliyor...")
    try:
        from torchvision.models.optical_flow import raft_large
        # weights=None diyerek sadece mimariyi test ediyoruz, internetten büyük dosya indirmesin diye
        raft_model = raft_large(weights=None).eval()
        print("✅ RAFT Modeli mimarisi başarıyla yüklendi.")
    except Exception as e:
        print(f"❌ RAFT yüklenirken hata oluştu: {e}")

    # 2. YOLO Kontrolü
    print("\n2. YOLO Modeli Kontrol Ediliyor...")
    try:
        model = YOLO("yolov8n.pt")  # Test için internetten küçük bir nano model çeker
        print("✅ YOLO Modeli (Ultralytics) başarıyla yüklendi.")
    except Exception as e:
        print(f"❌ YOLO yüklenirken hata oluştu: {e}")

if __name__ == "__main__":
    check_environment()