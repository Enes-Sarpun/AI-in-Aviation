import torch
import time
# Kendi yazdığımız src modülünün içindeki takipçiyi çağırıyoruz
from src.tracker import FlowCompensatedTracker

def run_video_tracking_simulation(total_frames=5):
    print("=== TEKNOFEST İHA Takip Simülasyonu Başlatılıyor ===")
    
    # 1. Takip mekanizmasını seçilen YOLO sürümüyle başlat (Adım A Güncellemesi)
    # Takımca karar verdiğiniz modele göre burayı "yolo10n.pt", "yolo11n.pt" veya kendi "best.pt" dosyanız yapabilirsiniz.
    tracker = FlowCompensatedTracker(model_path="yolo26n.pt")
    
    # Simülasyon için başlangıç nesne kutumuz (İlk karede tespit edilen araç)
    # Format: [x1, y1, x2, y2]
    current_bboxes = [[120.0, 200.0, 180.0, 280.0]]
    
    # İlk kareyi oluştur (Rastgele pikseller)
    prev_frame = torch.randint(0, 256, (3, 520, 520), dtype=torch.float32)
    
    print(f"🎬 Başlangıç (Kare 0) - Tespit Edilen Hedef Konumu: {current_bboxes[0]}")
    print("-" * 60)

    # Video karelerini dönen döngü
    for frame_idx in range(1, total_frames + 1):
        start_time = time.time()
        
        # 2. Yeni bir kare gelmiş gibi simüle et
        current_frame = torch.randint(0, 256, (3, 520, 520), dtype=torch.float32)
        
        print(f"🎥 Kare {frame_idx} İşleniyor...")
        
        # 3. YOLO ve RAFT mekanizmasını kullanarak hareketi telafi et
        # Eski kare ile yeni kare arasındaki farktan kutunun yeni yerini tahmin ediyoruz
        updated_bboxes = tracker.compensate_motion(prev_frame, current_frame, current_bboxes)
        
        # 4. YOLO nesne tespiti sonuçları ile bu kutuları güncelleyebilirsiniz 
        current_bboxes = updated_bboxes
        
        # Çıktıyı ekrana güzelce yazdıralım
        formatli_kutu = [round(val, 2) for val in current_bboxes[0]]
        print(f"📍 Kare {frame_idx} Sonucu -> Güncel Hedef Konumu: {formatli_kutu}")
        
        # FPS ve Hız Hesaplama
        elapsed = time.time() - start_time
        fps = 1 / elapsed
        print(f"⏱️ İşlem Süresi: {elapsed:.4f} saniye | Anlık Hız: {fps:.2f} FPS")
        print("-" * 60)
        
        # Bir sonraki adım için güncel kareyi "eski kare" olarak kaydet
        prev_frame = current_frame

    print("✅ Simülasyon Başarıyla Tamamlandı! Tüm sistemler entegre çalışıyor.")

if __name__ == "__main__":
    run_video_tracking_simulation(total_frames=3)