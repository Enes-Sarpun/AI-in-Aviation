import torch
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

class RAFTFlowEstimator:
    def __init__(self):
        print("RAFT Modeli yükleniyor (Small versiyon)...")
        # TEKNOFEST için hız/performans dengesi en iyi olan ağırlıkları seçiyoruz
        self.weights = Raft_Small_Weights.DEFAULT
        self.model = raft_small(weights=self.weights, progress=False)
        self.model.eval() # Modeli tahmin moduna alıyoruz
        
        # RAFT'ın görüntüleri işleyebilmesi için gereken ön hazırlık fonksiyonları
        self.transforms = self.weights.transforms()

    def estimate_flow(self, frame1, frame2):
        # Görüntülerin başına "Batch" boyutunu ekliyoruz (unsqueeze)
        # Yani [3, 520, 520] boyutunu [1, 3, 520, 520] yapıyoruz
        if frame1.dim() == 3:
            frame1 = frame1.unsqueeze(0)
        if frame2.dim() == 3:
            frame2 = frame2.unsqueeze(0)

        # Görüntüleri RAFT'ın istediği formata sokuyoruz
        img1_batch, img2_batch = self.transforms(frame1, frame2)
        
        with torch.no_grad(): # Gradient hesaplamayı kapatıyoruz (hızlandırmak için)
            # RAFT modeli her iterasyonda daha iyi bir sonuç listesi döner
            list_of_flows = self.model(img1_batch, img2_batch)
            # Biz en sonuncu (en keskin/doğru) akış haritasını alıyoruz
            final_flow = list_of_flows[-1] 
            
        return final_flow

if __name__ == "__main__":
    print("\n=== RAFT Optik Akış Testi Başlatılıyor ===")
    flow_estimator = RAFTFlowEstimator()
    
    # Test için 2 adet sahte video karesi (frame) oluşturuyoruz. 
    dummy_frame1 = torch.randint(0, 256, (3, 520, 520), dtype=torch.uint8)
    dummy_frame2 = torch.randint(0, 256, (3, 520, 520), dtype=torch.uint8)
    
    print("Ardışık iki kare RAFT modelinden geçiriliyor...")
    flow_map = flow_estimator.estimate_flow(dummy_frame1, dummy_frame2)
    
    print(f"✅ Başarılı! Optik Akış Haritası Boyutu: {flow_map.shape}")
    print("Not: Çıktıdaki [1, 2, 520, 520] formatında '2' sayısı, X ve Y eksenlerindeki piksel kayma miktarlarını (vektörleri) temsil eder.")