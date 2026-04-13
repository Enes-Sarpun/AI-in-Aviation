import torch
import cv2
import numpy as np
import os
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import Owlv2Processor, Owlv2ForObjectDetection

class SahinGozuKahin:
    def __init__(self):
        print("🚀 Şahin Gözü Sistemleri Başlatılıyor...")
        
        # Cihaz seçimi (Ekran kartın varsa onu kullanır, yoksa işlemciye geçer)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 1. BLIP Modeli (Görselden Metin Çıkaran Gözcümüz)
        print("👁️ BLIP Modeli Yükleniyor...")
        self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(self.device)
        
        # 2. OWLv2 Modeli (Açık Dünya Nesne Tespitçimiz)
        print("🦉 OWLv2 Modeli Yükleniyor...")
        self.owl_processor = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
        self.owl_model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(self.device)
        
        print("✅ Sistem Hazır, Kanka!")

    def referansi_cozumle(self, referans_resim_yolu):
        """BLIP modelini kullanarak referans görselin ne olduğunu İngilizce metne çevirir."""
        image = Image.open(referans_resim_yolu).convert('RGB')
        
        # Resmi modele uygun hale getir ve tahmin üret
        inputs = self.blip_processor(image, return_tensors="pt").to(self.device)
        out = self.blip_model.generate(**inputs)
        
        uretilen_metin = self.blip_processor.decode(out[0], skip_special_tokens=True)
        print(f"🎯 Referans Analiz Edildi: Arama Hedefi -> '{uretilen_metin}'")
        return uretilen_metin

    def sahnede_bul(self, drone_resim_yolu, aranan_metin, guven_esigi=0.2):
        """OWLv2 kullanarak aranan metni drone kamerasında bulur ve kutu çizer."""
        image = Image.open(drone_resim_yolu).convert('RGB')
        
        # OWLv2'ye drone karesini ve aradığımız kelimeyi veriyoruz
        inputs = self.owl_processor(text=[[aranan_metin]], images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.owl_model(**inputs)
            
        # Çıktıları orijinal resim boyutuna göre ölçeklendir
        target_sizes = torch.tensor([image.size[::-1]])
        sonuclar = self.owl_processor.post_process_grounded_object_detection(outputs, target_sizes=target_sizes, threshold=guven_esigi)[0]
        
        en_iyi_kutu = None
        en_yuksek_skor = 0.0
        
        # Bulunan nesneler içinde en yüksek güven skoruna sahip olanı seç
        for score, label, box in zip(sonuclar["scores"], sonuclar["labels"], sonuclar["boxes"]):
            if score.item() > en_yuksek_skor:
                en_yuksek_skor = score.item()
                en_iyi_kutu = box.tolist() # [x_min, y_min, x_max, y_max]
                
        return en_iyi_kutu, en_yuksek_skor

    def kutuyu_ciz_ve_kaydet(self, drone_resim_yolu, kutu, skor, dosya_prefix="tespit_sonucu"):
        """Tespit edilen koordinatları drone görseli üzerinde çizer ve otomatik numaralandırılmış şekilde kaydeder."""
        # Drone görselini oku
        image = cv2.imread(drone_resim_yolu)
        
        if image is None:
            print(f"❌ Drone görseli yüklenemedi: {drone_resim_yolu}")
            return
        
        # Otomatik numaralı dosya adı oluştur
        sayac = 1
        while os.path.exists(f"{dosya_prefix}_{sayac:02d}.jpg"):
            sayac += 1
        cikti_dosya = f"{dosya_prefix}_{sayac:02d}.jpg"
        
        if kutu is not None:
            # Koordinatları al
            x_min, y_min, x_max, y_max = map(int, kutu)
            
            # Kutuyu çiz (yeşil renk, kalınlık=2)
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            
            # Güven skorunu yazı olarak ekle
            text = f"Hedef: %{skor*100:.1f}"
            cv2.putText(image, text, (x_min, y_min - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            print(f"✅ Kutu çizildi: ({x_min}, {y_min}) -> ({x_max}, {y_max})")
        else:
            print("⚠️ Kutu bulunamadığından çizim yapılamadı")
        
        # Sonucu kaydet
        cv2.imwrite(cikti_dosya, image)
        print(f"💾 Sonuç kaydedildi: {cikti_dosya}")
        
        # Ekranda göster
        cv2.imshow("Tespit Sonucu", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# --- KULLANIM SENARYOSU ---
if __name__ == "__main__":
    # Sınıfı çağırıyoruz
    sistem = SahinGozuKahin()
    
    # 1. Aşama: Hakemlerin verdiği referans resmi okut
    # (Senin gönderdiğin biçerdöver veya kale direği resmi)
    hedef_metin = sistem.referansi_cozumle("Referans_Görseller/Referans_Nesne_03.JPG")
    
    # 2. Aşama: Drone'dan anlık gelen 90 derecelik görüntüde bunu ara
    kutu, skor = sistem.sahnede_bul("Drone/Drone_01.png", hedef_metin)
    
    # 3. Aşama: Tespit edilen koordinatları çiz ve göster
    sistem.kutuyu_ciz_ve_kaydet("Drone/Drone_01.png", kutu, skor)
    
    if kutu:
        print(f"🔥 Hedef Kilitlendi! \nGüven Skoru: %{skor*100:.2f} \nKoordinatlar: {kutu}")
    else:
        print("⚠️ Hedef bu karede bulunamadı.")