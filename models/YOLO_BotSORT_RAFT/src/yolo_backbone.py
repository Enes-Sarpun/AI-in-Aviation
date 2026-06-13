import torch
from ultralytics import YOLO

class YOLOFeatureExtractor:
    def __init__(self, model_path="yolo11n.pt"): # Dinamik model yolu (Adım C)
        self.model = YOLO(model_path)
        self.features = None
        self._register_hook()

    def _hook_fn(self, module, input, output):
        self.features = output

    def _register_hook(self):
        # MİMARİ KONTROLÜ VE OTOMATİK KATMAN BULMA:
        # Modelin katman ağacını alıp SPPF (özellik toplama) katmanını otomatik arıyoruz.
        # Böylece model v8, v10 veya v11 olsa da kodumuz katmanı kendi bulur ve hata vermez.
        modules_list = list(self.model.model.model.children())
        
        target_layer = None
        for layer in reversed(modules_list):
            if "SPPF" in layer.__class__.__name__:
                target_layer = layer
                break
                
        # Eğer özel bir mimaride SPPF katmanı ismen bulunamazsa varsayılan güvenli katmanı seçer
        if target_layer is None:
            target_layer = self.model.model.model[9]
            
        target_layer.register_forward_hook(self._hook_fn)

    def extract(self, image_tensor):
        results = self.model(image_tensor, verbose=False)
        return results, self.features

if __name__ == "__main__":
    dummy_image = torch.zeros((1, 3, 640, 640)) 
    print("\n=== Dinamik YOLO Özellik Çıkarıcı Testi ===")
    extractor = YOLOFeatureExtractor("yolov11n.pt")
    results, features = extractor.extract(dummy_image)
    if features is not None:
        print(f"✅ Başarılı! Katman otomatik olarak tespit edildi. Feature Map boyutu: {features.shape}")
    else:
        print("❌ Özellikler çekilemedi.")