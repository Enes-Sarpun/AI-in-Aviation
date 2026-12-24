"""
UAP / UAI inis alani analizi (inilebilir / inilemez).

Iki asamali denetim:
  1) IoU: alanin kutusu bir engel sinifiyla (Tasit, Insan) cakisiyorsa uygunluk
     sifirlanir ve alan dogrudan "inilemez" olur.
  2) PatchCore: 1. asama yalnizca etiketli siniflari gorur. Egitim kumesinde
     olmayan cisimler icin "temiz/inilebilir" alan orneklerinden bir bellek
     bankasi kurulur; bankaya uzak kalan parca varsa alan "inilemez" sayilir.

Bellek bankasi (weights/patchcore_bank.pt) henuz olusturulmadiysa, sistem
kenar/doku-yogunlugu tabanli bir HEURISTIK yedek ile yine de bir karar uretir;
boylece pipeline egitim verisi olmadan da uctan uca calisir.

Bankayi olusturmak icin:  python ../training/build_patchcore_bank.py
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    import config as C
except ModuleNotFoundError:
    from .. import config as C


def box_iou(a, b):
    """Iki [x1,y1,x2,y2] kutusunun IoU degeri."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return float(inter / union) if union > 0 else 0.0


class _Backbone:
    """ResNet18 ara katman ozelliklerini ceken hafif sarmalayici."""
    def __init__(self, device):
        from torchvision.models import resnet18, ResNet18_Weights
        net = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.device = device
        self.layers = torch.nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2
        ).to(device).eval()
        self.size = 64

    @torch.no_grad()
    def features(self, bgr_crop):
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.size, self.size)).astype(np.float32) / 255.0
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        t = (t - mean) / std
        feat = self.layers(t)                      # [1, C, h, w]
        feat = feat.squeeze(0).permute(1, 2, 0)    # [h, w, C]
        return feat.reshape(-1, feat.shape[-1])    # [h*w, C] patch ozellikleri


class LandingZoneAnalyzer:
    def __init__(self, bank_path=C.PATCHCORE_BANK, thresh=C.PATCHCORE_THRESH,
                 device=C.TORCH_DEVICE):
        self.thresh = thresh
        self.device = device
        self.bank = None
        self.score_mode = "max"
        self._backbone = None
        if bank_path and bank_path.exists():
            data = torch.load(bank_path, map_location=device)
            self.bank = data["bank"].to(device)
            self.thresh = float(data.get("thresh", thresh))
            # score_mode alani olmayan eski bankalarin esigi ortalama skora gore secilmisti
            self.score_mode = data.get("score_mode", "mean")
            print(f"[OK] PatchCore bellek bankasi yuklendi: {bank_path}")

    @property
    def backbone(self):
        if self._backbone is None:
            self._backbone = _Backbone(self.device)
        return self._backbone

    # ---------- Egitim (bellek bankasi olusturma) ----------
    def fit(self, normal_crops, subsample=0.25):
        feats = [self.backbone.features(c) for c in normal_crops if c is not None and c.size]
        if not feats:
            raise ValueError("fit icin gecerli kirpinti yok.")
        bank = F.normalize(torch.cat(feats, dim=0), dim=1)
        if 0 < subsample < 1:
            bank = bank[self._coreset(bank, max(1, int(bank.shape[0] * subsample)))]
        self.bank = bank
        self.score_mode = "max"
        return self

    @staticmethod
    @torch.no_grad()
    def _coreset(feats, n):
        """
        Acgozlu coreset secimi (PatchCore): her adimda secilenlere en uzak parca
        eklenir. Rastgele secimin aksine nadir ama normal dokular bankada kalir.
        """
        chosen = [0]
        dist = 1.0 - feats @ feats[0]
        for _ in range(n - 1):
            i = int(dist.argmax())
            chosen.append(i)
            dist = torch.minimum(dist, 1.0 - feats @ feats[i])
        return torch.tensor(chosen, device=feats.device)

    def save(self, bank_path=C.PATCHCORE_BANK):
        if self.bank is None:
            raise RuntimeError("Once fit() cagrilmali.")
        bank_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"bank": self.bank.cpu(), "thresh": self.thresh,
                    "score_mode": self.score_mode}, bank_path)
        print(f"[OK] Bellek bankasi kaydedildi: {bank_path}")

    # ---------- Cikarim ----------
    @torch.no_grad()
    def patchcore_score(self, crop):
        q = F.normalize(self.backbone.features(crop), dim=1)   # [N, C]
        # kosinus uzakligi = 1 - benzerlik; her patch icin en yakin banka ogesi
        sim = q @ self.bank.T                                  # [N, M]
        nn_dist = 1.0 - sim.max(dim=1).values                 # [N]
        # Kucuk bir cisim yalnizca birkac parcayi etkiler; ortalama onu gizler.
        return float(nn_dist.max() if self.score_mode == "max" else nn_dist.mean())

    @staticmethod
    def _heuristic_score(crop):
        """Kenar/doku yogunlugu: puruzlu/karmasik yuzey -> yuksek skor (inilemez)."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        return float((edges > 0).mean())

    def analyze(self, frame, bbox, obstacles=()):
        """
        obstacles: ayni karedeki engel siniflarinin kutulari [[x1,y1,x2,y2], ...]
        Donus: (landing_status, score)  -- score: engel/anomali skoru, yuksek = kotu
        """
        # 1. asama: etiketli engel denetimi
        if any(box_iou(bbox, o) > C.LANDING_OBSTACLE_IOU for o in obstacles):
            return C.LANDING_STATUS_NOT_LANDABLE, 1.0

        # 2. asama: etiketsiz cisimler icin anomali denetimi
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return C.LANDING_STATUS_NOT_LANDABLE, 1.0
        crop = frame[y1:y2, x1:x2]

        if self.bank is not None:
            score = self.patchcore_score(crop)
            thr = self.thresh
        else:
            score = self._heuristic_score(crop)
            thr = C.HEURISTIC_EDGE_THRESH

        status = (C.LANDING_STATUS_NOT_LANDABLE if score > thr
                  else C.LANDING_STATUS_LANDABLE)
        return status, score


if __name__ == "__main__":
    print("=== Inis Alani Analizi Testi (heuristik mod) ===")
    lz = LandingZoneAnalyzer()
    flat = np.full((200, 200, 3), 120, dtype=np.uint8)             # duz -> inilebilir
    noisy = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)  # karmasik -> inilemez
    print("[OK] Duz alan ->", lz.analyze(flat, [0, 0, 200, 200]))
    print("[OK] Karmasik alan ->", lz.analyze(noisy, [0, 0, 200, 200]))
    print("[OK] Ustunde insan ->", lz.analyze(flat, [0, 0, 200, 200], [[90, 90, 100, 110]]))
