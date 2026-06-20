"""
UAP / UAI inis alani analizi (inilebilir / inilemez).

Yaklasim: PatchCore tabanli anomali tespiti. "Temiz/duz/inilebilir" alan
ornekleriyle bir bellek bankasi olusturulur; cikarimda alanin ozellikleri bu
bankaya olan uzakligiyla puanlanir. Uzaklik (anomali skoru) yuksekse alan
"inilemez" kabul edilir.

Bellek bankasi (weights/patchcore_bank.pt) henuz olusturulmadiysa, sistem
kenar/doku-yogunlugu tabanli bir HEURISTIK yedek ile yine de bir karar uretir;
boylece pipeline egitim verisi olmadan da uctan uca calisir.

Bankayi olusturmak icin (inilebilir alan kirpintilariyla):
    analyzer = LandingZoneAnalyzer()
    analyzer.fit(list_of_normal_crops)   # her biri BGR numpy
    analyzer.save()
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    import config as C
except ModuleNotFoundError:
    from .. import config as C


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
        self._backbone = None
        if bank_path and bank_path.exists():
            data = torch.load(bank_path, map_location=device)
            self.bank = data["bank"].to(device)
            self.thresh = float(data.get("thresh", thresh))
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
        bank = torch.cat(feats, dim=0)
        if 0 < subsample < 1:
            idx = torch.randperm(bank.shape[0])[: int(bank.shape[0] * subsample)]
            bank = bank[idx]
        self.bank = F.normalize(bank, dim=1)
        return self

    def save(self, bank_path=C.PATCHCORE_BANK):
        if self.bank is None:
            raise RuntimeError("Once fit() cagrilmali.")
        bank_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"bank": self.bank.cpu(), "thresh": self.thresh}, bank_path)
        print(f"[OK] Bellek bankasi kaydedildi: {bank_path}")

    # ---------- Cikarim ----------
    @torch.no_grad()
    def _patchcore_score(self, crop):
        q = F.normalize(self.backbone.features(crop), dim=1)   # [N, C]
        # kosinus uzakligi = 1 - benzerlik; her patch icin en yakin banka ogesi
        sim = q @ self.bank.T                                  # [N, M]
        nn_dist = 1.0 - sim.max(dim=1).values                 # [N]
        return float(nn_dist.mean())

    @staticmethod
    def _heuristic_score(crop):
        """Kenar/doku yogunlugu: puruzlu/karmasik yuzey -> yuksek skor (inilemez)."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        return float((edges > 0).mean())

    def analyze(self, frame, bbox):
        """
        Donus: (landing_status, score)
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return C.LANDING_STATUS_NOT_LANDABLE, 1.0
        crop = frame[y1:y2, x1:x2]

        if self.bank is not None:
            score = self._patchcore_score(crop)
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
