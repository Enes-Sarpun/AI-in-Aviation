"""
RAFT tabanli optik akis kestirimi.

Onceki surumdeki kritik hata: main_tracking.py RAFT'a 0-255 araliginda float32
goruntu veriyordu. torchvision'un OpticalFlow transform'u float girdiyi [0,1]
varsayar; bu yuzden 0-255 float ile normalizasyon bozuluyor ve akis anlamsiz
(orn. 520px'lik karede -734px) cikiyordu. Burada girdi her zaman uint8 RGB'ye
cevrilerek bu hata giderildi.

CPU'da RAFT_Small bile gercek zamanli degil (~3-5 FPS). Bu durumda
FarnebackFlowEstimator otomatik devreye girer; cok daha hizlidir (>30 FPS CPU)
fakat daha az hassastir. GPU varsa her zaman RAFT kullanilir.
"""
import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

try:
    from config import RAFT_SIZE, TORCH_DEVICE
except ModuleNotFoundError:
    from ..config import RAFT_SIZE, TORCH_DEVICE


class RAFTFlowEstimator:
    """Ardisik iki kare arasindaki optik akisi (dx, dy) hesaplar (GPU)."""

    def __init__(self, size=RAFT_SIZE, device=TORCH_DEVICE):
        self.device = device
        self.size = size  # (H, W) - 8'in kati olmali
        self.weights = Raft_Small_Weights.DEFAULT
        self.model = raft_small(weights=self.weights, progress=False).to(device).eval()
        self.transforms = self.weights.transforms()

    def _to_tensor(self, frame):
        """BGR numpy (HxWx3) veya tensor -> [1,3,H,W] uint8 RGB tensor (RAFT_SIZE)."""
        if isinstance(frame, np.ndarray):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (self.size[1], self.size[0]))
            t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        else:
            t = frame
            if t.dim() == 3:
                t = t.unsqueeze(0)
            t = torch.nn.functional.interpolate(
                t.float(), size=self.size, mode="bilinear", align_corners=False
            ).squeeze(0)
            t = t.clamp(0, 255).to(torch.uint8)
        if t.dim() == 3:
            t = t.unsqueeze(0)
        return t.to(torch.uint8)

    @torch.no_grad()
    def estimate_flow(self, frame1, frame2):
        """
        Donus: numpy [2, H, W] optik akis (RAFT_SIZE olceginde, piksel/kare).
        Kanal 0 = yatay (dx), kanal 1 = dikey (dy) kayma.
        """
        t1 = self._to_tensor(frame1).to(self.device)
        t2 = self._to_tensor(frame2).to(self.device)
        img1, img2 = self.transforms(t1, t2)
        flows = self.model(img1, img2)
        flow = flows[-1][0].cpu().numpy()  # [2, H, W]
        return flow


class FarnebackFlowEstimator:
    """
    CPU icin hizli Farneback optik akis yedegi.
    GPU yokken RAFT'in yerine gecer; ayni [2, H, W] ciktisini uretir.
    RAFT kadar hassas degildir ama >30 FPS CPU performansi saglar.
    """
    def __init__(self, size=RAFT_SIZE):
        self.size = size  # (H, W)

    def estimate_flow(self, frame1, frame2):
        """Donus: numpy [2, Hf, Wf] optik akis."""
        h, w = self.size
        g1 = cv2.cvtColor(
            cv2.resize(frame1, (w, h)), cv2.COLOR_BGR2GRAY
        ).astype(np.float32)
        g2 = cv2.cvtColor(
            cv2.resize(frame2, (w, h)), cv2.COLOR_BGR2GRAY
        ).astype(np.float32)
        flow_hw2 = cv2.calcOpticalFlowFarneback(
            g1, g2, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )  # [H, W, 2]
        return flow_hw2.transpose(2, 0, 1)  # [2, H, W]


def create_flow_estimator(size=RAFT_SIZE, device=TORCH_DEVICE):
    """
    GPU varsa RAFT, yoksa Farneback dondurur.
    Cagiran kod her ikisiyle de ayni sekilde calisir (estimate_flow API'si ayni).
    """
    if device == "cpu":
        print("[BILGI] GPU bulunamadi -> Farneback optik akis (CPU mod, hizli ama yaklasik)")
        return FarnebackFlowEstimator(size=size)
    print("[BILGI] GPU mevcut -> RAFT optik akis (hassas)")
    return RAFTFlowEstimator(size=size, device=device)


if __name__ == "__main__":
    print("=== RAFT Optik Akis Testi ===")
    est = RAFTFlowEstimator()
    f1 = np.random.randint(0, 256, (2160, 3840, 3), dtype=np.uint8)
    f2 = np.random.randint(0, 256, (2160, 3840, 3), dtype=np.uint8)
    flow = est.estimate_flow(f1, f2)
    print(f"[OK] Akis haritasi boyutu: {flow.shape} (beklenen: (2, {RAFT_SIZE[0]}, {RAFT_SIZE[1]}))")
    print(f"     Ortalama dx={flow[0].mean():.3f}, dy={flow[1].mean():.3f} piksel/kare")

    print("\n=== Farneback CPU Yedek Testi ===")
    fb = FarnebackFlowEstimator()
    flow_fb = fb.estimate_flow(f1, f2)
    print(f"[OK] Farneback akis boyutu: {flow_fb.shape}")
    print(f"     Ortalama dx={flow_fb[0].mean():.3f}, dy={flow_fb[1].mean():.3f}")
