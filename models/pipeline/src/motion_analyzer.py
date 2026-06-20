"""
Tasit hareket analizi (hareketli / hareketsiz).

Onceki surumdeki kavramsal hata: tum karenin ORTALAMA optik akisi "kamera
hareketi" sayilip kutu o kadar oteleniyordu; nesnenin kendi hareketi hic
ayristirilmiyordu, dolayisiyla hareketli/hareketsiz tespiti yapilamiyordu.

Dogru yaklasim: arka plan akisi (kamera ego-hareketi) ile nesne icindeki akisi
ayri ayri olcup farkina (residual) bakmak. Nesne, arka plandan belirgin sekilde
farkli hareket ediyorsa "hareketli"dir.
"""
import numpy as np

try:
    import config as C
except ModuleNotFoundError:
    from .. import config as C


class MotionAnalyzer:
    def __init__(self, residual_thresh=C.MOTION_RESIDUAL_THRESH):
        self.residual_thresh = residual_thresh

    @staticmethod
    def _background_flow(flow):
        """Tum kare uzerinden medyan akis = kamera ego-hareketi (gurbuze)."""
        bg_dx = float(np.median(flow[0]))
        bg_dy = float(np.median(flow[1]))
        return bg_dx, bg_dy

    def analyze(self, flow, bbox, frame_shape):
        """
        flow: numpy [2, Hf, Wf] (RAFT_SIZE olceginde)
        bbox: [x1,y1,x2,y2] orijinal piksel koordinatlari
        frame_shape: (H, W) orijinal kare boyutu
        Donus: (motion_status, residual_magnitude)
        """
        Hf, Wf = flow.shape[1], flow.shape[2]
        H, W = frame_shape[:2]
        sx, sy = Wf / W, Hf / H

        x1 = max(0, int(bbox[0] * sx)); y1 = max(0, int(bbox[1] * sy))
        x2 = min(Wf, int(bbox[2] * sx)); y2 = min(Hf, int(bbox[3] * sy))
        if x2 <= x1 or y2 <= y1:
            return C.MOTION_STATUS_STATIONARY, 0.0

        bg_dx, bg_dy = self._background_flow(flow)

        obj_dx = float(np.median(flow[0, y1:y2, x1:x2]))
        obj_dy = float(np.median(flow[1, y1:y2, x1:x2]))

        # Arka plana gore kalan (gercek nesne) hareketi
        res = np.hypot(obj_dx - bg_dx, obj_dy - bg_dy)

        status = (C.MOTION_STATUS_MOVING if res > self.residual_thresh
                  else C.MOTION_STATUS_STATIONARY)
        return status, float(res)


if __name__ == "__main__":
    print("=== Hareket Analizi Testi ===")
    H, W = 2160, 3840
    flow = np.zeros((2, 520, 520), dtype=np.float32)
    flow[0] = 2.0  # kamera saga kayiyor (her yer +2 dx)
    # Hareketsiz nesne: arka planla ayni akis -> residual ~0
    ma = MotionAnalyzer()
    s_static, r_static = ma.analyze(flow, [100, 100, 300, 300], (H, W))
    # Hareketli nesne: kendi bolgesinde farkli akis
    flow[0, 20:60, 20:60] = 10.0
    s_move, r_move = ma.analyze(flow, [W*20/520, H*20/520, W*60/520, H*60/520], (H, W))
    print(f"[OK] Hareketsiz -> status={s_static}, residual={r_static:.2f}")
    print(f"[OK] Hareketli  -> status={s_move}, residual={r_move:.2f}")
