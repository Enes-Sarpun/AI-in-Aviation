"""
Tasit hareket analizi (hareketli / hareketsiz).

Girdi, kamera hareketinden arindirilmis akistir (ego_motion.residual_flow):
IHA'nin otelemesi, donmesi ve irtifa degisimi cikarildiktan sonra kalan akis
yalnizca nesnenin kendi hareketidir. Kutu icindeki medyan kalan hiz esigi
asarsa tasit "hareketli"dir.

Onceki surum kamera hareketini tek bir medyan oteleme sayiyordu; IHA donerken
veya alcalirken kare kenarindaki duran tasitlar "hareketli" cikiyordu.
"""
import cv2
import numpy as np

try:
    import config as C
except ModuleNotFoundError:
    from .. import config as C


class MotionAnalyzer:
    def __init__(self, residual_thresh=C.MOTION_RESIDUAL_THRESH):
        self.residual_thresh = residual_thresh

    @staticmethod
    def _to_previous_frame(bbox, ego):
        """Akis onceki karede tanimli; simdiki kutuyu kamera hareketiyle geri tasir."""
        if ego is None:
            return bbox
        x1, y1, x2, y2 = bbox
        corners = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float64)
        pts = cv2.transform(corners, cv2.invertAffineTransform(ego.warp))[0]
        return [*pts.min(axis=0), *pts.max(axis=0)]

    def analyze(self, residual, bbox, frame_shape, ego=None):
        """
        residual: numpy [2, Hf, Wf], kameradan arindirilmis akis (RAFT_SIZE olceginde)
        bbox: [x1,y1,x2,y2] orijinal piksel koordinatlari (simdiki kare)
        frame_shape: (H, W) orijinal kare boyutu
        ego: EgoMotion; verilirse kutu onceki karedeki yerine tasinir
        Donus: (motion_status, residual_magnitude)
        """
        Hf, Wf = residual.shape[1:]
        H, W = frame_shape[:2]
        sx, sy = Wf / W, Hf / H

        bx1, by1, bx2, by2 = self._to_previous_frame(bbox, ego)
        # Uzak/kucuk tasitlar akis olceginde 1 pikselin altina inebilir: en az 1 piksel al
        x1 = max(0, int(bx1 * sx)); y1 = max(0, int(by1 * sy))
        x2 = min(Wf, int(np.ceil(bx2 * sx))); y2 = min(Hf, int(np.ceil(by2 * sy)))
        if x2 <= x1 or y2 <= y1:
            return C.MOTION_STATUS_STATIONARY, 0.0

        res = np.hypot(np.median(residual[0, y1:y2, x1:x2]),
                       np.median(residual[1, y1:y2, x1:x2]))
        status = (C.MOTION_STATUS_MOVING if res > self.residual_thresh
                  else C.MOTION_STATUS_STATIONARY)
        return status, float(res)


if __name__ == "__main__":
    print("=== Hareket Analizi Testi ===")
    H, W = 2160, 3840
    residual = np.zeros((2, 520, 520), dtype=np.float32)
    residual[0, 20:60, 20:60] = 8.0
    ma = MotionAnalyzer()
    print("[OK] Hareketsiz ->", ma.analyze(residual, [1000, 1000, 1300, 1300], (H, W)))
    print("[OK] Hareketli  ->", ma.analyze(
        residual, [W*20/520, H*20/520, W*60/520, H*60/520], (H, W)))
