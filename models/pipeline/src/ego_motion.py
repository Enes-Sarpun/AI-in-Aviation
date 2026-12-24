"""
Yogun optik akistan kamera (IHA) hareketi kestirimi.

BoT-SORT'un orijinal Kuresel Hareket Telafisi (GMC) seyrek kose noktalarina
dayanir; dokusuz veya kalabalik sahnede yeterli nokta bulamayinca bozulur.
Burada ayni donusum RAFT'in YOGUN akis alanindan hesaplanir:

  1) Akis alanindan duzgun bir izgarada noktalar orneklenir
     (onceki karedeki tespit kutularinin ici disarida birakilir).
  2) RANSAC ile benzerlik donusumu (donme + olcek + oteleme) oturtulur.
  3) Donusum iki yerde kullanilir:
       - FlowGMC      : BoT-SORT Kalman filtresine kamera telafisi
       - residual_flow: hareket analizinde kameradan arindirilmis akis
"""
import cv2
import numpy as np

try:
    import config as C
except ModuleNotFoundError:
    from .. import config as C


class EgoMotion:
    """Tek bir kare cifti icin kamera hareketi (onceki kare -> simdiki kare)."""
    __slots__ = ("warp", "inlier_ratio", "reliable")

    def __init__(self, warp, inlier_ratio, reliable):
        self.warp = warp                  # 2x3 donusum, ORIJINAL piksel olceginde
        self.inlier_ratio = inlier_ratio  # RANSAC'a uyan nokta orani
        self.reliable = reliable          # False ise warp yalnizca medyan otelemedir


def estimate_ego_motion(flow, frame_shape, exclude_boxes=()):
    """
    flow: numpy [2, Hf, Wf], onceki kareden simdiki kareye akis (akis olceginde)
    frame_shape: (H, W) orijinal kare boyutu
    exclude_boxes: onceki karedeki nesne kutulari (orijinal piksel)
    """
    Hf, Wf = flow.shape[1:]
    H, W = frame_shape[:2]
    scale = np.array([W / Wf, H / Hf], dtype=np.float32)

    step = C.EGO_GRID_STEP
    ys, xs = np.mgrid[step // 2:Hf:step, step // 2:Wf:step]
    xs, ys = xs.ravel(), ys.ravel()
    src = np.stack([xs, ys], axis=1).astype(np.float32) * scale
    dst = src + flow[:, ys, xs].T.astype(np.float32) * scale

    keep = np.ones(len(src), dtype=bool)
    for x1, y1, x2, y2 in exclude_boxes:
        keep &= ~((src[:, 0] >= x1) & (src[:, 0] <= x2)
                  & (src[:, 1] >= y1) & (src[:, 1] <= y2))
    # Kareyi neredeyse tamamen nesneler kapliyorsa maske ise yaramaz; hepsini kullan
    if keep.sum() >= 0.2 * len(src):
        src, dst = src[keep], dst[keep]

    warp, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC,
        ransacReprojThreshold=C.EGO_RANSAC_THRESH * float(scale.max()))
    ratio = float(inliers.mean()) if inliers is not None else 0.0

    if warp is None or not np.isfinite(warp).all() or ratio < C.EGO_MIN_INLIER_RATIO:
        shift = np.median(dst - src, axis=0)
        warp = np.array([[1, 0, shift[0]], [0, 1, shift[1]]], dtype=np.float64)
        return EgoMotion(warp, ratio, False)
    return EgoMotion(warp, ratio, True)


def residual_flow(flow, ego, frame_shape):
    """Akistan kamera hareketini cikarir. Donus: [2, Hf, Wf], akis olceginde."""
    Hf, Wf = flow.shape[1:]
    H, W = frame_shape[:2]
    sx, sy = W / Wf, H / Hf
    ys, xs = np.mgrid[0:Hf, 0:Wf].astype(np.float32)
    a = ego.warp
    cam_dx = (a[0, 0] * xs * sx + a[0, 1] * ys * sy + a[0, 2]) / sx - xs
    cam_dy = (a[1, 0] * xs * sx + a[1, 1] * ys * sy + a[1, 2]) / sy - ys
    return np.stack([flow[0] - cam_dx, flow[1] - cam_dy]).astype(np.float32)


class FlowGMC:
    """
    ultralytics GMC sinifinin yerine gecen, yogun akis tabanli telafi.
    BoT-SORT her karede apply() cagirir; donusum set() ile onceden verilir.
    """
    method = "raft"

    def __init__(self):
        self._warp = None

    def set(self, ego):
        self._warp = None if ego is None else ego.warp

    def apply(self, raw_frame, detections=None):
        warp, self._warp = self._warp, None   # her donusum yalnizca bir kare icin gecerli
        return np.eye(2, 3) if warp is None else np.asarray(warp, dtype=np.float64)

    def reset_params(self):
        self._warp = None


if __name__ == "__main__":
    print("=== Kamera Hareketi Kestirimi Testi ===")
    H, W, Hf, Wf = 1080, 1920, 520, 520
    c, s = np.cos(0.02), np.sin(0.02)
    true = np.array([[c, -s, 12.0], [s, c, -7.0]])
    ys, xs = np.mgrid[0:Hf, 0:Wf].astype(np.float32)
    X, Y = xs * W / Wf, ys * H / Hf
    f = np.stack([(true[0, 0] * X + true[0, 1] * Y + true[0, 2] - X) * Wf / W,
                  (true[1, 0] * X + true[1, 1] * Y + true[1, 2] - Y) * Hf / H])
    ego = estimate_ego_motion(f, (H, W))
    print(f"[OK] En buyuk katsayi hatasi: {np.abs(ego.warp - true).max():.4f}")
