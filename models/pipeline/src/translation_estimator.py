"""
Kamera/platform oteleme kestirimi (detected_translations: x, y, z).

Telemetri (IMU/GPS) varsa en saglikli kaynak odur; bu modul telemetri yokken
RAFT global optik akisindan kaba bir tahmin uretir:
  - x, y: arka plan medyan akisindan (kameranin yatay/dikey kaymasi)
  - z: akisin diverjansindan (genisleme -> ileri/asagi hareket)

Olcek katsayilari kalibrasyon gerektirir; config.TRANSLATION_SCALE_* ile ayarlanir.
"""
import numpy as np

try:
    import config as C
except ModuleNotFoundError:
    from .. import config as C


class TranslationEstimator:
    def __init__(self, scale_xy=C.TRANSLATION_SCALE_XY, scale_z=C.TRANSLATION_SCALE_Z):
        self.scale_xy = scale_xy
        self.scale_z = scale_z

    def estimate(self, flow):
        """
        flow: numpy [2, Hf, Wf]
        Donus: dict(translation_x, translation_y, translation_z)
        """
        if flow is None:
            return {"translation_x": 0.0, "translation_y": 0.0, "translation_z": 0.0}

        dx = float(np.median(flow[0]))
        dy = float(np.median(flow[1]))

        # Diverjans: merkeze gore disa dogru akis -> kamera ileri/asagi gidiyor
        Hf, Wf = flow.shape[1], flow.shape[2]
        ys, xs = np.mgrid[0:Hf, 0:Wf]
        cx, cy = Wf / 2.0, Hf / 2.0
        rx = (xs - cx); ry = (ys - cy)
        norm = np.sqrt(rx * rx + ry * ry) + 1e-6
        radial = (flow[0] * rx + flow[1] * ry) / norm  # her pikselin radyal akisi
        divergence = float(np.median(radial))

        return {
            "translation_x": round(dx * self.scale_xy, 5),
            "translation_y": round(dy * self.scale_xy, 5),
            "translation_z": round(divergence * self.scale_z, 5),
        }


if __name__ == "__main__":
    print("=== Oteleme Kestirimi Testi ===")
    est = TranslationEstimator()
    flow = np.zeros((2, 520, 520), dtype=np.float32)
    flow[0] = 5.0  # saga kayma
    print("[OK] Saga kayma ->", est.estimate(flow))
