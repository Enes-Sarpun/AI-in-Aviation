"""
YOLO tespiti + BoT-SORT cok-nesneli takip.

Onceki surumde YOLO yalnizca SPPF katmanindan ozellik cekiyor, gercek tespit
HIC yapmiyordu ve BoT-SORT yoktu. Bu modul gercek tespiti ve ultralytics'in
dahili BoT-SORT takibini (track_id uretir) calistirir.

best.pt (4 sinif) yoksa COCO on-egitimli modelle calisir ve COCO siniflarini
yarisma siniflarina esler; boylece sistem best.pt gelmeden de uctan uca test edilir.
"""
import math
from pathlib import Path

from ultralytics import YOLO

try:
    import config as C
    from src.ego_motion import FlowGMC
except ModuleNotFoundError:
    from .. import config as C
    from .ego_motion import FlowGMC


# COCO (80 sinif) -> yarisma sinifi eslemesi (yalnizca fallback modunda kullanilir)
COCO_TO_COMP = {
    0: 1,    # person  -> Insan
    1: 0,    # bicycle -> Tasit
    2: 0,    # car     -> Tasit
    3: 0,    # motorcycle -> Tasit
    5: 0,    # bus     -> Tasit
    7: 0,    # truck   -> Tasit
}


class Detection:
    """Tek bir tespit/iz."""
    __slots__ = ("bbox", "conf", "class_id", "track_id", "is_known")

    def __init__(self, bbox, conf, class_id, track_id, is_known):
        self.bbox = bbox          # [x1, y1, x2, y2] orijinal piksel
        self.conf = conf
        self.class_id = class_id  # yarisma sinif id'si (0-3) veya -1 (tanimsiz)
        self.track_id = track_id  # BoT-SORT iz kimligi (int) veya None
        self.is_known = is_known  # 4 siniftan biri mi?

    def __repr__(self):
        return (f"Detection(cls={self.class_id}, id={self.track_id}, "
                f"conf={self.conf:.2f}, bbox={[round(v,1) for v in self.bbox]})")


class ObjectDetector:
    def __init__(self, weights=None, conf=C.DETECT_CONF, iou=C.DETECT_IOU,
                 imgsz=C.DETECT_IMGSZ, device=C.DEVICE):
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device

        if weights is None:
            weights = C.YOLO_WEIGHTS

        self.fallback_mode = not Path(weights).exists()
        if self.fallback_mode:
            print(f"[UYARI] {weights} bulunamadi -> FALLBACK: {C.FALLBACK_WEIGHTS} "
                  f"(COCO siniflari yarisma siniflarina eslenir, sadece test amacli).")
            weights = C.FALLBACK_WEIGHTS

        self.model = YOLO(str(weights))
        self.gmc = FlowGMC()   # BoT-SORT'un kamera telafisi (RAFT akisindan)

    def _map_class(self, raw_cls):
        """Ham model sinifini (yarisma_id, is_known) ciftine cevirir."""
        if self.fallback_mode:
            if raw_cls in COCO_TO_COMP:
                return COCO_TO_COMP[raw_cls], True
            return -1, False
        # Gercek model: 0-3 zaten yarisma siniflari
        if 0 <= raw_cls < C.NUM_CLASSES:
            return raw_cls, True
        return -1, False

    def track(self, frame, ego=None):
        """
        Bir kare uzerinde tespit + BoT-SORT takibi yapar.
        ego: EgoMotion (onceki kare -> bu kare). Verilirse iz konumlari
             eslestirmeden once kamera hareketine gore duzeltilir.
        Donus: list[Detection]
        """
        self.gmc.set(ego)
        results = self.model.track(
            source=frame,
            persist=True,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            tracker=C.TRACKER_CFG,
            device=self.device,
            verbose=False,
        )
        # Takipci ilk track() cagrisinda olusur; ilk karede telafi zaten birim matristir.
        for tracker in self.model.predictor.trackers:
            tracker.gmc = self.gmc
        return self._parse(results)

    def detect(self, frame):
        """Takipsiz salt tespit (ilk kare / tekil goruntu icin)."""
        results = self.model.predict(
            source=frame, conf=self.conf, iou=self.iou,
            imgsz=self.imgsz, device=self.device, verbose=False,
        )
        return self._parse(results)

    def _parse(self, results):
        dets = []
        for r in results:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = (boxes.id.cpu().numpy().astype(int)
                   if boxes.id is not None else [None] * len(boxes))
            for i in range(len(boxes)):
                comp_cls, is_known = self._map_class(int(clss[i]))
                dets.append(Detection(
                    bbox=[float(v) for v in xyxy[i]],
                    conf=float(confs[i]),
                    class_id=comp_cls,
                    track_id=(int(ids[i]) if ids[i] is not None
                               and not math.isnan(float(ids[i])) else None),
                    is_known=is_known,
                ))
        return dets


if __name__ == "__main__":
    import numpy as np
    print("=== YOLO + BoT-SORT Testi ===")
    det = ObjectDetector()
    frame = np.random.randint(0, 256, (720, 1280, 3), dtype=np.uint8)
    out = det.track(frame)
    print(f"[OK] {len(out)} tespit dondu (rastgele goruntude genelde 0 normaldir).")
