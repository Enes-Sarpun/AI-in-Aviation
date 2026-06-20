"""
Kare basina tum yan-gorevleri birlestiren orkestrator.

Akis (her kare icin):
  1) YOLO + BoT-SORT  -> tespit + iz kimligi
  2) RAFT (onceki kareyle) -> optik akis
  3) Tasit icin hareket analizi (motion_status)
  4) UAP/UAI icin inis analizi (landing_status)
  5) Kamera oteleme kestirimi (detected_translations)
  6) Bilinmeyen nesneler (detected_undefined_objects)
  7) Teknofest JSON payload uretimi (+ istege bagli gonderim)
"""
try:
    import config as C
    from src.detector import ObjectDetector
    from src.raft_flow import create_flow_estimator
    from src.motion_analyzer import MotionAnalyzer
    from src.landing_analyzer import LandingZoneAnalyzer
    from src.translation_estimator import TranslationEstimator
    from src.output_formatter import build_payload, send_payload
except ModuleNotFoundError:
    import config as C
    from detector import ObjectDetector
    from raft_flow import create_flow_estimator
    from motion_analyzer import MotionAnalyzer
    from landing_analyzer import LandingZoneAnalyzer
    from translation_estimator import TranslationEstimator
    from output_formatter import build_payload, send_payload


class FrameProcessor:
    def __init__(self, weights=None, enable_landing=True, enable_motion=True):
        print("Sistem baslatiliyor...")
        self.detector = ObjectDetector(weights=weights)
        # GPU varsa RAFT, CPU'da Farneback otomatik secilir
        self.raft = create_flow_estimator(device=C.TORCH_DEVICE)
        self.motion = MotionAnalyzer() if enable_motion else None
        self.landing = LandingZoneAnalyzer() if enable_landing else None
        self.translation = TranslationEstimator()
        self.prev_frame = None
        self._undef_counter = 0
        self._frame_count = 0
        self._last_dets = []   # son karedeki ham Detection listesi (gorsellestirme icin)
        print("[OK] Tum moduller hazir: YOLO+BoT-SORT, Optik Akis, Hareket, Inis, Oteleme.\n")

    def process(self, frame, frame_id):
        """
        frame: BGR numpy (HxWx3)
        frame_id: sunucu kare kimligi
        Donus: Teknofest JSON payload (dict)
        """
        dets = self.detector.track(frame)
        self._last_dets = dets  # gorsellestirme icin sakla

        flow = None
        if self.prev_frame is not None:
            flow = self.raft.estimate_flow(self.prev_frame, frame)
        else:
            print("[BILGI] Ilk kare: optik akis hesaplanamaz "
                  "(motion_status hareketli araclar icin bu karede -1 kalir).")

        translation = self.translation.estimate(flow)

        detected_objects = []
        undefined_objects = []

        for d in dets:
            if not d.is_known or d.class_id < 0:
                self._undef_counter += 1
                undefined_objects.append({
                    "object_id": d.track_id if d.track_id is not None else self._undef_counter,
                    "bbox": d.bbox,
                })
                continue

            motion_status = C.MOTION_STATUS_NA
            landing_status = C.LANDING_STATUS_NA

            if (self.motion is not None and d.class_id == C.VEHICLE_CLASS_ID
                    and flow is not None):
                motion_status, _ = self.motion.analyze(flow, d.bbox, frame.shape)

            if self.landing is not None and d.class_id in C.LANDING_CLASS_IDS:
                landing_status, _ = self.landing.analyze(frame, d.bbox)

            detected_objects.append({
                "class_id": d.class_id,
                "motion_status": motion_status,
                "landing_status": landing_status,
                "bbox": d.bbox,
            })

        self.prev_frame = frame
        self._frame_count += 1
        return build_payload(frame_id, detected_objects, translation, undefined_objects)

    def process_and_send(self, frame, frame_id, endpoint=None):
        payload = self.process(frame, frame_id)
        ok, info = send_payload(payload, endpoint=endpoint)
        return payload, ok, info
