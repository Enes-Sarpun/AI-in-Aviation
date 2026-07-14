"""
ai_core.py (Yapay Zeka Çekirdeği - Final Sürüm)
"""

import cv2
import torch
import numpy as np
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from transformers import OwlViTProcessor, OwlViTForObjectDetection
from tracker import IoUTracker

class AIEngine:
    def __init__(self, ref_image_path="test_data/normal/ref_object.jpg"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[YAPAY ZEKA] Modeller Yükleniyor... ({self.device.upper()})")
        
        self.dino_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        self.dino_model = AutoModel.from_pretrained("facebook/dinov2-base").to(self.device).eval()
        self.owl_processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
        self.owl_model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32").to(self.device).eval()
        
        self.tracker = IoUTracker()
        self.state = "SEARCHING"
        self.ref_path = ref_image_path
        
        ref_pil = Image.open(ref_image_path).convert("RGB")
        inputs_ref = self.dino_processor(images=ref_pil, return_tensors="pt").to(self.device)
        with torch.no_grad():
            self.ref_features = self.dino_model(**inputs_ref).last_hidden_state[:, 0, :]
            
        print("[YAPAY ZEKA] Sistem Hazır!")

    def is_valid_extension(self, filename):
        """Şartname Madde 4: Desteklenen tüm formatların kontrolü"""
        return filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))

    def detect_camera_mode(self, frame):
        b, g, r = cv2.split(frame)
        if np.max(cv2.absdiff(b, g)) < 15 and np.max(cv2.absdiff(g, r)) < 15:
            return "thermal"
        return "rgb"

    def process_frame(self, frame_bgr, frame_id, is_in_interval=True, object_id=1):
        """Güncellenmiş: Format kontrolü ve dinamik object_id desteği"""
        
        # Dosya uzantısı kontrolü
        if not self.is_valid_extension(frame_id):
            return {"frame": frame_id, "detected_undefined_objects": []}

        # 1. Aralık kontrolü
        if not is_in_interval:
            self.state = "SEARCHING"
            self.tracker.last_bbox = None
            return {"frame": frame_id, "detected_undefined_objects": []}

        # 2. Mod ve Eşikler
        camera_mode = self.detect_camera_mode(frame_bgr)
        if camera_mode == "thermal":
            active_thresh, owl_thresh, min_box_size, track_tol = 0.35, 0.10, 15, 0.05
        else:
            active_thresh, owl_thresh, min_box_size, track_tol = 0.28, 0.05, 5, 0.03

        # 3. OWL-ViT İşleme
        frame_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        inputs_owl = self.owl_processor(images=frame_pil, query_images=Image.open(self.ref_path).convert("RGB"), return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.owl_model.image_guided_detection(**inputs_owl)
        
        target_sizes = torch.tensor([frame_pil.size[::-1]]).to(self.device)
        results = self.owl_processor.post_process_image_guided_detection(outputs=outputs, threshold=owl_thresh, target_sizes=target_sizes)[0]
        
        detections = []
        for box in results["boxes"]:
            x1, y1, x2, y2 = box.tolist()
            if (x2 - x1) > min_box_size and (y2 - y1) > min_box_size:
                detections.append([int(x1), int(y1), int(x2), int(y2)])

        # 4. Takip Mantığı
        target_bbox = None
        if self.state == "SEARCHING":
            for bbox in detections:
                x1, y1, x2, y2 = bbox
                roi = frame_bgr[y1:y2, x1:x2]
                if roi.size > 0:
                    if self._get_dino_score(roi) >= active_thresh:
                        self.tracker.update(bbox)
                        target_bbox, self.state = bbox, "TRACKING"
                        break 
        elif self.state == "TRACKING":
            target_found = False
            for bbox in detections:
                if self.tracker.is_target_near_memory(bbox, threshold=0.1):
                    x1, y1, x2, y2 = bbox
                    roi = frame_bgr[y1:y2, x1:x2]
                    if roi.size > 0:
                        if self._get_dino_score(roi) >= (active_thresh - track_tol):
                            self.tracker.update(bbox)
                            target_bbox, target_found = bbox, True
                            break
            if not target_found:
                self.state, self.tracker.last_bbox = "SEARCHING", None

        # 5. Şartnameye uygun JSON çıktısı
        if target_bbox is not None and self.state == "TRACKING":
            return {
                "frame": frame_id,
                "detected_undefined_objects": [{
                    "object_id": object_id,  # Artık dışarıdan geliyor
                    "top_left_x": target_bbox[0],
                    "top_left_y": target_bbox[1],
                    "bottom_right_x": target_bbox[2],
                    "bottom_right_y": target_bbox[3]
                }]
            }
        return {"frame": frame_id, "detected_undefined_objects": []}

    def _get_dino_score(self, roi_bgr):
        roi_pil = Image.fromarray(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB))
        inputs_roi = self.dino_processor(images=roi_pil, return_tensors="pt").to(self.device)
        with torch.no_grad():
            roi_features = self.dino_model(**inputs_roi).last_hidden_state[:, 0, :]
            return float(F.cosine_similarity(self.ref_features, roi_features)[0])