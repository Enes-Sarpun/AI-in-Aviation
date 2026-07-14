"""
tracker.py
==========
Basit ve hızlı bir IoU bazlı takipçi.
"""

class IoUTracker:
    def __init__(self):
        self.last_bbox = None # [x1, y1, x2, y2]

    def update(self, new_bbox):
        self.last_bbox = new_bbox

    def calculate_iou(self, box1, box2):
        # Kesişim alanını ve Birleşim alanını hesapla
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union = area1 + area2 - intersection
        return intersection / (union + 1e-6)

    def is_target_near_memory(self, current_bbox, threshold=0.3):
        if self.last_bbox is None:
            return False
        return self.calculate_iou(self.last_bbox, current_bbox) > threshold