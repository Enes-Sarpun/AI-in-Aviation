import torch

try:
    from src.yolo_backbone import YOLOFeatureExtractor
    from src.raft_flow import RAFTFlowEstimator
except ModuleNotFoundError:
    from yolo_backbone import YOLOFeatureExtractor
    from raft_flow import RAFTFlowEstimator

class FlowCompensatedTracker:
    def __init__(self, model_path="yolo26n.pt"): # İşte buradaki model_path değişkeni eksik kalmış olabilir
        print(f"Sistem {model_path} ile Başlatılıyor...")
        self.yolo = YOLOFeatureExtractor(model_path=model_path)
        self.raft = RAFTFlowEstimator()
        print("✅ Entegrasyon Başarılı: YOLO ve RAFT modülleri bağlandı.\n")

    def compensate_motion(self, frame1, frame2, prev_bboxes):
        flow_map = self.raft.estimate_flow(frame1, frame2)
        
        mean_dx = flow_map[0, 0, :, :].mean().item()
        mean_dy = flow_map[0, 1, :, :].mean().item()
        
        print(f"Kamera Hareketi Algılandı: X ekseninde {mean_dx:.2f} piksel, Y ekseninde {mean_dy:.2f} piksel kayma.")

        compensated_boxes = []
        for box in prev_bboxes:
            x1, y1, x2, y2 = box
            new_box = [x1 + mean_dx, y1 + mean_dy, x2 + mean_dx, y2 + mean_dy]
            compensated_boxes.append(new_box)
            
        return compensated_boxes