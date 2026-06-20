"""
TEKNOFEST Birinci Gorev - YOLO egitimi.

data.yaml uzerinden 4 sinifli (Tasit, Insan, UAP, UAI) YOLO modeli egitir,
en iyi agirligi (best.pt) pipeline'in weights/ klasorune kopyalar.

Kullanim:
  python train.py                       # varsayilan ayarlar
  python train.py --model yolo11n.pt --imgsz 768 --batch 16 --epochs 60
  python train.py --cls_pw "1,1,4,4"   # UAP/UAI'ye 4x agirlik (nadir sinif icin)
"""
import sys
import io
import shutil
import argparse
from pathlib import Path

try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except Exception:
    pass

import torch
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
DATA = BASE / "data.yaml"
PIPELINE_WEIGHTS = BASE.parent / "pipeline" / "weights" / "best.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",   default="yolo11s.pt",
                    help="Baslangic agirligi (yolo11s.pt, yolo11n.pt, vb.)")
    ap.add_argument("--imgsz",   type=int, default=960,
                    help="Egitim goruntu boyutu (kucuk/uzak hedefler icin >= 960 onerilir)")
    ap.add_argument("--batch",   type=int, default=8)
    ap.add_argument("--epochs",  type=int, default=100)
    ap.add_argument("--patience",type=int, default=20,
                    help="Early stopping sabri (epoch sayisi)")
    ap.add_argument("--name",    default="teknofest_yolo11s",
                    help="runs/ altindaki cikti klasorü adi")
    ap.add_argument("--cls_pw",  default="1,1,3,3",
                    help="Her sinif icin pozitif ornek agirligi (cls_pw). "
                         "UAP/UAI nadir ise yuksek tutun. Ornek: '1,1,3,3'")
    args = ap.parse_args()

    # cls_pw parse
    try:
        cls_pw_list = [float(x) for x in args.cls_pw.split(",")]
        if len(cls_pw_list) != 4:
            raise ValueError("4 deger olmali")
    except Exception as e:
        print(f"[HATA] --cls_pw hatali format: {e}. Varsayilan 1,1,3,3 kullanilacak.")
        cls_pw_list = [1.0, 1.0, 3.0, 3.0]

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {'GPU ' + torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")
    print(f"Model: {args.model} | imgsz: {args.imgsz} | batch: {args.batch} | epochs: {args.epochs}")
    print(f"cls_pw: {cls_pw_list}  (UAP={cls_pw_list[2]:.1f}x, UAI={cls_pw_list[3]:.1f}x)")

    model = YOLO(args.model)
    results = model.train(
        data=str(DATA),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        patience=args.patience,

        # ---- Kucuk/uzak hava hedefleri icin augmentasyon ----
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, translate=0.1, scale=0.5,
        fliplr=0.5, flipud=0.1,
        mosaic=1.0, mixup=0.1, copy_paste=0.1,

        # ---- Multi-scale: her batch farkli boyut -> kucuk nesne genellemesi ----
        multi_scale=True,

        # ---- Optimizer ----
        optimizer="AdamW", lr0=0.001, lrf=0.01,
        warmup_epochs=3, cos_lr=True,

        # ---- Kayip agirliklari ----
        box=7.5,   # bbox regresyon kaybi
        cls=1.0,   # siniflandirma kaybi
        dfl=1.5,   # distribution focal loss (bbox kalitesi)

        # ---- Nadir sinif (UAP/UAI) pozitif agirlik ----
        cls_pw=cls_pw_list,

        # ---- Kayit ----
        workers=8, seed=42, plots=True, save=True,
        project=str(BASE / "runs"), name=args.name, exist_ok=True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n[OK] Egitim bitti. En iyi agirlik: {best}")

    if best.exists():
        PIPELINE_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, PIPELINE_WEIGHTS)
        print(f"[OK] Pipeline'a kopyalandi: {PIPELINE_WEIGHTS}")

    print("\n--- Val degerlendirmesi ---")
    metrics = model.val(data=str(DATA), imgsz=args.imgsz, device=device, verbose=True)
    print(f"mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")
    # Sinif bazli AP
    if hasattr(metrics.box, "ap_class_index"):
        for i, cid in enumerate(metrics.box.ap_class_index):
            name = {0: "Tasit", 1: "Insan", 2: "UAP", 3: "UAI"}.get(int(cid), str(cid))
            print(f"  AP50[{name}]: {metrics.box.ap50[i]:.4f}")


if __name__ == "__main__":
    main()
