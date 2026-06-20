"""
TEKNOFEST Birinci Gorev - Gorsel Test Scripti
==============================================
Sample Train Datasets uzerinde YOLO + BoT-SORT + RAFT pipeline'ini calistirir
ve annotated sonuclari goruntur / kaydeder.

Renk kodlari:
  Tasit   -> Mavi   | HAREKET -> Kirmizi badge | DURUYOR -> Yesil badge
  Insan   -> Yesil
  UAP     -> Turuncu | INILEBILIR -> Yesil badge | INILEMEZ -> Kirmizi badge
  UAI     -> Mor     | (ayni)
  Bilinmeyen -> Gri (kesikli)

Kullanim:
  python visualize_test.py                    # 30 kare, pencere gosterir
  python visualize_test.py --limit 50 --save  # 50 kare, PNG olarak kaydeder
  python visualize_test.py --start 1029       # belirli frame'den basla
  python visualize_test.py --video            # MP4 olustur
"""
import sys
import io
import re
import argparse
import time
from pathlib import Path

try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except Exception:
    pass

import cv2
import numpy as np

# ============================================================
# Yollar
# ============================================================
BASE = Path(__file__).resolve().parent
PIPELINE_DIR = BASE.parent / "pipeline"
IMAGES_DIR   = BASE / "data" / "Images"
OUT_DIR      = BASE / "viz_output"

sys.path.insert(0, str(PIPELINE_DIR))

from src.tracker import FrameProcessor

# ============================================================
# Cizim sabitleri
# ============================================================
# BGR renkleri
COLOR = {
    0: (220, 100,  30),   # Tasit  - mavi-turuncu
    1: ( 40, 180,  40),   # Insan  - yesil
    2: ( 30, 150, 240),   # UAP    - turuncu
    3: (160,  60, 200),   # UAI    - mor
   -1: (120, 120, 120),   # bilinmeyen - gri
}
CLASS_NAMES = {0: "Tasit", 1: "Insan", 2: "UAP", 3: "UAI", -1: "???"}

BADGE_MOVE  = (( 30,  30, 220), "HAREKET")    # kirmizi
BADGE_STOP  = (( 30, 180,  30), "DURUYOR")    # yesil
BADGE_LAND  = (( 30, 200,  30), "INILEBILIR") # yesil
BADGE_NOLAND= ((  0,  0,  200), "INILEMEZ")   # kirmizi
BADGE_NA    = ((150, 150, 150), "---")         # gri

FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_SMALL = cv2.FONT_HERSHEY_SIMPLEX
THICKNESS  = 2

# Goruntu ekrana sigarken en buyuk boyut
MAX_DISPLAY_W = 1600
MAX_DISPLAY_H = 900


def resize_for_display(img):
    h, w = img.shape[:2]
    scale = min(MAX_DISPLAY_W / w, MAX_DISPLAY_H / h, 1.0)
    if scale < 1.0:
        nw, nh = int(w * scale), int(h * scale)
        return cv2.resize(img, (nw, nh))
    return img


def draw_label_bg(img, text, tl, color, font=FONT_SMALL, fscale=0.55, thick=1):
    """Metin arkasina renkli arka plan kutusu cizer. Sol-ust kose = tl."""
    (tw, th), bl = cv2.getTextSize(text, font, fscale, thick)
    x, y = tl
    cv2.rectangle(img, (x, y - th - bl - 2), (x + tw + 4, y + 2), color, -1)
    cv2.putText(img, text, (x + 2, y - bl), font, fscale, (255, 255, 255), thick, cv2.LINE_AA)
    return th + bl + 4  # yükseklik


def draw_detection(img, d, motion_status, landing_status):
    x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
    cid   = d["class_id"]
    color = COLOR.get(cid, COLOR[-1])
    lbl   = CLASS_NAMES.get(cid, "???")
    conf  = d.get("conf", 0.0)
    tid   = d.get("track_id")

    # --- Bounding box ---
    if cid == -1:
        # Bilinmeyen: kesikli (kaba simülasyon - 5px parcali)
        pts = [(x1,y1,x2,y1),(x2,y1,x2,y2),(x2,y2,x1,y2),(x1,y2,x1,y1)]
        for (ax,ay,bx,by) in pts:
            length = max(abs(bx-ax), abs(by-ay))
            segs = max(1, length // 10)
            for s in range(segs):
                if s % 2 == 0:
                    p1 = (ax + (bx-ax)*s//segs, ay + (by-ay)*s//segs)
                    p2 = (ax + (bx-ax)*(s+1)//segs, ay + (by-ay)*(s+1)//segs)
                    cv2.line(img, p1, p2, color, THICKNESS)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, THICKNESS)

    # --- Sinif etiketi ---
    tid_str = f"#{tid}" if tid is not None else ""
    header  = f"{lbl}{tid_str} {conf:.2f}"
    label_h = draw_label_bg(img, header, (x1, y1), color)

    # --- Durum rozeti (badge) ---
    badge_y = y1 + label_h + 2

    # motion_status (Tasit icin)
    if cid == 0:
        if motion_status == 1:
            bc, bt = BADGE_MOVE
        elif motion_status == 0:
            bc, bt = BADGE_STOP
        else:
            bc, bt = BADGE_NA
        draw_label_bg(img, bt, (x1, badge_y), bc, fscale=0.48)

    # landing_status (UAP/UAI icin)
    elif cid in (2, 3):
        if landing_status == 1:
            bc, bt = BADGE_LAND
        elif landing_status == 0:
            bc, bt = BADGE_NOLAND
        else:
            bc, bt = BADGE_NA
        draw_label_bg(img, bt, (x1, badge_y), bc, fscale=0.48)


def draw_overlay(img, payload, frame_id, fps, flow_available):
    """Tum payload objelerini cizer + sol ust koseye durum bilgisi."""
    n_obj  = len(payload["detected_objects"])
    n_und  = len(payload["detected_undefined_objects"])
    trans  = payload["detected_translations"]

    for d_raw in payload["detected_objects"]:
        # payload dict'teki motion/landing string -> int
        ms = int(d_raw["motion_status"])
        ls = int(d_raw["landing_status"])
        draw_detection(img, {
            "bbox":     [d_raw["top_left_x"], d_raw["top_left_y"],
                         d_raw["bottom_right_x"], d_raw["bottom_right_y"]],
            "class_id": d_raw["_class_id"],  # eklendi (asagida)
            "conf":     d_raw.get("_conf", 0.0),
            "track_id": d_raw.get("_track_id"),
        }, ms, ls)

    for u in payload["detected_undefined_objects"]:
        draw_detection(img, {
            "bbox":     [u["top_left_x"], u["top_left_y"],
                         u["bottom_right_x"], u["bottom_right_y"]],
            "class_id": -1, "conf": 0.0, "track_id": u.get("object_id"),
        }, -1, -1)

    # Sag alt köse: oteleme
    if trans:
        t = trans[0]
        tx = round(t["translation_x"], 3)
        ty = round(t["translation_y"], 3)
        tz = round(t["translation_z"], 3)
        tstr = f"dx={tx:+.3f}  dy={ty:+.3f}  dz={tz:+.3f}"
        h, w = img.shape[:2]
        draw_label_bg(img, tstr, (10, h - 10), (60, 60, 60), fscale=0.45)

    # Sol ust: FPS + frame bilgisi
    info_lines = [
        f"Frame ID: {frame_id}",
        f"FPS: {fps:.1f}",
        f"Tanimli: {n_obj}  Tanimsiz: {n_und}",
        f"Optik Akis: {'RAFT/Farneback' if flow_available else 'Bekleniyor...'}",
    ]
    y = 24
    for line in info_lines:
        draw_label_bg(img, line, (10, y), (40, 40, 40), fscale=0.5)
        y += 22


# ============================================================
# Goruntu siralamasini sayiya gore yap (Frame_3 (10) < Frame_3 (100))
# ============================================================
def sort_key(p: Path):
    m = re.search(r"\((\d+)\)", p.stem)
    return int(m.group(1)) if m else 0


def get_frame_id(p: Path):
    m = re.search(r"\((\d+)\)", p.stem)
    return int(m.group(1)) if m else 0


def main():
    ap = argparse.ArgumentParser(description="Gorsel pipeline testi")
    ap.add_argument("--limit", type=int, default=30,
                    help="Kac kare isleneceği (default: 30)")
    ap.add_argument("--start", type=int, default=None,
                    help="Hangi frame numarasindan baslayacagi (orn. 1029)")
    ap.add_argument("--save",  action="store_true",
                    help="Annotated kareleri PNG olarak kaydet")
    ap.add_argument("--video", action="store_true",
                    help="MP4 video olustur")
    ap.add_argument("--no_window", action="store_true",
                    help="Pencere acma (sunucu ortami)")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="YOLO confidence esigi")
    args = ap.parse_args()

    IMAGE_EXTS = {".webp", ".png", ".jpg", ".jpeg", ".bmp"}
    all_paths = sorted(
        [p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS],
        key=sort_key
    )

    # --start filtresi
    if args.start is not None:
        all_paths = [p for p in all_paths if get_frame_id(p) >= args.start]

    paths = all_paths[:args.limit]

    if not paths:
        print(f"[HATA] {IMAGES_DIR} icinde goruntu bulunamadi!")
        return

    print(f"\n{'='*60}")
    print(f"  TEKNOFEST Gorsel Test")
    print(f"  {len(paths)} kare | Kaynak: {IMAGES_DIR.name}")
    print(f"  Agirlik: {PIPELINE_DIR}/weights/best.pt")
    print(f"{'='*60}\n")

    # Pipeline baslatma
    import config as C
    C.DETECT_CONF = args.conf
    proc = FrameProcessor()

    # Cikti klasoru
    if args.save or args.video:
        OUT_DIR.mkdir(exist_ok=True)
        print(f"[OK] Cikti klasoru: {OUT_DIR}\n")

    # Video yazici
    writer = None

    if not args.no_window:
        cv2.namedWindow("Teknofest - Pipeline Test", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Teknofest - Pipeline Test", MAX_DISPLAY_W, MAX_DISPLAY_H)

    stats = {"tasit": 0, "insan": 0, "uap": 0, "uai": 0, "hareket": 0, "duruyor": 0,
             "inilebilir": 0, "inilemez": 0, "unknown": 0}
    prev_had_flow = False

    for i, p in enumerate(paths):
        frame = cv2.imread(str(p))
        if frame is None:
            print(f"[UYARI] Okunamadi: {p.name}")
            continue

        fid = get_frame_id(p)
        t0  = time.time()
        payload = proc.process(frame, frame_id=fid)
        dt  = time.time() - t0
        fps = 1.0 / dt if dt > 0 else 0.0

        # ---- Payload'a class_id / conf / track_id ekle (formatter str yapiyor) ----
        # Tracker'dan dogrudan almak icin: proc'un son dets'ini saklayabiliriz
        # Simdilik payload'u yeniden zenginlestirelim
        # (Tracker: detected_objects[i] class_id, conf, track_id iceriyor mu?)
        # output_formatter sadece cls URL, landing, motion, bbox koyuyor;
        # class_id'yi tekrar almamiz gerekiyor -> _enrich() ile cikalim.
        _enrich_payload(payload, proc)

        flow_available = (proc._frame_count > 1)

        # Goruntuyu annotate et
        vis = frame.copy()
        draw_overlay(vis, payload, fid, fps, flow_available)

        # Konsol
        n_obj = len(payload["detected_objects"])
        n_und = len(payload["detected_undefined_objects"])

        for d in payload["detected_objects"]:
            cid = d["_class_id"]
            ms  = int(d["motion_status"])
            ls  = int(d["landing_status"])
            if cid == 0:
                stats["tasit"] += 1
                if ms == 1: stats["hareket"] += 1
                elif ms == 0: stats["duruyor"] += 1
            elif cid == 1: stats["insan"] += 1
            elif cid == 2:
                stats["uap"] += 1
                if ls == 1: stats["inilebilir"] += 1
                elif ls == 0: stats["inilemez"] += 1
            elif cid == 3:
                stats["uai"] += 1
                if ls == 1: stats["inilebilir"] += 1
                elif ls == 0: stats["inilemez"] += 1
        stats["unknown"] += n_und

        cid_strs = [CLASS_NAMES.get(d["_class_id"], "?") for d in payload["detected_objects"]]
        print(f"  [{i+1:>3}/{len(paths)}] id={fid:>5} | "
              f"{fps:5.1f} FPS | obj={n_obj} {cid_strs} | und={n_und}")

        # Video writer baslat
        if args.video and writer is None:
            h, w = frame.shape[:2]
            out_v = OUT_DIR / "test_video.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_v), fourcc, 10.0, (w, h))
            print(f"[OK] Video yaziliyor: {out_v}")

        if args.video and writer is not None:
            writer.write(vis)

        if args.save:
            out_p = OUT_DIR / f"viz_{fid:05d}.jpg"
            # 4K'yi yariya indir (dosya boyutu icin)
            h, w = vis.shape[:2]
            save_vis = cv2.resize(vis, (w//2, h//2)) if w > 2000 else vis
            cv2.imwrite(str(out_p), save_vis, [cv2.IMWRITE_JPEG_QUALITY, 90])

        if not args.no_window:
            display = resize_for_display(vis)
            cv2.imshow("Teknofest - Pipeline Test", display)
            key = cv2.waitKey(1)
            if key == ord("q") or key == 27:
                print("\n[BILGI] Kullanici tarafindan durduruldu.")
                break
            elif key == ord("s"):
                snap = OUT_DIR / f"snap_{fid:05d}.jpg"
                OUT_DIR.mkdir(exist_ok=True)
                cv2.imwrite(str(snap), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
                print(f"\n[OK] Ekran goruntüsü: {snap}")

    if writer is not None:
        writer.release()
        print(f"\n[OK] Video kaydedildi: {OUT_DIR / 'test_video.mp4'}")
    if not args.no_window:
        cv2.destroyAllWindows()

    # ---- Ozet istatistikler ----
    print(f"\n{'='*60}")
    print(f"  OZET ISTATISTIKLER ({len(paths)} kare)")
    print(f"{'='*60}")
    print(f"  Taşıt    : {stats['tasit']:>5}  "
          f"(Hareket={stats['hareket']}, Duruyor={stats['duruyor']})")
    print(f"  Insan    : {stats['insan']:>5}")
    print(f"  UAP      : {stats['uap']:>5}  "
          f"(Inilebilir={stats['inilebilir']}, Inilemez={stats['inilemez']})")
    print(f"  UAI      : {stats['uai']:>5}")
    print(f"  Bilinmez : {stats['unknown']:>5}")
    print(f"{'='*60}")
    if args.save:
        print(f"\n[OK] Annotated JPG'ler: {OUT_DIR}")


# ============================================================
# Payload'u class_id / conf / track_id ile zenginlestir
# ============================================================
def _enrich_payload(payload, proc):
    """
    proc._last_dets'teki ham Detection objelerinden class_id / conf / track_id
    bilgilerini payload'a enjekte eder (gorsellestirme icin).
    Esleme: bbox konumuna gore yapilamiyor; bunun yerine proc._last_dets listesi
    ile payload["detected_objects"] listesi ayni sirada uretiyor.
    """
    known = [d for d in proc._last_dets if d.is_known and d.class_id >= 0]
    unkn  = [d for d in proc._last_dets if not d.is_known or d.class_id < 0]

    for i, obj in enumerate(payload["detected_objects"]):
        if i < len(known):
            obj["_class_id"] = known[i].class_id
            obj["_conf"]     = known[i].conf
            obj["_track_id"] = known[i].track_id
        else:
            obj["_class_id"] = 0
            obj["_conf"]     = 0.0
            obj["_track_id"] = None

    for i, u in enumerate(payload["detected_undefined_objects"]):
        u["_class_id"]  = -1
        u["_conf"]      = unkn[i].conf if i < len(unkn) else 0.0
        u["_track_id"]  = u.get("object_id")


if __name__ == "__main__":
    main()
