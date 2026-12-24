"""
TEKNOFEST Birinci Gorev - uctan uca calistirma.

Bir kare klasoru veya video uzerinde:
  YOLO+BoT-SORT tespit/takip -> RAFT akis -> hareket/inis analizi ->
  oteleme kestirimi -> Teknofest JSON ciktisi (+ istege bagli sunucuya gonderim).

Kullanim:
  python main_tracking.py --frames "yol/klasor"            # kare klasoru
  python main_tracking.py --video "yol/video.mp4"          # video
  python main_tracking.py --frames "..." --send            # sunucuya da gonder
  python main_tracking.py --frames "..." --save out.json   # JSON'lari dosyaya yaz
  python main_tracking.py --frames "..." --gt konum.csv    # Gorev 2 icin saglikli konumlar
Argumansiz calistirilirsa ornek veri klasorunu otomatik dener.
"""
import sys
import io
import csv
import json
import time
import argparse
from pathlib import Path

# Windows Turkce konsolda (cp1254) Unicode cikti hatasini onle
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except Exception:
    pass

import cv2

from src.tracker import FrameProcessor

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_FRAMES = Path(__file__).resolve().parents[1] / "training" / "data" / "Images"


def iter_frame_paths(folder, limit=None):
    paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    return paths[:limit] if limit else paths


def extract_frame_id(path: Path, fallback_index: int, offset: int = 0) -> int:
    """
    Dosya adindaki ilk sayiyi frame ID olarak kullanir.
    Ornek: 'frame_004000.PNG' -> 4000
    Sayi bulunamazsa 'fallback_index + offset' doner.
    'offset' sunucu frame ID'lerinin 0'dan degil baska bir degerden baslamamasi icin.
    """
    import re
    m = re.search(r"(\d+)", path.stem)
    if m:
        return int(m.group(1)) + offset
    return fallback_index + offset


def load_gt(path):
    """
    Konum bilgisinin saglikli oldugu kareler. CSV basliklari: frame_id,x,y,z (metre).
    Dosyada olmayan kareler ORB-SLAM3 ile kestirilir.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {int(r["frame_id"]): (float(r["x"]), float(r["y"]), float(r["z"]))
                for r in csv.DictReader(f)}


def run_on_frames(folder, limit, send, save_path, frame_offset=0, gt=None):
    paths = iter_frame_paths(folder, limit)
    if not paths:
        print(f"[HATA] {folder} icinde goruntu bulunamadi.")
        return
    print(f"=== Kare klasoru: {folder} ({len(paths)} kare) ===\n")

    proc = FrameProcessor()
    all_payloads = []
    for i, p in enumerate(paths):
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        # Frame ID: dosya adindaki sayiyi kullan (orn. frame_004000.PNG -> 4000)
        fid = extract_frame_id(p, fallback_index=i, offset=frame_offset)
        t0 = time.time()
        if send:
            payload, ok, info = proc.process_and_send(frame, frame_id=fid,
                                                      gt_position=(gt or {}).get(fid))
            send_note = f" | gonderim: {'OK' if ok else 'HATA'} ({info})"
        else:
            payload = proc.process(frame, frame_id=fid, gt_position=(gt or {}).get(fid))
            send_note = ""
        dt = time.time() - t0

        n_obj = len(payload["detected_objects"])
        n_und = len(payload["detected_undefined_objects"])
        fps = 1.0 / dt if dt > 0 else 0.0
        print(f"Kare {i:>4} id={fid} ({p.name}) -> tanimli={n_obj}, tanimsiz={n_und} "
              f"| {dt:.3f}s ({fps:.1f} FPS){send_note}")
        all_payloads.append(payload)

    if save_path:
        Path(save_path).write_text(
            json.dumps(all_payloads, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[OK] {len(all_payloads)} kare ciktisi kaydedildi: {save_path}")

    if all_payloads:
        print("\n--- Ornek payload (ilk dolu kare) ---")
        sample = next((p for p in all_payloads
                       if p["detected_objects"] or p["detected_undefined_objects"]),
                      all_payloads[0])
        print(json.dumps(sample, indent=2, ensure_ascii=False))
    print("\n[OK] Tamamlandi.")


def run_on_video(video_path, limit, send, save_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[HATA] Video acilamadi: {video_path}")
        return
    print(f"=== Video: {video_path} ===\n")
    proc = FrameProcessor()
    all_payloads = []
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret or (limit and i >= limit):
            break
        payload = (proc.process_and_send(frame, i)[0] if send
                   else proc.process(frame, i))
        print(f"Kare {i:>4} -> tanimli={len(payload['detected_objects'])}, "
              f"tanimsiz={len(payload['detected_undefined_objects'])}")
        all_payloads.append(payload)
        i += 1
    cap.release()
    if save_path:
        Path(save_path).write_text(
            json.dumps(all_payloads, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[OK] Ciktilar kaydedildi: {save_path}")
    print("\n[OK] Tamamlandi.")


def main():
    ap = argparse.ArgumentParser(description="TEKNOFEST Birinci Gorev pipeline")
    ap.add_argument("--frames", type=str, help="Kare klasoru yolu")
    ap.add_argument("--video",  type=str, help="Video dosyasi yolu")
    ap.add_argument("--limit",  type=int, default=15,
                    help="Islenecek maks. kare sayisi (test icin kisitla)")
    ap.add_argument("--send",   action="store_true", help="Sunucuya POST et")
    ap.add_argument("--save",   type=str, default=None,
                    help="Tum frame ciktilerini bu JSON dosyasina kaydet")
    ap.add_argument("--frame_offset", type=int, default=0,
                    help="Dosya adindaki frame sayisina eklenecek offset. "
                         "Sunucu ID'leri farkli bir noktadan baslarsa kullan. "
                         "Dosya adinda sayi yoksa sirasal indekse eklenir.")
    ap.add_argument("--gt", type=str, default=None,
                    help="Saglikli konumlarin CSV dosyasi (frame_id,x,y,z); yalnizca --frames ile")
    args = ap.parse_args()
    gt = load_gt(args.gt) if args.gt else None

    if args.video:
        run_on_video(args.video, args.limit, args.send, args.save)
    elif args.frames:
        run_on_frames(args.frames, args.limit, args.send, args.save,
                      frame_offset=args.frame_offset, gt=gt)
    else:
        print(f"[BILGI] Argumansiz calistirildi, ornek klasor deneniyor:\n  {DEFAULT_FRAMES}")
        run_on_frames(DEFAULT_FRAMES, args.limit, args.send, args.save,
                      frame_offset=args.frame_offset, gt=gt)


if __name__ == "__main__":
    main()
