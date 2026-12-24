"""
TEKNOFEST Birinci Gorev - VisDrone-DET verisini egitim setine ekler.

VisDrone TXT etiketlerini yarismanin VOC XML bicimine cevirip data/Images ve
data/Annotations altina yazar; prepare_dataset.py bunlari yarisma verisiyle
birlikte isler. VisDrone'da UAP/UAI yoktur, yalnizca Tasit ve Insan gelir.

VisDrone satiri: x,y,w,h,score,kategori,truncation,occlusion
  score 0 -> degerlendirme disi kutu, atlanir.

Kullanim:
  python visdrone_to_voc.py --src yol/VisDrone2019-DET-train --limit 2000
"""
import shutil
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

from prepare_dataset import ANN_DIR, IMG_DIR, IMG_EXTS

# 0 (ignored) ve 11 (others) bilerek yok
CATEGORY_MAP = {
    1: "İnsan", 2: "İnsan",                      # pedestrian, people
    3: "Taşıt", 4: "Taşıt", 5: "Taşıt",          # bicycle, car, van
    6: "Taşıt", 7: "Taşıt", 8: "Taşıt",          # truck, tricycle, awning-tricycle
    9: "Taşıt", 10: "Taşıt",                     # bus, motor
}


def parse_line(line, min_box):
    """Donus: (sinif adi, x1, y1, x2, y2) veya None"""
    parts = [p for p in line.strip().split(",") if p]
    if len(parts) < 6:
        return None
    x, y, w, h, score, cat = map(int, parts[:6])
    if score == 0 or cat not in CATEGORY_MAP or min(w, h) < min_box:
        return None
    return CATEGORY_MAP[cat], x, y, x + w, y + h


def write_voc(path, filename, width, height, boxes):
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = filename
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    for name, *box in boxes:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = name
        bnd = ET.SubElement(obj, "bndbox")
        for key, val in zip(("xmin", "ymin", "xmax", "ymax"), box):
            ET.SubElement(bnd, key).text = str(val)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def main():
    ap = argparse.ArgumentParser(description="VisDrone-DET -> VOC XML donusturucu")
    ap.add_argument("--src", required=True,
                    help="Icinde images/ ve annotations/ olan VisDrone klasoru")
    ap.add_argument("--limit", type=int, default=None, help="En fazla kac kare alinsin")
    ap.add_argument("--min_box", type=int, default=4,
                    help="Kisa kenari bundan kucuk kutulari atla (piksel)")
    args = ap.parse_args()

    src = Path(args.src)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    ANN_DIR.mkdir(parents=True, exist_ok=True)

    n_img = n_box = 0
    for img in sorted(p for p in (src / "images").iterdir() if p.suffix.lower() in IMG_EXTS):
        if args.limit and n_img >= args.limit:
            break
        ann = src / "annotations" / f"{img.stem}.txt"
        if not ann.exists():
            continue
        boxes = [b for b in (parse_line(l, args.min_box)
                             for l in ann.read_text().splitlines()) if b]
        frame = cv2.imread(str(img)) if boxes else None
        if frame is None:
            continue
        stem = f"visdrone_{img.stem}"
        shutil.copy2(img, IMG_DIR / f"{stem}{img.suffix}")
        write_voc(ANN_DIR / f"{stem}.xml", img.name, frame.shape[1], frame.shape[0], boxes)
        n_img += 1
        n_box += len(boxes)
    print(f"[OK] {n_img} kare, {n_box} kutu eklendi -> {IMG_DIR.parent}")


if __name__ == "__main__":
    main()
