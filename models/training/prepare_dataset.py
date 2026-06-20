"""
TEKNOFEST Birinci Gorev - Veri hazirlama.

'Sample Train Datasets' (Pascal VOC XML) -> YOLO TXT formatina cevirir,
train/val olarak boler ve data.yaml uretir.

- Siniflar: Tasit=0, Insan=1, UAP=2, UAI=3  (pipeline config'i ile birebir)
- XML etiket adlari: Tasit, Insan, UAP, UAI (UTF-8 Turkce)
- Boyut fallback: <size> blogu eksik/sifirsa cv2 ile gercek boyut okunur.
- Stratified bolme: val setinin 4 sinifi da icermesini saglar.
- UAP/UAI icin XML attribute'larindan 'Inilebilir' bilgisi de loglanir.
"""
import re
import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter, defaultdict

import cv2
import yaml

BASE = Path(__file__).resolve().parent
SRC = BASE / "data"
IMG_DIR = SRC / "Images"
ANN_DIR = SRC / "Annotations"
OUT = BASE / "dataset"

# XML'deki gercek etiket adlari (UTF-8 Turkce)
CLASS_MAP = {
    "Taşıt": 0,
    "İnsan": 1,
    "UAP":   2,
    "UAİ":   3,
}
# YOLO data.yaml'daki display isimleri (ASCII uyumlu)
CLASS_NAMES = {0: "Tasit", 1: "Insan", 2: "UAP", 3: "UAI"}
# Nadir sinif uyari esigi (egitim setinde bu sayinin altindaysa uyar)
MIN_INSTANCES_WARN = 50
VAL_RATIO = 0.15
IMG_EXTS = {".webp", ".png", ".jpg", ".jpeg", ".bmp"}

random.seed(42)


def _normalize_label(text: str) -> str:
    """Bosluk ve gorunmez karakter temizligi."""
    return text.strip()


def get_image_size(img_path):
    """cv2 ile gercek goruntu boyutunu dondurur."""
    img = cv2.imread(str(img_path))
    if img is None:
        return None, None
    return img.shape[1], img.shape[0]  # W, H


def frame_index(xml_root, fallback_name):
    """Bolme sirasi icin XML icindeki <filename> kare numarasini cikar."""
    fn = xml_root.findtext("filename") or fallback_name
    m = re.search(r"(\d+)", fn)
    return int(m.group(1)) if m else 0


def convert(xml_path, img_w, img_h):
    """
    XML -> YOLO satirlari.
    Donus: (lines, sinif_sayaci, atlanan_bilinmeyen, landable_flags)
    landable_flags: {track_id: True/False} – UAP/UAI icin 'Inilebilir' attribute'u
    """
    root = ET.parse(xml_path).getroot()
    lines, counts, unknown = [], Counter(), 0
    landable_flags = {}

    for obj in root.findall("object"):
        raw_name = obj.find("name").text or ""
        name = _normalize_label(raw_name)

        if name not in CLASS_MAP:
            unknown += 1
            continue

        cid = CLASS_MAP[name]

        # UAP/UAI icin 'Inilebilir' attribute'unu oku (egitim verisi analizi icin)
        if cid in (2, 3):
            track_id = None
            landable = None
            for attr in obj.findall("attributes/attribute"):
                aname = (attr.findtext("name") or "").strip()
                aval  = (attr.findtext("value") or "").strip()
                if aname == "İnilebilir":
                    landable = aval.lower() == "true"
                elif aname == "track_id":
                    try:
                        track_id = int(aval)
                    except ValueError:
                        pass
            if track_id is not None and landable is not None:
                landable_flags[track_id] = landable

        b = obj.find("bndbox")
        xmin = float(b.find("xmin").text)
        ymin = float(b.find("ymin").text)
        xmax = float(b.find("xmax").text)
        ymax = float(b.find("ymax").text)

        xc = ((xmin + xmax) / 2) / img_w
        yc = ((ymin + ymax) / 2) / img_h
        w  = (xmax - xmin) / img_w
        h  = (ymax - ymin) / img_h

        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        w  = min(max(w,  0.0), 1.0)
        h  = min(max(h,  0.0), 1.0)

        if w <= 0 or h <= 0:
            continue

        lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        counts[cid] += 1

    return lines, counts, unknown, landable_flags


def main():
    # --- Goruntu dosyalarini tara (birden fazla uzantı destekle) ---
    images = {}
    for ext in IMG_EXTS:
        for p in IMG_DIR.glob(f"*{ext}"):
            images[p.stem] = p
        for p in IMG_DIR.glob(f"*{ext.upper()}"):
            images[p.stem] = p

    xmls = sorted(ANN_DIR.glob("*.xml"))
    print(f"Goruntu: {len(images)} | XML: {len(xmls)}")

    # --- XML ön tarama: tüm sinif adlarini logla ---
    all_labels = Counter()
    samples = []  # (stem, img_path, xml_path, frame_idx, class_ids_set)

    for xml in xmls:
        stem = xml.stem
        if stem not in images:
            continue

        root = ET.parse(xml).getroot()
        objs = root.findall("object")
        if not objs:
            continue  # bos kareler atlanir

        # Goruntu boyutunu XML'den oku; yoksa cv2 fallback
        sz = root.find("size")
        img_w = img_h = 0
        if sz is not None:
            try:
                img_w = int(sz.findtext("width") or 0)
                img_h = int(sz.findtext("height") or 0)
            except (TypeError, ValueError):
                img_w = img_h = 0

        if img_w <= 0 or img_h <= 0:
            img_w, img_h = get_image_size(images[stem])
            if img_w is None:
                print(f"[UYARI] Goruntu okunamadi, atlaniyor: {images[stem]}")
                continue

        # Bu karedeki siniflar
        cls_ids = set()
        for obj in objs:
            raw = _normalize_label(obj.find("name").text or "")
            all_labels[raw] += 1
            if raw in CLASS_MAP:
                cls_ids.add(CLASS_MAP[raw])

        if not cls_ids:
            continue

        samples.append((stem, images[stem], xml, frame_index(root, stem), cls_ids, img_w, img_h))

    print(f"\nXML'deki tum etiketler: {dict(all_labels)}")
    print(f"Nesneli eslesen: {len(samples)}")

    if not samples:
        print("[HATA] Hicbir eslesme bulunamadi! ANN_DIR ve IMG_DIR yollarini kontrol edin.")
        return

    # --- Stratified bolme: nadir siniflar (UAP/UAI) val'da da gorunsun ---
    by_class = defaultdict(list)
    for s in samples:
        for cid in s[4]:  # cls_ids
            by_class[cid].append(s)

    val_stems = set()
    for cid in range(4):
        cls_samples = list({s[0]: s for s in by_class[cid]}.values())
        n_val = max(1, int(len(cls_samples) * VAL_RATIO))
        random.shuffle(cls_samples)
        for s in cls_samples[:n_val]:
            val_stems.add(s[0])

    print(f"train: {len(samples) - len(val_stems)} | val: {len(val_stems)}")

    # --- Cikti klasorlerini olustur ---
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val"):
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "labels").mkdir(parents=True, exist_ok=True)

    totals = {"train": Counter(), "val": Counter()}
    unknown_total = 0
    landable_total = Counter()  # {True: N, False: N}

    for (stem, img_path, xml_path, _, cls_ids, img_w, img_h) in samples:
        split = "val" if stem in val_stems else "train"
        lines, counts, unknown, lf = convert(xml_path, img_w, img_h)
        unknown_total += unknown
        for v in lf.values():
            landable_total[v] += 1

        if not lines:
            continue

        shutil.copy2(img_path, OUT / split / "images" / img_path.name)
        (OUT / split / "labels" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        totals[split] += counts

    # --- Istatistikler ---
    print("\nSinif dagilimi (nesne sayisi):")
    for split in ("train", "val"):
        dist = {CLASS_NAMES[k]: totals[split].get(k, 0) for k in range(4)}
        print(f"  {split}: {dist}")

    # Nadir sinif uyarisi
    for cid in range(4):
        n = totals["train"].get(cid, 0)
        if n < MIN_INSTANCES_WARN:
            print(f"[UYARI] '{CLASS_NAMES[cid]}' egitim setinde CALISMAYLA: {n} ornek "
                  f"(< {MIN_INSTANCES_WARN}). Sinif agirlandirmasi (cls_pw) onerilir.")

    if unknown_total:
        print(f"[UYARI] {unknown_total} bilinmeyen etiketli nesne atlandi.")

    if landable_total:
        print(f"\nUAP/UAI 'Inilebilir' dagilimi: "
              f"Evet={landable_total[True]}, Hayir={landable_total[False]}")

    # --- data.yaml ---
    cfg = {
        "path":  str(OUT.resolve()),
        "train": "train/images",
        "val":   "val/images",
        "nc":    4,
        "names": CLASS_NAMES,
    }
    yaml_path = BASE / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True, sort_keys=False)
    print(f"\n[OK] data.yaml yazildi: {yaml_path}")
    print(f"[OK] Dataset hazir: {OUT}")


if __name__ == "__main__":
    main()
