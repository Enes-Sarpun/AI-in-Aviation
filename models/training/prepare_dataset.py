"""
TEKNOFEST Birinci Gorev - Veri hazirlama.

'Sample Train Datasets' (Pascal VOC XML) -> YOLO TXT formatina cevirir,
%70 egitim / %15 dogrulama / %15 test olarak boler ve data.yaml uretir.

- Siniflar: Tasit=0, Insan=1, UAP=2, UAI=3  (pipeline config'i ile birebir)
- XML etiket adlari: Tasit, Insan, UAP, UAI (UTF-8 Turkce)
- Boyut fallback: <size> blogu eksik/sifirsa cv2 ile gercek boyut okunur.
- Stratified bolme: val ve test setlerinin 4 sinifi da icermesini saglar.
- --augmented: Albumentations ciktilarini da ekler. Hava kosulu donusumleri
  geometriyi degistirmedigi icin orijinal karenin etiketi kullanilir; bir karenin
  tum kopyalari orijinaliyle AYNI bolume gider (bolumler arasi sizinti olmaz).
- UAP/UAI icin XML attribute'larindan 'Inilebilir' bilgisi de loglanir.

Kullanim:
  python prepare_dataset.py
  python prepare_dataset.py --augmented ../Albumentations/data/augmented
"""
import re
import shutil
import argparse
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
TEST_RATIO = 0.15
SPLITS = ("train", "val", "test")
IMG_EXTS = {".webp", ".png", ".jpg", ".jpeg", ".bmp"}

# albumentation.py'nin urettigi ad: <orijinal>_<hava>_<siddet>[_<kopya>]
AUG_NAME = re.compile(r"^(.+)_(?:snowy|rainy|dark|foggy)_(?:low|medium|high)(?:_\d+)?$")

random.seed(42)


def find_images():
    """Donus: {dosya adi (uzantisiz): yol}"""
    return {p.stem: p for p in sorted(IMG_DIR.glob("*")) if p.suffix.lower() in IMG_EXTS}


def find_augmented(folder):
    """Donus: {orijinal kare adi: [artirilmis goruntu yollari]}"""
    out = defaultdict(dict)
    for p in sorted(Path(folder).rglob("*")):
        m = AUG_NAME.match(p.stem) if p.suffix.lower() in IMG_EXTS else None
        if m:
            out[m.group(1)][p.stem] = p   # ayni ad tekrar ederse en yeni calistirma kalir
    return {k: list(v.values()) for k, v in out.items()}


def split_samples(samples):
    """
    Kareleri %70/%15/%15 boler. En nadir siniftan baslayarak her sinifin val ve
    test payi doldurulur, kalan yerler rastgele tamamlanir.
    samples: [(stem, ..., cls_ids), ...]  -- cls_ids 4. indekste
    Donus: {stem: "train" | "val" | "test"}
    """
    target = {"val": round(len(samples) * VAL_RATIO), "test": round(len(samples) * TEST_RATIO)}
    ratio = {"val": VAL_RATIO, "test": TEST_RATIO}
    assigned, size = {}, Counter()
    pool = list(samples)
    random.shuffle(pool)

    freq = Counter(c for s in samples for c in s[4])
    for cid in sorted(freq, key=freq.get):
        members = [s[0] for s in pool if cid in s[4]]
        for split in ("val", "test"):
            have = sum(assigned.get(m) == split for m in members)
            need = max(1, round(len(members) * ratio[split])) - have
            for m in members:
                if need <= 0 or size[split] >= target[split]:
                    break
                if m not in assigned:
                    assigned[m] = split
                    size[split] += 1
                    need -= 1

    for split in ("val", "test"):
        for s in pool:
            if size[split] >= target[split]:
                break
            if s[0] not in assigned:
                assigned[s[0]] = split
                size[split] += 1
    return {s[0]: assigned.get(s[0], "train") for s in samples}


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
    ap = argparse.ArgumentParser(description="VOC XML -> YOLO veri seti hazirlayici")
    ap.add_argument("--augmented", default=None,
                    help="albumentation.py cikti klasoru (istege bagli)")
    args = ap.parse_args()

    images = find_images()
    augmented = find_augmented(args.augmented) if args.augmented else {}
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

    # --- Stratified bolme: nadir siniflar (UAP/UAI) val ve test'te de gorunsun ---
    split_of = split_samples(samples)
    sizes = Counter(split_of.values())
    print(" | ".join(f"{s}: {sizes[s]}" for s in SPLITS) + "  (orijinal kare)")

    # --- Cikti klasorlerini olustur ---
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in SPLITS:
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "labels").mkdir(parents=True, exist_ok=True)

    totals = {s: Counter() for s in SPLITS}
    n_images = Counter()
    unknown_total = 0
    landable_total = Counter()  # {True: N, False: N}

    for (stem, img_path, xml_path, _, cls_ids, img_w, img_h) in samples:
        split = split_of[stem]
        lines, counts, unknown, lf = convert(xml_path, img_w, img_h)
        unknown_total += unknown
        for v in lf.values():
            landable_total[v] += 1

        if not lines:
            continue

        for src in [img_path, *augmented.get(stem, [])]:
            shutil.copy2(src, OUT / split / "images" / src.name)
            (OUT / split / "labels" / f"{src.stem}.txt").write_text(
                "\n".join(lines), encoding="utf-8")
            totals[split] += counts
            n_images[split] += 1

    # --- Istatistikler ---
    print("\nToplam goruntu (artirilmislar dahil): "
          + " | ".join(f"{s}: {n_images[s]}" for s in SPLITS))
    print("\nSinif dagilimi (nesne sayisi):")
    for split in SPLITS:
        dist = {CLASS_NAMES[k]: totals[split].get(k, 0) for k in range(4)}
        print(f"  {split}: {dist}")

    # Nadir sinif uyarisi
    for cid in range(4):
        n = totals["train"].get(cid, 0)
        if n < MIN_INSTANCES_WARN:
            print(f"[UYARI] '{CLASS_NAMES[cid]}' egitim setinde CALISMAYLA: {n} ornek "
                  f"(< {MIN_INSTANCES_WARN}). Sinif agirlandirmasi (train.py --cls_pw) onerilir.")

    if unknown_total:
        print(f"[UYARI] {unknown_total} bilinmeyen etiketli nesne atlandi.")

    if landable_total:
        print(f"\nUAP/UAI 'Inilebilir' dagilimi: "
              f"Evet={landable_total[True]}, Hayir={landable_total[False]}")

    # --- data.yaml ---
    # "path" yazilmaz: ultralytics yollari data.yaml'in bulundugu klasore gore cozer,
    # boylece dosya her bilgisayarda degistirilmeden calisir.
    cfg = {
        "train": "dataset/train/images",
        "val":   "dataset/val/images",
        "test":  "dataset/test/images",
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
