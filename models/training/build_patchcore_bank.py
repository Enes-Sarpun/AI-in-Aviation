"""
TEKNOFEST Birinci Gorev - PatchCore bellek bankasini olusturur.

Etiketlerde "Inilebilir = true" olan UAP/UAI alanlari kirpilir ve normal ornek
olarak kullanilir. Esik, bankaya katilmayan normal orneklerin skorlarindan
secilir. dataset/train varsa yalnizca egitim bolumundeki kareler kullanilir;
val/test kareleri bankaya sizmaz.

Kullanim:
  python build_patchcore_bank.py
  python build_patchcore_bank.py --holdout 0.2 --margin 1.1
"""
import sys
import random
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "pipeline"))

from prepare_dataset import ANN_DIR, OUT, find_images  # noqa: E402
from src.landing_analyzer import LandingZoneAnalyzer   # noqa: E402


def landable_flag(obj):
    """'Inilebilir' ozniteligi: True / False / None (belirtilmemis)."""
    for attr in obj.findall("attributes/attribute"):
        if (attr.findtext("name") or "").strip() == "İnilebilir":
            return (attr.findtext("value") or "").strip().lower() == "true"
    return None


def collect_crops():
    """Donus: (inilebilir kirpintilar, inilemez kirpintilar)"""
    images = find_images()
    train_labels = OUT / "train" / "labels"
    train_stems = ({p.stem for p in train_labels.glob("*.txt")}
                   if train_labels.exists() else None)
    if train_stems is None:
        print("[UYARI] dataset/train yok; tum kareler kullanilacak. "
              "Once prepare_dataset.py calistirmaniz onerilir.")

    good, bad = [], []
    for xml in sorted(ANN_DIR.glob("*.xml")):
        if xml.stem not in images or (train_stems is not None and xml.stem not in train_stems):
            continue
        pads = [(o, landable_flag(o)) for o in ET.parse(xml).getroot().findall("object")
                if (o.findtext("name") or "").strip() in ("UAP", "UAİ")]
        pads = [(o, f) for o, f in pads if f is not None]
        if not pads:
            continue
        frame = cv2.imread(str(images[xml.stem]))
        if frame is None:
            continue
        for obj, flag in pads:
            x1, y1, x2, y2 = (int(float(obj.findtext(f"bndbox/{k}")))
                              for k in ("xmin", "ymin", "xmax", "ymax"))
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            if crop.size:
                (good if flag else bad).append(crop.copy())
    return good, bad


def main():
    ap = argparse.ArgumentParser(description="PatchCore bellek bankasi olusturucu")
    ap.add_argument("--subsample", type=float, default=0.25, help="Coreset orani")
    ap.add_argument("--holdout", type=float, default=0.2,
                    help="Esik secimi icin ayrilan normal ornek orani")
    ap.add_argument("--margin", type=float, default=1.1,
                    help="Esik = ayrilan normallerin en yuksek skoru x margin")
    args = ap.parse_args()

    good, bad = collect_crops()
    print(f"Inilebilir ornek: {len(good)} | Inilemez ornek: {len(bad)}")
    if len(good) < 10:
        sys.exit("[HATA] En az 10 'Inilebilir = true' UAP/UAI ornegi gerekli.")

    random.Random(42).shuffle(good)
    n_hold = max(2, int(len(good) * args.holdout))
    analyzer = LandingZoneAnalyzer(bank_path=None)
    analyzer.fit(good[n_hold:], subsample=args.subsample)

    normal = np.array([analyzer.patchcore_score(c) for c in good[:n_hold]])
    analyzer.thresh = float(normal.max() * args.margin)
    print(f"Normal skorlar: ort={normal.mean():.4f} maks={normal.max():.4f} "
          f"-> esik={analyzer.thresh:.4f}")
    if bad:
        caught = np.mean([analyzer.patchcore_score(c) > analyzer.thresh for c in bad])
        print(f"Inilemez orneklerin PatchCore ile yakalanan orani: %{100 * caught:.1f} "
              f"(Tasit/Insan cakismalarini ayrica IoU denetimi yakalar)")
    analyzer.save()


if __name__ == "__main__":
    main()
