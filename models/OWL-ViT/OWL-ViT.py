"""
TEKNOFEST Görev 3 — Yabancı Nesne Tespiti (FOD)
=================================================
OWLv2 tabanlı açık-dünya nesne tespiti sistemi.

Mimari:
  Referans Görseli ──┬──→ OWLv2 image-guided (görsel sorgu) ──┐
                     │                                         ├→ Consensus + NMS → Sonuç
                     └──→ BLIP caption → OWLv2 text-guided ───┘

Özellikler:
  • Image-Guided Detection : Referans görseli doğrudan OWLv2'ye sorgu olarak verir
  • Text-Guided Detection  : BLIP ile metin üretip OWLv2 ile arar
  • Hybrid Fusion          : İki modun sonuçlarını birleştirir
  • Çoklu Referans         : Tek dosya veya klasör — dinamik algılama
  • Augmentasyon           : 0°/90°/180°/270° döndürme + yatay çevirme + merkez kırpma
  • Consensus Boost        : Çoklu referans aynı bölgeyi tespit ederse güven artar
  • NMS                    : Üst üste binen tespitler temizlenir

Kullanım:
  python OWL-ViT.py
  python OWL-ViT.py --referans "Referans_Görseller/Ref_01.jpg" --drone "Drone/"
  python OWL-ViT.py --referans "Referans_Görseller/" --drone "Drone/" --mod hybrid
  python OWL-ViT.py --referans "ref.jpg" --metin "red truck" --drone "Drone/Drone_01.png"
"""
import sys
import io
import json
import time
import argparse
import numpy as np
from pathlib import Path

# Windows Türkçe konsolda Unicode çıktı hatasını önle
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except Exception:
    pass

import torch
import cv2
from PIL import Image, ImageOps
from torchvision.ops import nms as torch_nms

import config_owl as CFG


# ----------------------------------------------------------------
# Unicode-güvenli görsel okuma/yazma
# cv2.imread/imwrite Windows'ta Türkçe karakterli yolları (ör.
# "Referans_Görseller") açamaz; bu sarmalayıcılar numpy üzerinden
# okuyup yazarak bu sorunu çözer.
# ----------------------------------------------------------------
def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path, image, params=None):
    path = str(path)
    ext = Path(path).suffix or ".jpg"
    ok, buf = cv2.imencode(ext, image, params or [])
    if ok:
        buf.tofile(path)
    return ok


# ================================================================
# ANA SINIF
# ================================================================
class SahinGozuKahin:
    """
    Teknofest Görev 3 — Yabancı Nesne Tespiti Sistemi.

    Referans görsel(ler) ve/veya metin açıklaması ile drone
    görüntülerinde hedef nesneyi tespit eder.

    Kullanım:
        sistem = SahinGozuKahin()
        sistem.referanslari_yukle("Referans_Görseller/")
        sonuc = sistem.tespit_et("Drone/Drone_01.png")
    """

    def __init__(self, owl_model=None, blip_model=None, device=None):
        self.device = device or CFG.DEVICE
        self._owl_model_name = owl_model or CFG.OWL_MODEL
        self._blip_model_name = blip_model or CFG.BLIP_MODEL

        # Referans verileri (referanslari_yukle ile doldurulur)
        self._referans_gorseller = []       # Orijinal PIL Image listesi
        self._augmented_referanslar = []     # Augmente edilmiş versiyonlar
        self._metin_sorgulari = []           # Text query listesi
        self._kullanici_metni = None         # Kullanıcının verdiği metin

        # ── OWLv2 yükle ──
        print(f"🦉 OWLv2 yükleniyor: {self._owl_model_name}")
        from transformers import Owlv2Processor, Owlv2ForObjectDetection
        self.owl_processor = Owlv2Processor.from_pretrained(self._owl_model_name)
        self.owl_model = Owlv2ForObjectDetection.from_pretrained(
            self._owl_model_name
        ).to(self.device).eval()
        print(f"  ✅ OWLv2 hazır ({self.device})")

        # BLIP: lazy loading — sadece text modu gerektiğinde yüklenir
        self._blip_processor = None
        self._blip_model = None

        print("✅ Şahin Gözü Kahin hazır!\n")

    # ────────────────────────────────────────────────────────────
    # BLIP LAZY LOADING
    # ────────────────────────────────────────────────────────────
    def _ensure_blip(self):
        """BLIP modelini sadece ihtiyaç duyulduğunda yükler (memory tasarrufu)."""
        if self._blip_model is None:
            print(f"👁️ BLIP yükleniyor: {self._blip_model_name}")
            from transformers import BlipProcessor, BlipForConditionalGeneration
            self._blip_processor = BlipProcessor.from_pretrained(self._blip_model_name)
            self._blip_model = BlipForConditionalGeneration.from_pretrained(
                self._blip_model_name
            ).to(self.device).eval()
            print("  ✅ BLIP hazır")

    # ────────────────────────────────────────────────────────────
    # REFERANS YÜKLEME
    # ────────────────────────────────────────────────────────────
    def referanslari_yukle(self, yol, metin=None):
        """
        Referans görsel(ler)i ve opsiyonel metin açıklamasını yükler.
        Tek dosya veya klasör verilebilir — dinamik algılama.

        Args:
            yol: Tek görsel dosyası veya klasör yolu
            metin: Opsiyonel metin açıklaması (ör. "red truck").
                   Verilmezse BLIP ile referans görsellerden otomatik üretilir.
                   OWLv2 İngilizce eğitildiği için İngilizce metin önerilir.
        """
        self._referans_gorseller = []
        self._kullanici_metni = metin
        yol = Path(yol)

        if yol.is_file():
            img = Image.open(yol).convert("RGB")
            self._referans_gorseller.append(img)
            print(f"📸 Tek referans yüklendi: {yol.name} "
                  f"({img.size[0]}×{img.size[1]})")

        elif yol.is_dir():
            dosyalar = sorted(
                f for f in yol.iterdir()
                if f.suffix.lower() in CFG.IMG_EXTS
            )
            for f in dosyalar:
                img = Image.open(f).convert("RGB")
                self._referans_gorseller.append(img)
            print(f"📸 {len(self._referans_gorseller)} referans görsel "
                  f"yüklendi: {yol.name}/")
        else:
            raise FileNotFoundError(f"Referans yolu bulunamadı: {yol}")

        if not self._referans_gorseller:
            raise ValueError("Hiç referans görsel bulunamadı!")

        # Augmentasyon uygula
        self._augmented_referanslar = self._augment_tum_referanslar()
        print(f"  🔄 Augmentasyon → {len(self._augmented_referanslar)} "
              f"sorgu görseli ({len(self._referans_gorseller)} orijinal)")

        # Metin sorgularını hazırla
        self._metin_sorgulari = self._metinleri_hazirla()
        if self._metin_sorgulari:
            print(f"  📝 Metin sorguları ({len(self._metin_sorgulari)}):")
            for m in self._metin_sorgulari:
                print(f"      → \"{m}\"")
        print()

    # ────────────────────────────────────────────────────────────
    # REFERANS AUGMENTASYONU
    # ────────────────────────────────────────────────────────────
    def _center_crop(self, img, ratio=CFG.AUGMENT_CENTER_CROP_RATIO):
        """Görüntünün merkezini kırparak fazla arka planı azaltır."""
        w, h = img.size
        new_w = int(w * ratio)
        new_h = int(h * ratio)
        left = (w - new_w) // 2
        top = (h - new_h) // 2
        return img.crop((left, top, left + new_w, top + new_h))

    def _augment_tek_referans(self, img):
        """
        Tek bir referans görselden çoklu sorgu versiyonu üretir.

        Amaç: Referans görseli her açıdan (90° dikte, telefon kamerası,
        ters çevrilmiş vb.) gelebileceği için, farklı oryantasyonlarla
        OWLv2'nin nesneyi tanıma olasılığını artırmak.

        Returns:
            list[PIL.Image] — orijinal + augmente edilmiş versiyonlar
        """
        if not CFG.AUGMENT_REFERENCE:
            return [img]

        versiyonlar = []

        for derece in CFG.AUGMENT_ROTATIONS:
            # PIL.rotate: expand=True görüntüyü kırpmadan döndürür
            dondurulmus = img.rotate(-derece, expand=True) if derece != 0 else img
            versiyonlar.append(dondurulmus)

            if CFG.AUGMENT_HFLIP:
                versiyonlar.append(ImageOps.mirror(dondurulmus))

        # Merkez kırpma: Nesne merkezde, arka plan azaltılmış
        if CFG.AUGMENT_CENTER_CROP:
            kirpilmis = self._center_crop(img)
            versiyonlar.append(kirpilmis)
            if CFG.AUGMENT_HFLIP:
                versiyonlar.append(ImageOps.mirror(kirpilmis))

        return versiyonlar

    def _augment_tum_referanslar(self):
        """Tüm referans görselleri augmente eder."""
        tum = []
        for ref in self._referans_gorseller:
            tum.extend(self._augment_tek_referans(ref))
        return tum

    # ────────────────────────────────────────────────────────────
    # METİN HAZIRLAMA (BLIP)
    # ────────────────────────────────────────────────────────────
    def _blip_caption(self, img, prompt=None):
        """Tek bir görsel için BLIP caption üretir."""
        if prompt:
            inputs = self._blip_processor(
                img, text=prompt, return_tensors="pt"
            ).to(self.device)
        else:
            inputs = self._blip_processor(
                img, return_tensors="pt"
            ).to(self.device)

        with torch.no_grad():
            out = self._blip_model.generate(
                **inputs, max_length=50, num_beams=3
            )
        return self._blip_processor.decode(out[0], skip_special_tokens=True).strip()

    def _metinleri_hazirla(self):
        """
        Text query listesi oluşturur.
        Kullanıcı metin verdiyse onu kullanır, vermediyse BLIP ile üretir.
        Her durumda BLIP caption'ları da eklenir (farklı açıdan bilgi).
        """
        metinler = set()

        if self._kullanici_metni:
            metinler.add(self._kullanici_metni)

        # Her orijinal referans görselden BLIP ile caption üret.
        # Not: BLIP caption'ları bazen hatalıdır (özellikle termal/gri
        # görselde); ancak OWLv2 sorguları OR'ladığı için tek doğru caption
        # bile ayrım sağlar. Jenerik sorgular her durumda zemin oluşturur.
        self._ensure_blip()
        for ref in self._referans_gorseller:
            # Farklı prompt'larla birden fazla caption → çeşitlilik
            prompts = [None, "a photo of", "this is a"]
            for prompt in prompts:
                try:
                    caption = self._blip_caption(ref, prompt=prompt)
                    if caption and len(caption) > 3:
                        metinler.add(caption)
                except Exception:
                    continue

        # Jenerik sorgular: referans nesne ne olursa olsun anlamlı bir
        # semantik zemin sağlar (BLIP tamamen başarısız olsa bile).
        for q in CFG.GENERIC_TEXT_QUERIES:
            metinler.add(q)

        return list(metinler)

    # ────────────────────────────────────────────────────────────
    # IMAGE-GUIDED TESPİT
    # ────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _image_guided_tespit(self, drone_img, referans_img):
        """
        OWLv2 ile image-guided nesne tespiti.
        Referans görseldeki nesneye benzer nesneleri drone karesinde arar.

        Args:
            drone_img: PIL Image (hedef kare)
            referans_img: PIL Image (sorgu/referans)
        Returns:
            (kutular, skorlar) — list[list[float]], list[float]
        """
        inputs = self.owl_processor(
            images=drone_img,
            query_images=referans_img,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.owl_model.image_guided_detection(**inputs)

        target_sizes = torch.tensor(
            [drone_img.size[::-1]], device=self.device
        )
        results = self.owl_processor.post_process_image_guided_detection(
            outputs=outputs, target_sizes=target_sizes
        )[0]

        kutular = []
        skorlar = []
        for kutu, skor in zip(results["boxes"], results["scores"]):
            s = float(skor)
            if s >= CFG.IMAGE_SCORE_THRESH:
                kutular.append([float(v) for v in kutu.cpu()])
                skorlar.append(s)

        return kutular, skorlar

    # ────────────────────────────────────────────────────────────
    # TEXT-GUIDED TESPİT
    # ────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _text_guided_tespit(self, drone_img, metinler):
        """
        OWLv2 ile text-guided nesne tespiti.
        Metin sorgularına uyan nesneleri drone karesinde arar.

        Args:
            drone_img: PIL Image (hedef kare)
            metinler: list[str] — metin sorguları
        Returns:
            (kutular, skorlar) — list[list[float]], list[float]
        """
        # OWLv2 text encoder'ı 16 token sınırlıdır; BLIP caption'ları bu
        # sınırı aşabilir ve farklı uzunluktadır → padding+truncation zorunlu.
        inputs = self.owl_processor(
            text=[metinler],
            images=drone_img,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)

        outputs = self.owl_model(**inputs)

        target_sizes = torch.tensor(
            [drone_img.size[::-1]], device=self.device
        )
        results = self.owl_processor.post_process_grounded_object_detection(
            outputs, target_sizes=target_sizes, threshold=CFG.TEXT_SCORE_THRESH
        )[0]

        kutular = []
        skorlar = []
        for kutu, skor in zip(results["boxes"], results["scores"]):
            kutular.append([float(v) for v in kutu.cpu()])
            skorlar.append(float(skor))

        return kutular, skorlar

    # ────────────────────────────────────────────────────────────
    # CONSENSUS BOOST
    # ────────────────────────────────────────────────────────────
    @staticmethod
    def _iou(box_a, box_b):
        """İki kutu arasındaki IoU (Intersection over Union) değeri."""
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def _consensus_boost(self, nms_kutular, nms_skorlar,
                         ham_kutular, ham_skorlar):
        """
        NMS sonrası hayatta kalan her kutu için, ham tespit havuzundaki
        kaç farklı sorgunun aynı bölgeyi tespit ettiğini sayar.
        Çoklu onay = daha güvenilir tespit → skor artırılır.

        Örnek: Bir bölge 8 augmente referanstan 5'i tarafından tespit
        edildiyse, 4 ek onay * 0.05 = +0.20 skor artışı.
        """
        if not CFG.CONSENSUS_BOOST or not nms_kutular:
            return nms_skorlar

        boosted = []
        for nms_k, nms_s in zip(nms_kutular, nms_skorlar):
            oy_sayisi = 0
            for ham_k in ham_kutular:
                if self._iou(nms_k, ham_k) >= CFG.CONSENSUS_IOU_THRESH:
                    oy_sayisi += 1
            # İlk tespit hariç ek onaylar
            ek_onay = max(0, oy_sayisi - 1)
            boost = ek_onay * CFG.CONSENSUS_BOOST_FACTOR
            boosted.append(min(1.0, nms_s + boost))

        return boosted

    # ────────────────────────────────────────────────────────────
    # GEOMETRİK ARTEFAKT FİLTRESİ
    # ────────────────────────────────────────────────────────────
    def _geometrik_filtre(self, kutular, skorlar, img_w, img_h):
        """
        Image-guided detection'ın ürettiği tüm-görüntü ("self-match")
        ve dejenere şerit kutuları eler. Bu kutular ~%95 alan kaplar veya
        en/boy oranı >80 olan ince şeritlerdir; gerçek nesne değildir.

        Returns:
            (filtreli_kutular, filtreli_skorlar)
        """
        alan = max(1.0, float(img_w * img_h))
        fk, fs = [], []
        for k, s in zip(kutular, skorlar):
            bw = k[2] - k[0]
            bh = k[3] - k[1]
            if bw <= 0 or bh <= 0:
                continue
            oran = (bw * bh) / alan
            if oran > CFG.GEO_MAX_AREA_RATIO or oran < CFG.GEO_MIN_AREA_RATIO:
                continue
            en_boy = bw / bh
            if en_boy > CFG.GEO_MAX_ASPECT_RATIO or en_boy < 1.0 / CFG.GEO_MAX_ASPECT_RATIO:
                continue
            fk.append(k)
            fs.append(s)
        return fk, fs

    # ────────────────────────────────────────────────────────────
    # NMS (NON-MAXIMUM SUPPRESSION)
    # ────────────────────────────────────────────────────────────
    def _nms(self, kutular, skorlar, iou_esigi=None):
        """
        Üst üste binen tespitleri temizler, en yüksek skorluyu tutar.

        Args:
            kutular: list[[x1,y1,x2,y2], ...]
            skorlar: list[float]
        Returns:
            (filtrelenmis_kutular, filtrelenmis_skorlar)
        """
        if not kutular:
            return [], []

        iou_esigi = iou_esigi or CFG.NMS_IOU_THRESH
        boxes_t = torch.tensor(kutular, dtype=torch.float32)
        scores_t = torch.tensor(skorlar, dtype=torch.float32)

        keep = torch_nms(boxes_t, scores_t, iou_esigi)
        return boxes_t[keep].tolist(), scores_t[keep].tolist()

    # ────────────────────────────────────────────────────────────
    # ANA TESPİT METODU
    # ────────────────────────────────────────────────────────────
    def tespit_et(self, drone_gorsel_yolu, mod=None):
        """
        Tek bir drone görselinde hedef nesneyi tespit eder.
        Referanslar önceden referanslari_yukle() ile yüklenmiş olmalıdır.

        Args:
            drone_gorsel_yolu: Drone görsel dosya yolu (str veya Path)
            mod: "image" | "text" | "hybrid" (None → config'den)
        Returns:
            dict: {
                kutular     : [[x1,y1,x2,y2], ...],
                skorlar     : [float, ...],
                tespit_sayisi: int,
                mod         : str,
                sure_ms     : float
            }
        """
        mod = mod or CFG.DEFAULT_MODE

        if not self._referans_gorseller:
            raise RuntimeError(
                "Önce referanslari_yukle() çağrılmalıdır!"
            )

        drone_img = Image.open(str(drone_gorsel_yolu)).convert("RGB")
        W, H = drone_img.size
        t0 = time.time()

        # ════════════════════════════════════════════════════════════
        # MİMARİ: text-guided BİRİNCİL karar verici, image-guided TEYİT.
        #
        # OWLv2 image-guided skorları kalibre değildir (her karede alakasız
        # bir bölge ~1.0 alır), bu yüzden tek başına hedef var/yok kararı
        # veremez. Text-guided skorları semantiktir ve kalibredir → kararı
        # text verir. Image-guided yalnızca text'in bulduğu bölgeyi teyit
        # eder ("aynı yeri görsel benzerlik de onayladı mı?").
        # ════════════════════════════════════════════════════════════

        # ── 1) TEXT-GUIDED: birincil tespit ──
        text_kutular, text_skorlar = [], []
        if mod in ("text", "hybrid") and self._metin_sorgulari:
            text_kutular, text_skorlar = self._text_guided_tespit(
                drone_img, self._metin_sorgulari
            )

        # Yalnızca "image" modunda text yoktur → image-guided karar verir
        # (kalibrasyonsuz; önerilmez, sadece tanılama/karşılaştırma için).
        if mod == "image":
            img_k, img_s = [], []
            for ref in self._augmented_referanslar:
                k, s = self._image_guided_tespit(drone_img, ref)
                img_k.extend(k)
                img_s.extend(s)
            img_k, img_s = self._geometrik_filtre(img_k, img_s, W, H)
            text_kutular, text_skorlar = img_k, img_s

        # ── 2) Geometrik filtre (text kutuları için de güvenlik ağı) ──
        text_kutular, text_skorlar = self._geometrik_filtre(
            text_kutular, text_skorlar, W, H
        )

        # ── 3) NMS ──
        nms_kutular, nms_skorlar = self._nms(text_kutular, text_skorlar)

        # ── 4) En yüksek skorlu MAX_DETECTIONS tespiti tut ──
        sirali = sorted(
            zip(nms_kutular, nms_skorlar), key=lambda x: -x[1]
        )[:CFG.MAX_DETECTIONS_PER_FRAME]

        # ── 5) IMAGE-GUIDED TEYİT (yalnızca hybrid; eleme yapmaz) ──
        image_havuz_k = []
        if CFG.IMAGE_CONFIRM and mod == "hybrid" and sirali:
            for ref in self._augmented_referanslar:
                k, _ = self._image_guided_tespit(drone_img, ref)
                image_havuz_k.extend(k)
            image_havuz_k, _ = self._geometrik_filtre(
                image_havuz_k, [1.0] * len(image_havuz_k), W, H
            )

        final_kutular, final_skorlar, final_teyit = [], [], []
        for k, s in sirali:
            teyitli = any(
                self._iou(k, hk) >= CFG.IMAGE_CONFIRM_IOU
                for hk in image_havuz_k
            )
            final_kutular.append(k)
            final_skorlar.append(round(s, 4))
            final_teyit.append(bool(teyitli))

        dt = (time.time() - t0) * 1000

        return {
            "kutular": final_kutular,
            "skorlar": final_skorlar,
            "teyitli": final_teyit,
            "tespit_sayisi": len(final_kutular),
            "ham_tespit": len(text_kutular),
            "mod": mod,
            "sure_ms": round(dt, 1),
        }

    # ────────────────────────────────────────────────────────────
    # TOPLU TESPİT
    # ────────────────────────────────────────────────────────────
    def toplu_tespit(self, drone_klasoru, mod=None, limit=None):
        """Klasördeki tüm drone görsellerini sırayla işler."""
        drone_klasoru = Path(drone_klasoru)
        dosyalar = sorted(
            f for f in drone_klasoru.iterdir()
            if f.suffix.lower() in CFG.IMG_EXTS
        )
        if limit:
            dosyalar = dosyalar[:limit]

        if not dosyalar:
            print(f"[HATA] {drone_klasoru} içinde görüntü bulunamadı!")
            return []

        print(f"🎯 {len(dosyalar)} drone görseli işlenecek "
              f"(mod={mod or CFG.DEFAULT_MODE})\n")

        sonuclar = []
        for i, dosya in enumerate(dosyalar):
            sonuc = self.tespit_et(dosya, mod=mod)
            sonuc["dosya"] = dosya.name
            sonuclar.append(sonuc)

            en_yuksek = max(sonuc["skorlar"]) if sonuc["skorlar"] else 0
            print(
                f"  [{i + 1:>3}/{len(dosyalar)}] {dosya.name:30s} → "
                f"{sonuc['tespit_sayisi']} tespit "
                f"(ham: {sonuc['ham_tespit']}) | "
                f"en yüksek: {en_yuksek:.3f} | "
                f"{sonuc['sure_ms']:.0f}ms"
            )

        # Özet
        toplam = sum(s["tespit_sayisi"] for s in sonuclar)
        ort_ms = sum(s["sure_ms"] for s in sonuclar) / len(sonuclar) if sonuclar else 0
        print(f"\n{'=' * 60}")
        print(f"  ÖZET: {len(sonuclar)} kare | {toplam} toplam tespit "
              f"| ort. {ort_ms:.0f}ms/kare")
        print(f"{'=' * 60}")

        return sonuclar

    # ────────────────────────────────────────────────────────────
    # SONUÇLARI ÇİZ VE KAYDET
    # ────────────────────────────────────────────────────────────
    def sonuclari_ciz(self, gorsel_yolu, sonuc, kaydet=True, goster=False):
        """
        Tespit sonuçlarını görsel üzerine çizer.

        Renk kodları:
            ≥%50 güven → Yeşil
            ≥%30 güven → Turuncu
             <%30 güven → Kırmızı
        """
        image = imread_unicode(str(gorsel_yolu))
        if image is None:
            print(f"❌ Görsel yüklenemedi: {gorsel_yolu}")
            return None

        for kutu, skor in zip(sonuc["kutular"], sonuc["skorlar"]):
            x1, y1, x2, y2 = map(int, kutu)

            # Skora göre renk (BGR)
            if skor >= 0.50:
                renk = (0, 220, 0)      # yeşil
            elif skor >= 0.30:
                renk = (0, 180, 255)     # turuncu
            else:
                renk = (0, 80, 255)      # kırmızı-turuncu

            # Kutu çiz
            cv2.rectangle(image, (x1, y1), (x2, y2), renk, 3)

            # Etiket arka planı
            label = f"Hedef %{skor * 100:.1f}"
            (tw, th), bl = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(
                image,
                (x1, y1 - th - bl - 8),
                (x1 + tw + 6, y1),
                renk, -1,
            )
            cv2.putText(
                image, label, (x1 + 3, y1 - bl - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                cv2.LINE_AA,
            )

        # Bilgi paneli (sol üst)
        bilgiler = [
            f"Tespit: {sonuc['tespit_sayisi']}  (ham: {sonuc['ham_tespit']})",
            f"Mod: {sonuc['mod']}  |  {sonuc['sure_ms']:.0f}ms",
        ]
        y = 30
        for satir in bilgiler:
            (tw, th), bl = cv2.getTextSize(
                satir, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
            )
            cv2.rectangle(image, (8, y - th - bl - 4), (tw + 14, y + 4),
                          (40, 40, 40), -1)
            cv2.putText(image, satir, (12, y - bl),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 2, cv2.LINE_AA)
            y += th + bl + 10

        # Kaydet
        if kaydet:
            cikti_dir = CFG.CIKTI_KLASORU
            cikti_dir.mkdir(parents=True, exist_ok=True)
            dosya_adi = Path(gorsel_yolu).stem
            cikti_yolu = cikti_dir / f"tespit_{dosya_adi}.jpg"
            imwrite_unicode(str(cikti_yolu), image,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"  💾 Kaydedildi: {cikti_yolu}")

        # Ekranda göster
        if goster:
            cv2.imshow("Sahin Gozu - Tespit Sonucu", image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return image

    def sonuclari_json_kaydet(self, sonuclar, dosya_yolu):
        """Tüm sonuçları JSON dosyasına kaydeder."""
        Path(dosya_yolu).write_text(
            json.dumps(sonuclar, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"📄 JSON kaydedildi: {dosya_yolu}")


# ================================================================
# CLI (Komut Satırı Arayüzü)
# ================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Teknofest Görev 3 — Yabancı Nesne Tespiti (Sahin Gözü)"
    )
    ap.add_argument(
        "--referans", "-r", type=str,
        default=str(CFG.REFERANS_KLASORU),
        help="Referans görsel dosyası veya klasörü",
    )
    ap.add_argument(
        "--drone", "-d", type=str,
        default=str(CFG.DRONE_KLASORU),
        help="Drone görsel dosyası veya klasörü",
    )
    ap.add_argument(
        "--metin", "-m", type=str, default=None,
        help="Opsiyonel metin açıklaması (ör. 'red truck'). "
             "Verilmezse BLIP ile otomatik üretilir.",
    )
    ap.add_argument(
        "--mod", type=str, default=CFG.DEFAULT_MODE,
        choices=["image", "text", "hybrid"],
        help="Tespit modu (varsayılan: hybrid)",
    )
    ap.add_argument(
        "--model", type=str, default=None,
        help="OWLv2 model adı "
             "(ör. google/owlv2-large-patch14-ensemble)",
    )
    ap.add_argument(
        "--limit", type=int, default=None,
        help="İşlenecek maksimum drone görseli sayısı",
    )
    ap.add_argument(
        "--goster", action="store_true",
        help="Sonuçları ekranda göster (cv2.imshow)",
    )
    ap.add_argument(
        "--kaydet", action="store_true", default=True,
        help="Annotated görselleri kaydet (varsayılan: True)",
    )
    ap.add_argument(
        "--json", type=str, default=None,
        help="Sonuçları bu JSON dosyasına kaydet",
    )
    args = ap.parse_args()

    # ── Başlık ──
    print()
    print("=" * 60)
    print("  🦅 ŞAHİN GÖZÜ — Görev 3: Yabancı Nesne Tespiti")
    print("=" * 60)
    print()

    # ── Sistemi başlat ──
    sistem = SahinGozuKahin(owl_model=args.model)

    # ── Referansları yükle ──
    sistem.referanslari_yukle(args.referans, metin=args.metin)

    # ── Tespit yap ──
    drone_yolu = Path(args.drone)

    if drone_yolu.is_file():
        # Tek görsel
        sonuc = sistem.tespit_et(drone_yolu, mod=args.mod)
        print(f"\n🎯 Sonuç: {sonuc['tespit_sayisi']} nesne tespit edildi "
              f"({sonuc['sure_ms']:.0f}ms)")
        for i, (k, s) in enumerate(
            zip(sonuc["kutular"], sonuc["skorlar"])
        ):
            print(f"  [{i + 1}] Skor: %{s * 100:.1f} | "
                  f"Konum: {[round(v, 1) for v in k]}")

        if args.kaydet or args.goster:
            sistem.sonuclari_ciz(
                drone_yolu, sonuc,
                kaydet=args.kaydet, goster=args.goster,
            )

        if args.json:
            sistem.sonuclari_json_kaydet([sonuc], args.json)

    elif drone_yolu.is_dir():
        # Klasör — toplu tespit
        sonuclar = sistem.toplu_tespit(
            drone_yolu, mod=args.mod, limit=args.limit,
        )

        # Her sonucu çiz
        dosyalar = sorted(
            f for f in drone_yolu.iterdir()
            if f.suffix.lower() in CFG.IMG_EXTS
        )
        if args.limit:
            dosyalar = dosyalar[:args.limit]

        for dosya, sonuc in zip(dosyalar, sonuclar):
            if args.kaydet or args.goster:
                sistem.sonuclari_ciz(
                    dosya, sonuc,
                    kaydet=args.kaydet, goster=args.goster,
                )

        if args.json:
            sistem.sonuclari_json_kaydet(sonuclar, args.json)
    else:
        print(f"[HATA] Drone yolu bulunamadı: {drone_yolu}")


if __name__ == "__main__":
    main()