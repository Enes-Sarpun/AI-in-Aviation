"""
Gorev 2 - ORB-SLAM3 ile metrik pozisyon kestirimi.

models/ORB-SLAM3 altindaki mono_teknofest programini alt surec olarak calistirir,
kareleri ona verir ve donen konumlari metreye cevirir.

Monokuler SLAM'in olcegi ve eksenleri keyfidir. Konum bilgisinin saglikli geldigi
karelerde (gt_position verilen) SLAM yorungesi ile gercek konum arasinda bir
benzerlik donusumu (olcek + donme + oteleme, Umeyama) oturtulur; saglik bozulunca
bu donusum kullanilir.

Takip kaybinda ORB-SLAM3 yeni bir harita acar ve onun olcegi bilinmez. Bu surede
son guvenilir konum doner (valid=False). Haritalar birlesince eski donusum yeniden
gecerli olur. Olu hesap ekstrapolasyonu henuz yoktur.
"""
import subprocess
import tempfile
from collections import defaultdict, namedtuple
from pathlib import Path

import cv2
import numpy as np

try:
    import config as C
except ModuleNotFoundError:
    from .. import config as C

SlamPose = namedtuple("SlamPose", "state map_id xyz quality clahe sea_ratio")
Position = namedtuple("Position", "xyz valid slam")


def fit_similarity(src, dst):
    """
    Umeyama: dst ~ s * R @ src + t. Donus: (s, R, t) veya None.
    Yorunge tek bir dogru uzerindeyse donme belirsizdir -> None.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    sv = np.linalg.svd(a, compute_uv=False)
    if sv[0] < 1e-9 or sv[1] / sv[0] < C.SLAM_MIN_PLANARITY:
        return None
    U, D, Vt = np.linalg.svd(b.T @ a / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / a.var(axis=0).sum())
    return s, R, mu_d - s * R @ mu_s


class SlamProcess:
    """mono_teknofest alt sureci: kare ver, SlamPose al."""

    def __init__(self, binary=C.SLAM_BINARY, vocabulary=C.SLAM_VOCABULARY,
                 settings=C.SLAM_SETTINGS):
        self._tmp = tempfile.TemporaryDirectory(prefix="sahin_gozu_")
        self._frame_path = Path(self._tmp.name) / "kare.bmp"
        self._log = open(Path(self._tmp.name) / "slam.log", "w+")
        self._proc = subprocess.Popen(
            [str(binary), str(vocabulary), str(settings), "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, text=True)
        self._read_until("READY")

    def _read_until(self, prefix):
        for line in self._proc.stdout:
            if line.startswith(prefix):
                return line.strip()
        self._log.seek(0)
        raise RuntimeError("ORB-SLAM3 sureci beklenmedik sekilde kapandi:\n"
                           + self._log.read()[-1000:])

    def track(self, frame):
        cv2.imwrite(str(self._frame_path), frame)
        self._proc.stdin.write(f"{self._frame_path}\n")
        self._proc.stdin.flush()
        p = self._read_until("POSE,").split(",")
        return SlamPose(state=p[2], map_id=int(p[3]), xyz=np.array(p[4:7], dtype=float),
                        quality=float(p[7]), clahe=p[8] == "1", sea_ratio=float(p[9]))

    def close(self):
        if self._proc.poll() is None:
            self._proc.stdin.close()
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._log.close()
        self._tmp.cleanup()


class PositionEstimator:
    def __init__(self, slam=None):
        self.slam = slam or SlamProcess()
        self._pairs = defaultdict(list)   # harita_id -> [(slam_xyz, gercek_xyz)]
        self._align = {}                  # harita_id -> (s, R, t)
        self._last = np.zeros(3)
        self._has_reference = False

    @staticmethod
    def available():
        return all(Path(p).exists() for p in (C.SLAM_BINARY, C.SLAM_VOCABULARY, C.SLAM_SETTINGS))

    @property
    def has_reference(self):
        """Simdiye kadar en az bir saglikli konum geldi mi?"""
        return self._has_reference

    def update(self, frame, gt_position=None):
        """
        gt_position: (x, y, z) metre; yalnizca konum bilgisi saglikliyken verilir.
        Donus: Position(xyz, valid, slam)
        """
        pose = self.slam.track(frame)
        tracked = pose.state == "OK" and pose.map_id >= 0

        if gt_position is not None:
            self._last = np.asarray(gt_position, dtype=float)
            self._has_reference = True
            if tracked:
                pairs = self._pairs[pose.map_id]
                pairs.append((pose.xyz, self._last))
                self._align.pop(pose.map_id, None)   # yeni veri geldi, yeniden oturt
            return Position(self._last, True, pose)

        if tracked:
            align = self._alignment(pose.map_id)
            if align is not None:
                s, R, t = align
                self._last = s * R @ pose.xyz + t
                return Position(self._last, True, pose)
        return Position(self._last, False, pose)

    def _alignment(self, map_id):
        if map_id not in self._align and len(self._pairs[map_id]) >= C.SLAM_MIN_ALIGN_FRAMES:
            fit = fit_similarity(*zip(*self._pairs[map_id]))
            if fit is None:
                print("[UYARI] Saglikli yorunge duz bir cizgi; SLAM ekseni metreye cevrilemiyor.")
            self._align[map_id] = fit
        return self._align.get(map_id)

    def close(self):
        self.slam.close()
