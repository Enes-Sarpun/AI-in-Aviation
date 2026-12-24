"""Gorev 2: SLAM -> metre donusumu ve takip kaybi davranisi (ORB-SLAM3 gerektirmez)."""
import numpy as np

import config as C
from src.position_estimator import PositionEstimator, SlamPose, fit_similarity


def rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def trajectory(n=200):
    t = np.linspace(0, 1, n)
    return np.stack([80 * t, 30 * np.sin(4 * t), -5 * t], axis=1)


class FakeSlam:
    """Verilen pozlari sirayla dondurur."""
    def __init__(self, poses):
        self.poses = iter(poses)

    def track(self, frame):
        return next(self.poses)

    def close(self):
        pass


def pose(xyz, map_id=0, state="OK"):
    return SlamPose(state, map_id, np.asarray(xyz, float), 1.0, False, 0.0)


def test_similarity_recovers_scale_rotation_translation():
    rng = np.random.default_rng(0)
    src = trajectory()
    R, s, t = rotation(rng), 12.5, np.array([3.0, -2.0, 7.0])
    s2, R2, t2 = fit_similarity(src, s * src @ R.T + t)
    assert np.isclose(s2, s) and np.allclose(R2, R) and np.allclose(t2, t)


def test_straight_line_is_rejected():
    line = np.outer(np.linspace(0, 1, 50), [1, 2, 3])
    assert fit_similarity(line, line * 4) is None


def test_metric_output_after_gps_loss_and_new_map():
    rng = np.random.default_rng(2)
    gt = trajectory()
    R = rotation(rng)
    slam = (gt - gt[0]) @ R / 9.0           # gt = 9 * R * slam + gt[0]
    healthy, n = 80, len(gt)
    poses = [pose(p) for p in slam]
    poses[120] = pose([0, 0, 0], -1, "LOST")
    for i in range(121, 130):               # yeni harita: olcegi bilinmiyor
        poses[i] = pose(slam[i] * 3 + 1, map_id=1)
    est = PositionEstimator(slam=FakeSlam(poses))     # 130'dan sonra haritalar birlesti
    out = [est.update(None, gt[i] if i < healthy else None) for i in range(n)]

    assert healthy >= C.SLAM_MIN_ALIGN_FRAMES
    ok = [i for i in range(healthy, n) if not 120 <= i < 130]
    assert all(out[i].valid for i in ok)
    assert max(np.linalg.norm(out[i].xyz - gt[i]) for i in ok) < 1e-6
    for i in range(120, 130):
        assert not out[i].valid
        assert np.allclose(out[i].xyz, gt[119])       # son guvenilir konum korunur
