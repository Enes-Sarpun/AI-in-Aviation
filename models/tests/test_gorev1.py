"""Gorev 1: kamera telafisi, hareket analizi, inis denetimi ve veri seti bolme."""
from collections import Counter

import cv2
import numpy as np
import pytest

import config as C
import prepare_dataset as P
from src.ego_motion import FlowGMC, estimate_ego_motion, residual_flow
from src.landing_analyzer import LandingZoneAnalyzer, box_iou
from src.motion_analyzer import MotionAnalyzer
from src.raft_flow import FarnebackFlowEstimator

H, W = 1080, 1920
Hf, Wf = C.RAFT_SIZE


def camera_warp(angle_deg=0.0, scale=1.0, dx=0.0, dy=0.0):
    m = cv2.getRotationMatrix2D((W / 2, H / 2), angle_deg, scale)
    m[:, 2] += (dx, dy)
    return m


def flow_from_warp(m):
    ys, xs = np.mgrid[0:Hf, 0:Wf].astype(np.float32)
    X, Y = xs * W / Wf, ys * H / Hf
    return np.stack([(m[0, 0] * X + m[0, 1] * Y + m[0, 2] - X) * Wf / W,
                     (m[1, 0] * X + m[1, 1] * Y + m[1, 2] - Y) * Hf / H]).astype(np.float32)


def corner_error(a, b):
    pts = np.array([[[0, 0], [W, 0], [W, H], [0, H]]], dtype=np.float64)
    return np.abs(cv2.transform(pts, a) - cv2.transform(pts, b)).max()


@pytest.mark.parametrize("kw", [dict(dx=25, dy=-10), dict(angle_deg=1.5), dict(scale=1.02),
                                dict(angle_deg=-1, scale=0.99, dx=15)])
def test_ego_motion_recovers_camera(kw):
    true = camera_warp(**kw)
    flow = flow_from_warp(true)
    flow[:, 100:200, 100:260] += 9.0   # hareketli nesne
    ego = estimate_ego_motion(flow, (H, W))
    assert ego.reliable
    assert corner_error(ego.warp, true) < 0.5


def test_ego_motion_falls_back_when_flow_is_garbage():
    flow = np.random.default_rng(0).uniform(-60, 60, (2, Hf, Wf)).astype(np.float32)
    ego = estimate_ego_motion(flow, (H, W))
    assert not ego.reliable and np.isfinite(ego.warp).all()


def test_parked_car_stays_stationary_while_drone_rotates():
    """Donen IHA'da kare kenarindaki duran tasit hareketli sayilmamali."""
    flow = flow_from_warp(camera_warp(angle_deg=1.5))
    ego = estimate_ego_motion(flow, (H, W))
    residual = residual_flow(flow, ego, (H, W))
    ma = MotionAnalyzer()
    parked = [30, 30, 110, 80]
    # Yalnizca medyan oteleme cikarilsaydi esik asilirdi
    naive = flow - np.median(flow, axis=(1, 2), keepdims=True)
    assert ma.analyze(naive, parked, (H, W))[0] == C.MOTION_STATUS_MOVING
    assert ma.analyze(residual, parked, (H, W), ego)[0] == C.MOTION_STATUS_STATIONARY


def test_moving_car_detected_on_real_flow():
    """Uctan uca: goruntu -> Farneback akis -> kamera telafisi -> hareket karari."""
    rng = np.random.default_rng(1)
    ground = cv2.resize(rng.integers(0, 255, (H // 10, W // 10, 3), dtype=np.uint8),
                        (W, H), interpolation=cv2.INTER_CUBIC)
    car = cv2.resize(rng.integers(0, 255, (16, 24, 3), dtype=np.uint8), (240, 160),
                     interpolation=cv2.INTER_CUBIC)
    m = camera_warp(angle_deg=0.4, dx=12)
    f1, f2 = ground.copy(), cv2.warpAffine(ground, m, (W, H), borderMode=cv2.BORDER_REFLECT)
    f1[400:560, 800:1040] = car
    f2[400:560, 830:1070] = car
    flow = FarnebackFlowEstimator().estimate_flow(f1, f2)
    ego = estimate_ego_motion(flow, (H, W))
    residual = residual_flow(flow, ego, (H, W))
    ma = MotionAnalyzer()
    assert ma.analyze(residual, [830, 400, 1070, 560], (H, W), ego)[0] == C.MOTION_STATUS_MOVING
    assert ma.analyze(residual, [200, 700, 440, 860], (H, W), ego)[0] == C.MOTION_STATUS_STATIONARY


def test_gmc_warp_is_used_once():
    gmc = FlowGMC()
    gmc.set(estimate_ego_motion(flow_from_warp(camera_warp(dx=20)), (H, W)))
    assert gmc.apply(None)[0, 2] == pytest.approx(20, abs=0.1)
    assert np.array_equal(gmc.apply(None), np.eye(2, 3))


def test_landing_blocked_by_obstacle():
    lz = LandingZoneAnalyzer(bank_path=None)
    frame = np.full((400, 400, 3), 120, dtype=np.uint8)
    pad = [100, 100, 300, 300]
    assert lz.analyze(frame, pad)[0] == C.LANDING_STATUS_LANDABLE
    assert lz.analyze(frame, pad, [[190, 190, 200, 210]])[0] == C.LANDING_STATUS_NOT_LANDABLE
    assert lz.analyze(frame, pad, [[300, 100, 350, 200]])[0] == C.LANDING_STATUS_LANDABLE


def test_box_iou():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_split_ratios_and_rare_classes():
    rng = np.random.default_rng(3)
    probs = [0.9, 0.6, 0.05, 0.04]
    samples = []
    for i in range(1000):
        cls = {c for c, p in enumerate(probs) if rng.random() < p} or {0}
        samples.append((f"f{i}", None, None, i, cls))
    split = P.split_samples(samples)
    n = Counter(split.values())
    assert (n["train"], n["val"], n["test"]) == (700, 150, 150)
    for name in P.SPLITS:
        assert {c for s in samples if split[s[0]] == name for c in s[4]} == {0, 1, 2, 3}


def test_augmented_files_match_their_original(tmp_path):
    for name in ("Frame_3 (10)_snowy_low.webp", "Frame_3 (10)_foggy_high_1.webp",
                 "Frame_3 (10).webp", "a_rainy_medium.txt"):
        (tmp_path / name).touch()
    aug = P.find_augmented(tmp_path)
    assert set(aug) == {"Frame_3 (10)"} and len(aug["Frame_3 (10)"]) == 2
