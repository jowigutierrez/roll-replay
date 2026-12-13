"""Phase 3 additions to clip inference: pair selection, bystander vetoes,
abstaining when nobody looks like an athlete, and the temporal pose
clean-up. Synthetic data only (no footage, no ultralytics, no OpenCV)."""

import inspect

import numpy as np
from phase2.clip_inference import (
    MIN_ATHLETE_SCORE,
    AthleteSelector,
    athlete_scores,
    initial_pair,
    is_standing,
    refine_poses,
    run_clip,
    track_stats,
)
from phase2.data import COCO_FLIP_INDEX

SIZE = (1280, 626)
SMALL = (320, 240)


def _rows(*boxes):
    """rows (N, 6) from (id, x1, y1, x2, y2) tuples, conf 0.9."""
    return np.array([[*b, 0.9] for b in boxes], dtype=np.float64).reshape(-1, 6)


# ----------------------------------------------- c01: nobody athlete-like

def _c01_scene(n=60):
    """A 320x240 competition clip whose athletes are never detected: a
    spectator's head and shoulders cut by the bottom edge (id 4, the
    biggest box), another cut-off spectator (id 2) and two upright
    referees (ids 1, 3). This is the failure seen on c01_naga_gi_comp."""
    return [_rows((4, 100, 172, 186, 240), (2, 0, 172, 78, 240),
                  (1, 28, 40, 50, 97), (3, 204, 38, 229, 113))
            for _ in range(n)]


def test_bottom_cut_spectator_is_flagged_and_penalised():
    stats = track_stats(_c01_scene(), SMALL)
    assert stats[4].bottom_cut == 1.0 and stats[1].bottom_cut == 0.0
    plain = athlete_scores(track_stats(_c01_scene(), SMALL))
    penal = athlete_scores(stats, edge_penalty=True)
    assert penal[4] < 0.2 * plain[4]


def test_baseline_picks_the_spectator_but_pair_select_abstains():
    base = AthleteSelector(SMALL, fps=10.0).run(_c01_scene())
    assert base.initial_ids == [4]                  # the old failure
    p3 = AthleteSelector(SMALL, fps=10.0, pair_select=True).run(_c01_scene())
    assert p3.initial_ids == []                     # "no athletes", not a guess
    assert all(r is None for r in p3.roi)
    assert p3.lost_frames == 60


def test_initial_pair_abstains_below_the_floor():
    stats = track_stats(_c01_scene(), SMALL)
    athlete_scores(stats, edge_penalty=True)
    assert max(s.score for s in stats.values()) < MIN_ATHLETE_SCORE
    assert initial_pair(stats, _c01_scene(), SMALL) == []


# ------------------------------------------------ pair selection proper

def _pair_scene(n=60):
    """Two grounded athletes touching (ids 5, 6) mid-frame, moving a
    little; a referee (id 1) upright nearby who touches them only now and
    then; a spectator pair (ids 7, 8) small and in a corner."""
    out = []
    for f in range(n):
        dx = 3 * (f % 10)
        ref_x = 430 if f % 6 == 0 else 330      # touches 1 frame in 6
        out.append(_rows((5, 520 + dx, 330, 680 + dx, 430),
                         (6, 680 + dx, 320, 820 + dx, 430),
                         (1, ref_x, 130, ref_x + 80, 400),
                         (7, 20, 20, 50, 60), (8, 50, 20, 80, 60)))
    return out


def test_initial_pair_prefers_touching_grounded_pair():
    frames = _pair_scene()
    stats = track_stats(frames, SIZE)
    athlete_scores(stats, edge_penalty=True)
    assert sorted(initial_pair(stats, frames, SIZE)) == [5, 6]


def test_pair_select_selector_follows_both_athletes():
    sel = AthleteSelector(SIZE, fps=10.0, pair_select=True).run(_pair_scene())
    assert sorted(sel.initial_ids) == [5, 6]
    assert all(sorted(ids) == [5, 6] for ids in sel.athlete_ids)
    assert len(sel.track_boxes[0]) == 5             # kept for the pose-stage veto


def test_bystander_box_vetoes():
    sel = AthleteSelector(SIZE, fps=10.0, pair_select=True)
    region = np.array([500, 300, 800, 430], dtype=float)
    top_cut = np.array([450, 0, 520, 300], dtype=float)
    bottom_cut = np.array([400, 420, 600, 626], dtype=float)
    tall = np.array([820, 50, 900, 430], dtype=float)      # h/w 4.75, 2.9x region
    athlete = np.array([780, 320, 900, 430], dtype=float)
    assert sel._bystander_box(top_cut, region)
    assert sel._bystander_box(bottom_cut, region)
    assert sel._bystander_box(tall, region)
    assert not sel._bystander_box(athlete, region)


# ------------------------------------------------------------ is_standing

def _skeleton(kind):
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[:, 2] = 0.9
    if kind == "standing":   # vertical column: shoulders 100, hips 200, knees 280, ankles 360
        ys = {5: 100, 6: 100, 11: 200, 12: 200, 13: 280, 14: 280, 15: 360, 16: 360}
        for j, y in ys.items():
            kp[j, :2] = (500 + (5 if j % 2 else -5), y)
    elif kind == "lying":    # horizontal
        xs = {5: 100, 6: 100, 11: 200, 12: 200, 13: 280, 14: 280, 15: 360, 16: 360}
        for j, x in xs.items():
            kp[j, :2] = (x, 400 + (5 if j % 2 else -5))
    else:                    # legs not visible
        kp[11:, 2] = 0.05
    return kp


def test_is_standing():
    assert is_standing(_skeleton("standing")) is True
    assert is_standing(_skeleton("lying")) is False
    assert is_standing(_skeleton("no_legs")) is None


# ------------------------------------------------------------ refine_poses

def _track(T=20):
    P = np.zeros((T, 2, 17, 3), dtype=np.float32)
    for t in range(T):
        for k in range(2):
            P[t, k, :, 0] = np.arange(17) * 10 + 100 * k + t
            P[t, k, :, 1] = 200 + np.arange(17) * 3
            P[t, k, :, 2] = 0.9
    return P, np.ones((T, 2), dtype=bool)


def test_refine_fills_short_gaps_only_and_flags_them():
    P, pr = _track(30)
    pr[5:8, 0] = False          # 3-frame gap: filled
    pr[15:27, 1] = False        # 12-frame gap: left alone
    P2, pr2, filled, st = refine_poses(P, pr, smooth=False, lr_fix=False)
    assert pr2[5:8, 0].all() and filled[5:8, 0].all()
    assert not pr2[15:27, 1].any() and not filled[:, 1].any()
    assert st["frames_filled"] == 3
    np.testing.assert_allclose(P2[6, 0, :, 0], P[6, 0, :, 0], atol=1e-4)  # linear motion
    assert (P2[6, 0, :, 2] <= 0.9 * 0.9 + 1e-6).all()   # filled joints marked lower-confidence


def test_refine_fixes_a_left_right_flip():
    P, pr = _track(10)
    P[5, 0] = P[5, 0][COCO_FLIP_INDEX]
    P2, _, _, st = refine_poses(P, pr, smooth=False, max_fill=0, kp_fill=0)
    assert st["lr_fixed"] == 1
    np.testing.assert_allclose(P2[5, 0], P[5, 0][COCO_FLIP_INDEX])


def test_refine_does_not_touch_its_inputs():
    P, pr = _track(10)
    P0, pr0 = P.copy(), pr.copy()
    refine_poses(P, pr)
    np.testing.assert_array_equal(P, P0)
    np.testing.assert_array_equal(pr, pr0)


# ------------------------------------------------- defaults are unchanged

def test_phase3_is_opt_in():
    sig = inspect.signature(run_clip).parameters
    for name in ("pose_fallback", "refine", "reject_standing"):
        assert sig[name].default is False
    assert sig["selector_kw"].default is None
    assert inspect.signature(AthleteSelector).parameters["pair_select"].default is False


# ---------------------------------------------------- analysis_quality

def _result(classified, both, frames=300):
    return {"diagnostics": {"frames": frames, "members": {"frames_classified": classified},
                            "pose": {"frames_2_skeletons": both}}}


def test_analysis_quality_states():
    from phase2.clip_inference import analysis_quality
    q = analysis_quality(_result(0, 0))
    assert q["status"] == "no_athletes" and "No athletes found" in q["message"]
    q = analysis_quality(_result(300, 0))        # baseline c01: classified on 1 spectator
    assert q["status"] == "low_coverage" and "0%" in q["message"]
    assert analysis_quality(_result(300, 240))["status"] == "ok"
