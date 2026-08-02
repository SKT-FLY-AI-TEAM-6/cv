import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import start_alert as sa


# ── CONFIG / resize / preprocess ──────────────────────────────

def test_config_video_paths_exist():
    for video_id, cfg in sa.CONFIG.items():
        assert os.path.isfile(cfg["video"]), f"missing video for id {video_id}: {cfg['video']}"


def test_config_roi_within_resize_bounds():
    w, h = sa.RESIZE_TARGET
    for video_id, cfg in sa.CONFIG.items():
        for roi_name in ("roi_motion", "roi_light"):
            x1, y1, x2, y2 = cfg[roi_name]
            assert 0 <= x1 < x2 <= w, (video_id, roi_name)
            assert 0 <= y1 < y2 <= h, (video_id, roi_name)


def test_resize_frame_produces_target_size():
    import numpy as np

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    out = sa.resize_frame(frame)
    h, w = out.shape[:2]
    assert (w, h) == sa.RESIZE_TARGET


def test_preprocess_returns_single_channel_same_hw():
    import numpy as np

    frame = np.full((270, 480, 3), 150, dtype=np.uint8)
    cfg = sa.CONFIG[1]
    out = sa.preprocess(frame, cfg)
    assert out.shape == (270, 480)


def test_preprocess_normalizes_dark_frames():
    import numpy as np

    # 완전히 균일한 프레임은 normalize해도 분산이 0이라 의미가 없으므로,
    # 어두운 배경에 약간 더 밝은 패치를 둬서 대비 확장이 실제로 일어나는지 확인한다.
    dark_frame = np.full((270, 480, 3), 10, dtype=np.uint8)
    dark_frame[100:150, 100:150] = 30
    cfg = sa.CONFIG[1]
    out = sa.preprocess(dark_frame, cfg)
    assert out.max() > 30


# ── detect_motion ──────────────────────────────

def test_detect_motion_zero_for_identical_frames():
    import numpy as np

    cfg = {"diff_thresh": 20}
    frame = np.full((60, 60), 100, dtype=np.uint8)
    pixel_count, mask = sa.detect_motion(frame, frame, (0, 0, 60, 60), cfg)
    assert pixel_count == 0


def test_detect_motion_detects_moved_block():
    import numpy as np

    cfg = {"diff_thresh": 20}
    prev = np.full((60, 60), 50, dtype=np.uint8)
    cur = prev.copy()
    cur[20:40, 20:40] = 220
    pixel_count, mask = sa.detect_motion(prev, cur, (0, 0, 60, 60), cfg)
    assert pixel_count > 0


def test_detect_motion_respects_roi_bounds():
    import numpy as np

    cfg = {"diff_thresh": 20}
    prev = np.full((60, 60), 50, dtype=np.uint8)
    cur = prev.copy()
    cur[0:10, 0:10] = 220  # ROI 밖에서만 변화
    pixel_count, mask = sa.detect_motion(prev, cur, (20, 20, 60, 60), cfg)
    assert pixel_count == 0


# ── detect_light ──────────────────────────────

def _light_test_cfg(**overrides):
    cfg = {
        "roi_light": (0, 0, 40, 40),
        "hsv_red1": ((0, 80, 80), (10, 255, 255)),
        "hsv_red2": ((170, 80, 80), (179, 255, 255)),
        "hsv_green": ((75, 80, 80), (100, 255, 255)),
        "light_px_thresh": 10,
        "require_hough": False,
    }
    cfg.update(overrides)
    return cfg


def test_detect_light_green_patch():
    import numpy as np
    import cv2

    cfg = _light_test_cfg()
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    green_bgr = cv2.cvtColor(np.uint8([[[90, 200, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    frame[10:30, 10:30] = green_bgr
    color, mask = sa.detect_light(frame, cfg)
    assert color == "GREEN"


def test_detect_light_red_patch():
    import numpy as np
    import cv2

    cfg = _light_test_cfg()
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    red_bgr = cv2.cvtColor(np.uint8([[[3, 200, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    frame[10:30, 10:30] = red_bgr
    color, mask = sa.detect_light(frame, cfg)
    assert color == "RED"


def test_detect_light_none_when_no_saturated_color():
    import numpy as np

    cfg = _light_test_cfg()
    frame = np.full((40, 40, 3), 30, dtype=np.uint8)
    color, mask = sa.detect_light(frame, cfg)
    assert color is None


def test_detect_light_requires_hough_when_configured():
    import numpy as np
    import cv2

    cfg = _light_test_cfg(require_hough=True, light_px_thresh=5)
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    # 한 줄짜리 얇은 초록 띠 — 픽셀수는 임계값을 넘지만 원형이 아니라 Hough를 통과 못해야 함
    green_bgr = cv2.cvtColor(np.uint8([[[90, 200, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    frame[18:19, 5:35] = green_bgr
    color, mask = sa.detect_light(frame, cfg)
    assert color is None


# ── get_usage ──────────────────────────────

def test_get_usage_delegates_to_performance_monitor(monkeypatch):
    class FakeMonitor:
        def update(self):
            return 42.0, None

    monkeypatch.setattr(sa, "_performance_monitor", FakeMonitor())
    usage = sa.get_usage()
    assert usage["cpu"] == 42.0
    assert usage["gpu"] is None


def test_get_usage_passes_through_real_gpu_value(monkeypatch):
    class FakeMonitor:
        def update(self):
            return 10.0, 55.0

    monkeypatch.setattr(sa, "_performance_monitor", FakeMonitor())
    usage = sa.get_usage()
    assert usage["cpu"] == 10.0
    assert usage["gpu"] == 55.0


# ── State / update_mode / decide ──────────────────────────────

def _state_test_cfg(**overrides):
    cfg = {
        "motion_px_thresh": 50,
        "confirm_frames": 3,
        "no_motion_frames": 3,
    }
    cfg.update(overrides)
    return cfg


def _settle(state, frames=None):
    """무움직임 프레임을 충분히 흘려보내 '정차 확인' 상태로 만드는 테스트 헬퍼."""
    n = frames if frames is not None else state.cfg["no_motion_frames"]
    for _ in range(n):
        sa.update_mode(state, pixel_count=0)


def test_update_mode_switches_to_light_after_n_no_motion_frames():
    cfg = _state_test_cfg(no_motion_frames=3)
    state = sa.State(cfg)
    for _ in range(2):
        sa.update_mode(state, pixel_count=0)
        assert state.mode == "MOTION"
    sa.update_mode(state, pixel_count=0)
    assert state.mode == "LIGHT"


def test_update_mode_returns_to_motion_immediately():
    cfg = _state_test_cfg(no_motion_frames=2)
    state = sa.State(cfg)
    sa.update_mode(state, pixel_count=0)
    sa.update_mode(state, pixel_count=0)
    assert state.mode == "LIGHT"
    sa.update_mode(state, pixel_count=100)
    assert state.mode == "MOTION"
    assert state.no_motion_counter == 0


def test_decide_fires_on_confirm_frames_of_motion_after_stop_confirmed():
    cfg = _state_test_cfg(confirm_frames=3, no_motion_frames=2)
    state = sa.State(cfg)
    _settle(state)
    assert state.stopped_confirmed is True
    fired, label = False, None
    for _ in range(3):
        sa.update_mode(state, pixel_count=100)
        fired, label = sa.decide(state, pixel_count=100)
    assert fired is True
    assert label == "앞차 출발!"


def test_decide_does_not_fire_before_confirm_frames():
    cfg = _state_test_cfg(confirm_frames=3, no_motion_frames=2)
    state = sa.State(cfg)
    _settle(state)
    fired = True
    for _ in range(2):
        sa.update_mode(state, pixel_count=100)
        fired, _ = sa.decide(state, pixel_count=100)
    assert fired is False


def test_decide_never_fires_motion_alert_without_prior_stop():
    # 회귀 테스트: 정차 확인 없이 영상 시작부터 계속 모션이면(=주행 중 시작) 매 confirm_frames
    # 마다 반복 오발동해서는 안 된다. 실제 버그: Day_Car 영상 초반(자아차량이 아직 교차로로
    # 주행 중인 구간)에서 frame 4,8,12,16...마다 "앞차 출발!"이 잘못 발동됐었다.
    cfg = _state_test_cfg(confirm_frames=3, no_motion_frames=5)
    state = sa.State(cfg)
    fired = True
    for _ in range(20):
        sa.update_mode(state, pixel_count=100)
        fired, _ = sa.decide(state, pixel_count=100)
    assert fired is False


def test_decide_fires_on_red_to_green_transition_in_light_mode():
    cfg = _state_test_cfg(no_motion_frames=1)
    state = sa.State(cfg)
    sa.update_mode(state, pixel_count=0)  # -> LIGHT 모드로 전환
    assert state.mode == "LIGHT"
    fired, _ = sa.decide(state, pixel_count=0, light_color="RED")
    assert fired is False
    fired, label = sa.decide(state, pixel_count=0, light_color="GREEN")
    assert fired is True
    assert label == "출발 가능!"
    assert state.departed is True


def test_decide_suppresses_motion_after_light_when_configured():
    # 회귀 테스트: 영상 3처럼 애초에 앞차가 없는 케이스는 신호 기반 알림 이후의 모션이
    # 전부 자아차량 자신의 움직임이므로, suppress_motion_after_light=True면 신호 알림
    # 이후 모션 기반 "앞차 출발!"이 다시는 뜨지 않아야 한다.
    cfg = _state_test_cfg(no_motion_frames=1, confirm_frames=2, suppress_motion_after_light=True)
    state = sa.State(cfg)
    sa.update_mode(state, pixel_count=0)  # -> LIGHT 모드
    sa.decide(state, pixel_count=0, light_color="RED")
    fired, label = sa.decide(state, pixel_count=0, light_color="GREEN")
    assert fired is True and label == "출발 가능!"

    # 신호 알림 이후 자아차량이 움직이기 시작 -> MOTION 모드 복귀
    fired = True
    for _ in range(5):
        sa.update_mode(state, pixel_count=100)
        fired, _ = sa.decide(state, pixel_count=100)
    assert fired is False


def test_decide_allows_motion_after_light_when_not_suppressed():
    # 영상 1·2처럼 앞차가 실제로 있는 경우(기본값 False)는 신호 알림 이후에도
    # 진짜 앞차 움직임이면 모션 기반 "앞차 출발!"이 정상적으로 떠야 한다.
    cfg = _state_test_cfg(no_motion_frames=1, confirm_frames=2, suppress_motion_after_light=False)
    state = sa.State(cfg)
    sa.update_mode(state, pixel_count=0)
    sa.decide(state, pixel_count=0, light_color="RED")
    sa.decide(state, pixel_count=0, light_color="GREEN")

    fired, label = False, None
    for _ in range(2):
        sa.update_mode(state, pixel_count=100)
        fired, label = sa.decide(state, pixel_count=100)
    assert fired is True
    assert label == "앞차 출발!"


def test_decide_does_not_fire_on_green_to_red():
    cfg = _state_test_cfg(no_motion_frames=1)
    state = sa.State(cfg)
    sa.update_mode(state, pixel_count=0)
    sa.decide(state, pixel_count=0, light_color="GREEN")
    fired, _ = sa.decide(state, pixel_count=0, light_color="RED")
    assert fired is False


def test_update_mode_stays_motion_mode_blocks_light_decide():
    # MOTION 모드에서는 light_color를 줘도 decide가 반응하지 않아야 한다
    cfg = _state_test_cfg(no_motion_frames=100)
    state = sa.State(cfg)
    sa.update_mode(state, pixel_count=0)
    assert state.mode == "MOTION"
    fired, _ = sa.decide(state, pixel_count=0, light_color="GREEN")
    assert fired is False


# ── 트랙바 (read_trackbars) ──────────────────────────────

def test_read_trackbars_updates_cfg_from_positions(monkeypatch):
    positions = {
        "diff_thresh": 22,
        "motion_px_thresh": 456,
        "confirm_frames": 7,
        "no_motion_frames": 33,
        "light_px_thresh": 99,
    }
    monkeypatch.setattr(sa.cv2, "getTrackbarPos", lambda key, window: positions[key])

    cfg = {
        "diff_thresh": 1, "motion_px_thresh": 1, "confirm_frames": 1,
        "no_motion_frames": 1, "light_px_thresh": 1,
    }
    out = sa.read_trackbars(cfg)
    assert out is cfg  # 같은 dict 객체를 그대로 갱신해야 State.cfg에도 반영됨
    assert cfg["diff_thresh"] == 22
    assert cfg["motion_px_thresh"] == 456
    assert cfg["confirm_frames"] == 7
    assert cfg["no_motion_frames"] == 33
    assert cfg["light_px_thresh"] == 99


def test_read_trackbars_clamps_frame_counts_to_at_least_one(monkeypatch):
    monkeypatch.setattr(sa.cv2, "getTrackbarPos", lambda key, window: 0)

    cfg = {
        "diff_thresh": 1, "motion_px_thresh": 1, "confirm_frames": 1,
        "no_motion_frames": 1, "light_px_thresh": 1,
    }
    sa.read_trackbars(cfg)
    assert cfg["confirm_frames"] == 1
    assert cfg["no_motion_frames"] == 1
    # diff_thresh/motion_px_thresh/light_px_thresh는 0도 유효한 값이라 clamp하지 않는다
    assert cfg["diff_thresh"] == 0
    assert cfg["motion_px_thresh"] == 0
    assert cfg["light_px_thresh"] == 0


# ── draw_rois ──────────────────────────────

def test_draw_rois_changes_frame_and_keeps_shape():
    import numpy as np

    frame = np.zeros((270, 480, 3), dtype=np.uint8)
    cfg = sa.CONFIG[1]
    out = sa.draw_rois(frame.copy(), cfg, "MOTION")
    assert out.shape == frame.shape
    assert not (out == frame).all()


# ── draw_overlay ──────────────────────────────

def test_draw_overlay_changes_frame_and_keeps_shape():
    import numpy as np

    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    usage = {"cpu": 10.0, "gpu": None}
    out = sa.draw_overlay(frame.copy(), True, "앞차 출발!", usage)
    assert out.shape == frame.shape
    assert not (out == frame).all()


def test_draw_overlay_without_fired_still_draws_usage_text():
    import numpy as np

    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    usage = {"cpu": 5.0, "gpu": None}
    out = sa.draw_overlay(frame.copy(), False, None, usage)
    assert not (out == frame).all()  # usage 텍스트는 항상 그려짐


def test_draw_overlay_handles_none_cpu_and_gpu():
    import numpy as np

    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    usage = {"cpu": None, "gpu": None}
    out = sa.draw_overlay(frame.copy(), False, None, usage)
    assert not (out == frame).all()
