import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import start_alert as sa


def _events_with_label(events, label):
    return [e for e in events if e[1] == label]


def test_main_runs_headless_without_crashing_on_all_videos():
    for video_id in (1, 2, 3):
        events = sa.main(video_id=video_id, headless=True, max_frames=60)
        assert isinstance(events, list)


def test_day_car_does_not_fire_during_initial_driving_segment():
    # 회귀 테스트: frame 1~150은 자아차량이 아직 교차로로 주행 중인 구간(카메라 자체가
    # 움직임)이라 모션이 크지만, 정차가 확인된 적이 없으므로 "앞차 출발!"이 뜨면 안 된다.
    events = sa.main(video_id=1, headless=True, max_frames=150)
    assert _events_with_label(events, "앞차 출발!") == []


def test_day_car_fires_motion_alert_near_departure_frame_range():
    # 실측: 정차 구간(frame 150~650)은 조용하고, 출발 모션 급증은 frame 700~760
    # 부근에서 시작해 confirm_frames=4 이내에 발동됨. 신호가 먼저 초록으로 바뀌어
    # "출발 가능!"(LIGHT 모드)이 그보다 먼저 뜰 수 있으므로, "앞차 출발!" 라벨만 걸러서 확인한다.
    events = sa.main(video_id=1, headless=True, max_frames=None)
    motion_events = _events_with_label(events, "앞차 출발!")
    assert len(motion_events) > 0
    assert 690 <= motion_events[0][0] <= 800, events


def test_night_car_fires_light_alert_near_transition_frame_range():
    # 실측: red_px가 0으로 급락(=GREEN 전이)하는 시점이 frame 1476~1650 구간
    # (no_motion_frames=15로 인한 LIGHT 모드 재진입 지연 포함 여유범위).
    events = sa.main(video_id=2, headless=True, max_frames=None)
    light_events = _events_with_label(events, "출발 가능!")
    assert len(light_events) > 0
    assert 1450 <= light_events[0][0] <= 1650, events


def test_night_nocar_fires_light_alert_near_transition_frame_range():
    # 실측: red_px가 0으로 급락하는 시점이 frame 2652~2856 구간.
    events = sa.main(video_id=3, headless=True, max_frames=None)
    light_events = _events_with_label(events, "출발 가능!")
    assert len(light_events) > 0
    assert 2600 <= light_events[0][0] <= 2900, events


def test_night_nocar_start_seconds_seeks_and_still_fires_light_alert():
    # start_seconds로 45초 지점(정지된 정차 구간, 약 frame 2542 @ ~56.5fps)부터 시작해도
    # 프레임 번호는 절대값을 유지하고, 같은 신호 전이 알림(frame 2600~2900)이 떠야 한다.
    events = sa.main(video_id=3, headless=True, start_seconds=45.0)
    light_events = _events_with_label(events, "출발 가능!")
    assert len(light_events) > 0
    assert 2600 <= light_events[0][0] <= 2900, events


def test_night_nocar_never_fires_motion_alert():
    # 회귀 테스트: 영상 3은 애초에 앞차가 없으므로(suppress_motion_after_light=True),
    # 신호 알림 이후 자아차량 자신이 움직여도 "앞차 출발!"이 뜨면 안 된다.
    events = sa.main(video_id=3, headless=True, max_frames=None)
    assert _events_with_label(events, "앞차 출발!") == [], events
