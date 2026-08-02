import time
from pathlib import Path

import cv2
import numpy as np

from mission_a_departure_alert import PerformanceMonitor

try:
    import pythoncom
except ImportError:
    pythoncom = None

# ──────────────────────────────────────────────
# 전역 상수 · CONFIG — 실측(프레임 추출 + contour 검증) 기반값.
# docs/superpowers/specs/2026-07-31-start-alert-unified-pipeline-design.md 부록 참고.
# ──────────────────────────────────────────────
RESIZE_TARGET = (480, 270)  # (width, height) — 480x270 리사이즈 후 좌표 기준

# "출발 가능!"(신호등 전이) 알림 전용 음성. 모션 기반 "앞차 출발!"은 재생하지 않는다.
VOICE_PATH = "OpenCV_팀프로젝트_자료/음성 260731_153641.m4a"

CONFIG = {
    1: {  # Day_Car — 낮, 앞차 있음 (모션 검출이 주 경로)
        "video": "OpenCV_팀프로젝트_자료/도로영상/Day_Car.mp4",
        "roi_motion": (131, 143, 338, 225),
        "roi_light": (210, 10, 370, 55),
        "blur_ksize": 5,
        "diff_thresh": 15,
        "motion_px_thresh": 300,
        "confirm_frames": 4,
        "no_motion_frames": 20,
        "light_px_thresh": 25,
        "require_hough": False,
        "hsv_red1": ((0, 80, 80), (10, 255, 255)),
        "hsv_red2": ((170, 80, 80), (179, 255, 255)),
        "hsv_green": ((75, 80, 80), (100, 255, 255)),
        "suppress_motion_after_light": False,  # 앞차가 실제로 있으므로 신호+모션 둘 다 허용
        "debug": True,
    },
    2: {  # Night_Car — 밤, 앞차 있음 (신호 전이가 주 경로 — 실측상 이 영상은
          # 앞차의 실제 출발 모션이 거의 녹화되지 않음)
        "video": "OpenCV_팀프로젝트_자료/도로영상/Night_Car.mp4",
        "roi_motion": (190, 93, 310, 205),
        "roi_light": (200, 28, 295, 93),
        "blur_ksize": 5,
        "diff_thresh": 10,
        "motion_px_thresh": 300,
        "confirm_frames": 6,
        "no_motion_frames": 15,  # 짧게: 렌즈플레어/제동등 소등발 순간 스파이크로 MOTION
                                  # 모드로 튕겨나가도 LIGHT 모드 복귀 지연을 최소화하기 위함
        "light_px_thresh": 80,
        "require_hough": True,
        "hsv_red1": ((0, 80, 80), (10, 255, 255)),
        "hsv_red2": ((170, 80, 80), (179, 255, 255)),
        "hsv_green": ((75, 80, 80), (100, 255, 255)),
        "suppress_motion_after_light": False,  # 앞차가 실제로 있으므로 신호+모션 둘 다 허용
        "debug": True,
    },
    3: {  # Night_Nocar — 밤, 앞차 없음 (신호등 검출 전용)
        "video": "OpenCV_팀프로젝트_자료/도로영상/Night_Nocar.mp4",
        "roi_motion": (163, 188, 313, 225),  # 근접 도로, 대시보드(y~230+) 위로 회피
        "roi_light": (175, 20, 300, 120),
        "blur_ksize": 5,
        "diff_thresh": 10,
        "motion_px_thresh": 300,
        "confirm_frames": 6,
        "no_motion_frames": 15,
        "light_px_thresh": 80,
        "require_hough": True,
        "hsv_red1": ((0, 80, 80), (10, 255, 255)),
        "hsv_red2": ((170, 80, 80), (179, 255, 255)),
        "hsv_green": ((75, 80, 80), (100, 255, 255)),
        "suppress_motion_after_light": True,  # 앞차가 원래 없음 — 신호 알림 이후의 모션은
                                               # 항상 자아차량 자신의 움직임이므로 억제
        "debug": True,
    },
}


def resize_frame(frame, target=RESIZE_TARGET):
    """입력: BGR 프레임(임의 해상도). 출력: target 크기로 리사이즈된 BGR 프레임."""
    return cv2.resize(frame, target)


def preprocess(frame, cfg):
    """입력: 리사이즈된 BGR 프레임. 출력: 그레이+블러(+야간 밝기 보정) 1채널 영상."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if np.mean(gray) < 80:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.GaussianBlur(gray, (cfg["blur_ksize"], cfg["blur_ksize"]), 0)


def detect_motion(prev_gray, cur_gray, roi, cfg):
    """입력: 이전/현재 전처리 프레임, ROI(x1,y1,x2,y2). 출력: (움직인 화소 수, 마스크)."""
    x1, y1, x2, y2 = roi
    prev_roi = prev_gray[y1:y2, x1:x2]
    cur_roi = cur_gray[y1:y2, x1:x2]
    diff = cv2.absdiff(prev_roi, cur_roi)
    _, mask = cv2.threshold(diff, cfg["diff_thresh"], 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=2)
    return int(np.sum(mask > 0)), mask


def detect_light(frame, cfg):
    """입력: 리사이즈된 BGR 프레임. 출력: (신호 색 'RED'/'GREEN'/None, 합성 마스크)."""
    x1, y1, x2, y2 = cfg["roi_light"]
    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    mask_red = cv2.bitwise_or(
        cv2.inRange(hsv, cfg["hsv_red1"][0], cfg["hsv_red1"][1]),
        cv2.inRange(hsv, cfg["hsv_red2"][0], cfg["hsv_red2"][1]),
    )
    mask_green = cv2.inRange(hsv, cfg["hsv_green"][0], cfg["hsv_green"][1])

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)

    def passes(mask, px_count):
        if px_count <= cfg["light_px_thresh"]:
            return False
        if not cfg["require_hough"]:
            return True
        circles = cv2.HoughCircles(
            mask, cv2.HOUGH_GRADIENT, dp=1.2, minDist=8,
            param1=50, param2=15, minRadius=2, maxRadius=20,
        )
        return circles is not None

    red_px = int(np.sum(mask_red > 0))
    green_px = int(np.sum(mask_green > 0))
    combined_mask = cv2.bitwise_or(mask_red, mask_green)

    color = None
    if passes(mask_green, green_px):
        color = "GREEN"
    elif passes(mask_red, red_px):
        color = "RED"
    return color, combined_mask


# mission_a_departure_alert.py의 PerformanceMonitor를 그대로 재사용해, 영상 1·2·3의
# CPU/GPU 표시 기준을 통일한다: CPU는 시스템 전체 사용률, GPU는 NVML로 실제 조회를
# 시도하되(이 환경은 NVIDIA GPU가 없어 항상 실패 → None) 1초에 한 번만 갱신한다.
_performance_monitor = PerformanceMonitor()


def get_usage():
    """(시스템 전체 CPU%, GPU% 또는 None) 딕셔너리 반환. GPU는 NVIDIA가 없으면 None."""
    cpu, gpu = _performance_monitor.update()
    return {"cpu": cpu, "gpu": gpu}


class State:
    """모션→신호등 모드 전환과 출발 판정에 필요한 누적 상태."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.mode = "MOTION"
        self.no_motion_counter = 0
        self.consecutive_motion = 0
        self.prev_light = None
        self.light = None
        self.stopped_confirmed = False  # 정차가 한 번이라도 확인됐는지
        self.departed = False  # LIGHT 모드에서 출발 알림이 뜬 적이 있는지


def update_mode(state, pixel_count):
    """매 프레임 roi_motion 결과로 MOTION/LIGHT 모드를 전환한다.
    움직임 감지 시 즉시 MOTION 복귀, no_motion_frames 연속 무움직임 시 LIGHT 전환하며
    이때 '정차 확인'도 함께 세운다(모션 알림의 선행 조건)."""
    cfg = state.cfg
    if pixel_count > cfg["motion_px_thresh"]:
        state.no_motion_counter = 0
        state.mode = "MOTION"
    else:
        state.no_motion_counter += 1
        if state.no_motion_counter >= cfg["no_motion_frames"]:
            state.mode = "LIGHT"
            state.stopped_confirmed = True


def decide(state, pixel_count=None, light_color=None):
    """현재 모드에 따라 출발 알림 발동 여부를 판정한다.
    모션 기반 알림은 반드시 이전에 정차가 확인된 경우에만 허용한다(주행 중 오발동 방지).
    cfg["suppress_motion_after_light"]가 True인 영상(예: 앞차가 아예 없는 영상)에서는
    신호 기반 "출발 가능!"이 한 번 뜬 뒤로는 모션 기반 알림을 더 이상 내지 않는다 —
    그 이후의 roi_motion 변화는 실제로는 앞차가 아니라 자아차량 자신이 출발하며 생기는
    화면 흐름이기 때문이다. 앞차가 실제로 존재하는 영상(1·2)은 이 옵션을 꺼둬서,
    신호 알림과 모션 알림이 서로 다른 의미(신호 전이 vs 실제 앞차 움직임)로 둘 다 뜨게 둔다.
    반환: (발동 여부, 알림 문구 또는 None)."""
    cfg = state.cfg
    fired = False
    label = None

    if state.mode == "MOTION" and pixel_count is not None:
        motion_blocked = cfg.get("suppress_motion_after_light", False) and state.departed
        if state.stopped_confirmed and not motion_blocked and pixel_count > cfg["motion_px_thresh"]:
            state.consecutive_motion += 1
        else:
            state.consecutive_motion = 0
        if state.consecutive_motion >= cfg["confirm_frames"]:
            state.consecutive_motion = 0
            state.stopped_confirmed = False
            fired = True
            label = "앞차 출발!"

    if state.mode == "LIGHT" and light_color is not None:
        state.prev_light = state.light
        state.light = light_color
        if state.prev_light == "RED" and state.light == "GREEN":
            fired = True
            label = "출발 가능!"
            state.departed = True

    return fired, label


def draw_rois(frame, cfg, mode):
    """현재 모드에 맞는 ROI 사각형을 프레임 위에 그린다.
    모션 ROI는 항상 옅은 색으로, 활성 ROI(현재 모드가 보고 있는 ROI)는 굵게 강조한다."""
    mx1, my1, mx2, my2 = cfg["roi_motion"]
    lx1, ly1, lx2, ly2 = cfg["roi_light"]

    motion_color = (255, 200, 0)  # 하늘색 계열 (BGR)
    light_color = (0, 200, 255)  # 주황 계열 (BGR)
    motion_thickness = 2 if mode == "MOTION" else 1
    light_thickness = 2 if mode == "LIGHT" else 1

    cv2.rectangle(frame, (mx1, my1), (mx2, my2), motion_color, motion_thickness)
    cv2.putText(frame, "MOTION ROI", (mx1, max(0, my1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, motion_color, 1)

    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), light_color, light_thickness)
    cv2.putText(frame, "LIGHT ROI", (lx1, max(0, ly1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, light_color, 1)
    return frame


def draw_overlay(frame, fired, label, usage):
    """알림 오버레이(발동 시에만) + CPU/GPU 텍스트(항상)를 프레임에 그린다.
    fired는 '지금 이 프레임에 알림을 화면에 그릴지'를 뜻한다(호출부에서 일정 시간
    유지시킬 수 있음 — main()의 alert_remaining 참고). usage['cpu']/['gpu']는
    아직 갱신 전이거나(첫 1초) GPU가 없으면 None일 수 있다."""
    if fired:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, h), (0, 255, 0), 4)
        cv2.putText(frame, label, (10, h // 2), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 0), 2)

    cpu = usage.get("cpu")
    gpu = usage.get("gpu")
    cpu_text = "N/A" if cpu is None else f"{cpu:.0f}%"
    gpu_text = "N/A" if gpu is None else f"{gpu:.0f}%"
    usage_text = f"CPU: {cpu_text}   GPU: {gpu_text}"
    cv2.putText(frame, usage_text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return frame


def play_alert_voice(path=VOICE_PATH):
    """"출발 가능!" 발동 시 m4a 음성을 별도 창 없이 한 번 재생한다.
    반환값(플레이어 객체)을 호출부에서 계속 들고 있어야 재생 도중 COM 객체가 GC되어
    끊기지 않는다. pywin32/파일이 없으면 조용히 실패하고 None을 반환한다."""
    try:
        import win32com.client

        if not Path(path).exists():
            raise FileNotFoundError(path)

        player = win32com.client.Dispatch("WMPlayer.OCX")
        player.settings.volume = 100
        player.settings.setMode("loop", False)
        player.currentMedia = player.newMedia(str(Path(path).resolve()))
        player.controls.play()
        print(f"[VOICE] 재생: {Path(path).name}")
        return player
    except (ImportError, FileNotFoundError, OSError, RuntimeError) as error:
        print(f"[VOICE] 알림 음성을 재생하지 못했습니다: {error}")
        return None


TRACKBAR_WINDOW = "Threshold Tuning"

# 트랙바로 조절할 핵심 임계치 5개: (cfg 키, 트랙바 최대값)
TRACKBAR_SPECS = (
    ("diff_thresh", 100),
    ("motion_px_thresh", 5000),
    ("confirm_frames", 30),
    ("no_motion_frames", 100),
    ("light_px_thresh", 500),
)


def create_trackbars(cfg, window_name=TRACKBAR_WINDOW):
    """임계치 튜닝용 트랙바 5개를 생성한다. cfg의 현재 값을 초기값으로 사용."""
    cv2.namedWindow(window_name)
    for key, max_val in TRACKBAR_SPECS:
        initial = min(cfg[key], max_val)
        cv2.createTrackbar(key, window_name, initial, max_val, lambda x: None)
    return window_name


def read_trackbars(cfg, window_name=TRACKBAR_WINDOW):
    """트랙바 현재 위치를 읽어 cfg에 반영한다(같은 dict 객체를 그대로 갱신).
    confirm_frames/no_motion_frames는 0이면 즉시/매프레임 발동하는 의미 없는 값이 되므로
    최소 1로 clamp한다."""
    for key, _max_val in TRACKBAR_SPECS:
        value = cv2.getTrackbarPos(key, window_name)
        if key in ("confirm_frames", "no_motion_frames"):
            value = max(1, value)
        cfg[key] = value
    return cfg


def main(video_id=1, headless=False, max_frames=None, start_seconds=0.0):
    """영상을 읽어 통합 파이프라인(모션 ROI 우선 → 무움직임 지속 시 신호등 ROI)을 돌린다.
    headless=True면 GUI 창을 띄우지 않는다(자동화 테스트용).
    start_seconds>0이면 그 지점부터 재생을 시작한다(정차 대기 구간을 건너뛰고 싶을 때).
    반환값: 발동된 (프레임 인덱스, 알림 문구) 리스트. 프레임 인덱스는 항상 영상 처음
    기준 절대 프레임 번호이므로, start_seconds를 줘도 캘리브레이션 문서의 프레임 번호와
    그대로 비교할 수 있다."""
    cfg = dict(CONFIG[video_id])  # 트랙바로 실행 중 값이 바뀌어도 전역 CONFIG는 건드리지 않음
    cap = cv2.VideoCapture(cfg["video"])
    state = State(cfg)
    fired_events = []

    if start_seconds:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000)
    frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))  # 시크 지점의 절대 프레임 번호

    ret, frame = cap.read()
    if not ret:
        print("영상 로드 실패")
        return fired_events
    frame = resize_frame(frame)
    prev_gray = preprocess(frame, cfg)

    if not headless:
        create_trackbars(cfg)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval_ms = 1000.0 / fps
    alert_hold_frames = max(1, int(fps * 1.5))  # 알림 문구를 약 1.5초간 화면에 유지
    alert_label = None
    alert_remaining = 0
    audio_player = None
    while True:
        frame_started = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if max_frames and frame_idx > max_frames:
            break

        if not headless:
            read_trackbars(cfg)

        frame = resize_frame(frame)
        cur_gray = preprocess(frame, cfg)

        pixel_count, motion_mask = detect_motion(prev_gray, cur_gray, cfg["roi_motion"], cfg)
        update_mode(state, pixel_count)

        light_color = None
        debug_mask = motion_mask
        if state.mode == "LIGHT":
            light_color, light_mask = detect_light(frame, cfg)
            debug_mask = light_mask

        fired, label = decide(state, pixel_count=pixel_count, light_color=light_color)
        if fired:
            fired_events.append((frame_idx, label))
            print(f"[ALERT] frame {frame_idx}: {label}")
            alert_label = label
            alert_remaining = alert_hold_frames
            if not headless and label == "출발 가능!":
                audio_player = play_alert_voice()

        show_alert = alert_remaining > 0
        if alert_remaining > 0:
            alert_remaining -= 1

        usage = get_usage()
        frame = draw_rois(frame, cfg, state.mode)
        frame = draw_overlay(frame, show_alert, alert_label, usage)

        if not headless:
            if cfg.get("debug", False):
                cv2.imshow("[DEBUG] 현재 모드 마스크", debug_mask)
            cv2.imshow("Start Alert System", frame)
            if pythoncom is not None:
                # WMPlayer(win32com) 재생이 실제로 시작·진행되려면 COM 메시지 펌프가
                # 필요하다. 펌프가 없으면 play()를 불러도 상태가 계속
                # "Transitioning"에 멈춰 소리가 안 난다 — 매 프레임 한 번씩 비워준다.
                pythoncom.PumpWaitingMessages()
            # 처리에 이미 걸린 시간을 빼고 남은 시간만 대기해, 처리 지연으로
            # 재생 속도가 실제 fps보다 느려지지 않게 한다.
            processing_ms = (time.perf_counter() - frame_started) * 1000.0
            delay = max(1, round(frame_interval_ms - processing_ms))
            if cv2.waitKey(delay) & 0xFF == ord('q'):
                break

        prev_gray = cur_gray

    cap.release()
    if not headless:
        cv2.destroyAllWindows()
    return fired_events


def run_cli(video_id, start_seconds=0.0):
    """CLI 진입점: 영상 1·2는 mission_a_departure_alert.py(별도 검출 로직)에 위임하고,
    영상 3만 이 파일의 통합 파이프라인(main())을 사용한다.
    start_seconds는 현재 영상 3(main())에서만 지원한다."""
    if video_id in (1, 2):
        import mission_a_departure_alert as mission_a

        video_path = mission_a.resolve_video_path(Path(CONFIG[video_id]["video"]))
        mission_a.run(video_path, mode="auto", display=True)
    else:
        main(video_id=video_id, start_seconds=start_seconds)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="출발 알림 시스템")
    parser.add_argument(
        "--video", type=int, default=1, choices=[1, 2, 3],
        help="영상 번호: 1=낮/앞차(mission_a), 2=밤/앞차(mission_a), 3=밤/신호등(통합 파이프라인)",
    )
    parser.add_argument(
        "--start", type=float, default=24.0,
        help="재생 시작 시각(초, 영상 3에서만 지원). 기본값 24초(처음부터 보려면 --start 0).",
    )
    args = parser.parse_args()
    run_cli(args.video, start_seconds=args.start)
