# -*- coding: utf-8 -*-
"""미션 A 확장: 낮/밤 앞차 출발 알림.

PDF의 필수 파이프라인을 그대로 사용한다.
ROI -> 그레이스케일/블러/리사이즈 -> absdiff -> threshold
-> morphologyEx/dilate -> 움직임 화소 수 -> 연속 프레임 판정 -> 알림

실행 예시
---------
낮 영상:
    python mission_a_departure_alert.py --video OpenCV_팀프로젝트_자료/도로영상/Day_Car.mp4

밤 영상:
    python mission_a_departure_alert.py --video OpenCV_팀프로젝트_자료/도로영상/Night_Car.mp4

검증용(창을 띄우지 않음):
    python mission_a_departure_alert.py --video OpenCV_팀프로젝트_자료/도로영상/Day_Car.mp4 --no-display
"""

from __future__ import annotations

import argparse
import ctypes
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import psutil
except ImportError:
    psutil = None

try:
    import pythoncom
except ImportError:
    pythoncom = None


SCRIPT_DIR = Path(__file__).resolve().parent
WINDOW_TITLE = "Mission A - Departure Alert"
MASK_TITLE = "Mission A - Motion Mask"
TAILLIGHT_MASK_TITLE = "Mission A - Taillight HSV Mask"
PROCESS_SIZE = (320, 180)
PROCESS_INTERVAL_SECONDS = 0.10
PERFORMANCE_UPDATE_SECONDS = 1.0
DEPARTURE_VOICE_PATH = SCRIPT_DIR / "OpenCV_팀프로젝트_자료" / "음성 260731_153641.m4a"

# Night_Car.mp4 전용 후미등 탐색 설정
TAILLIGHT_SEARCH_ROI = (0.30, 0.32, 0.70, 0.75)
TAILLIGHT_RED_LOW_1 = (0, 145, 155)
TAILLIGHT_RED_HIGH_1 = (12, 255, 255)
TAILLIGHT_RED_LOW_2 = (168, 145, 155)
TAILLIGHT_RED_HIGH_2 = (179, 255, 255)
TAILLIGHT_CONFIRM_SAMPLES = 5


@dataclass(frozen=True)
class DetectionProfile:
    """낮/밤 영상별로 분리한 조정값."""

    name: str
    roi: tuple[float, float, float, float]
    diff_threshold: int
    stable_ratio: float
    moving_ratio: float
    stable_seconds: float
    moving_seconds: float


class NvmlUtilization(ctypes.Structure):
    """NVML이 반환하는 GPU/메모리 사용률 구조체."""

    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class PerformanceMonitor:
    """CPU 및 첫 번째 NVIDIA GPU 사용률을 낮은 빈도로 조회한다."""

    def __init__(self) -> None:
        self.cpu_percent: float | None = None
        self.gpu_percent: float | None = None
        self.last_update = 0.0
        self.nvml = None
        self.gpu_handle = ctypes.c_void_p()

        if psutil is not None:
            psutil.cpu_percent(interval=None)

        try:
            nvml_path = Path(r"C:\Windows\System32\nvml.dll")
            self.nvml = ctypes.WinDLL(str(nvml_path))
            self.nvml.nvmlInit_v2.restype = ctypes.c_int
            self.nvml.nvmlDeviceGetHandleByIndex_v2.argtypes = [
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self.nvml.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            self.nvml.nvmlDeviceGetUtilizationRates.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(NvmlUtilization),
            ]
            self.nvml.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
            self.nvml.nvmlShutdown.restype = ctypes.c_int

            if self.nvml.nvmlInit_v2() != 0:
                self.nvml = None
            elif (
                self.nvml.nvmlDeviceGetHandleByIndex_v2(
                    0,
                    ctypes.byref(self.gpu_handle),
                )
                != 0
            ):
                self.nvml.nvmlShutdown()
                self.nvml = None
        except (AttributeError, FileNotFoundError, OSError):
            self.nvml = None

    def update(self) -> tuple[float | None, float | None]:
        """1초마다 값을 갱신하고 그 사이에는 마지막 값을 반환한다."""
        now = time.monotonic()
        if now - self.last_update < PERFORMANCE_UPDATE_SECONDS:
            return self.cpu_percent, self.gpu_percent

        self.last_update = now
        if psutil is not None:
            self.cpu_percent = float(psutil.cpu_percent(interval=None))

        if self.nvml is not None:
            utilization = NvmlUtilization()
            result = self.nvml.nvmlDeviceGetUtilizationRates(
                self.gpu_handle,
                ctypes.byref(utilization),
            )
            self.gpu_percent = float(utilization.gpu) if result == 0 else None

        return self.cpu_percent, self.gpu_percent

    def close(self) -> None:
        if self.nvml is not None:
            self.nvml.nvmlShutdown()
            self.nvml = None


# ROI는 (x1, y1, x2, y2)를 영상 크기에 대한 비율로 표현한다.
# 해상도가 1280x720 또는 1920x1080이어도 같은 앞차 영역을 사용한다.
PROFILES = {
    "day": DetectionProfile(
        name="DAY",
        roi=(0.34, 0.38, 0.66, 0.82),
        diff_threshold=20,
        stable_ratio=0.010,
        moving_ratio=0.025,
        stable_seconds=1.5,
        moving_seconds=0.4,
    ),
    "night": DetectionProfile(
        name="NIGHT",
        roi=(0.39, 0.38, 0.61, 0.80),
        diff_threshold=12,
        stable_ratio=0.020,
        moving_ratio=0.055,
        stable_seconds=1.5,
        moving_seconds=0.4,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="낮/밤 앞차 출발 알림")
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("OpenCV_팀프로젝트_자료/도로영상/Day_Car.mp4"),
        help="입력 영상 경로",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "day", "night"),
        default="auto",
        help="낮/밤 프로필 선택(기본: 파일명과 밝기로 자동 판정)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="OpenCV 창 없이 끝까지 처리하여 검증",
    )
    return parser.parse_args()


def resolve_video_path(video_path: Path) -> Path:
    """현재 경로와 스크립트 경로를 차례로 확인한다."""
    if video_path.is_absolute() and video_path.exists():
        return video_path

    current_candidate = Path.cwd() / video_path
    if current_candidate.exists():
        return current_candidate.resolve()

    script_candidate = SCRIPT_DIR / video_path
    if script_candidate.exists():
        return script_candidate.resolve()

    raise FileNotFoundError(f"영상을 찾을 수 없습니다: {video_path}")


def estimate_brightness(capture: cv2.VideoCapture) -> float:
    """첫 부분의 평균 밝기를 구한 뒤 재생 위치를 처음으로 돌린다."""
    brightness_values = []
    for _ in range(10):
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness_values.append(float(gray.mean()))

    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if not brightness_values:
        return 0.0
    return sum(brightness_values) / len(brightness_values)


def select_profile(
    mode: str,
    video_path: Path,
    capture: cv2.VideoCapture,
) -> DetectionProfile:
    if mode in PROFILES:
        return PROFILES[mode]

    filename = video_path.name.lower()
    if "night" in filename:
        return PROFILES["night"]
    if "day" in filename:
        return PROFILES["day"]

    brightness = estimate_brightness(capture)
    return PROFILES["night"] if brightness < 70 else PROFILES["day"]


def roi_coordinates(
    frame: np.ndarray,
    roi_ratio: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    """비율 ROI를 현재 프레임의 픽셀 좌표로 변환한다."""
    height, width = frame.shape[:2]
    x1 = int(width * roi_ratio[0])
    y1 = int(height * roi_ratio[1])
    x2 = int(width * roi_ratio[2])
    y2 = int(height * roi_ratio[3])
    return x1, y1, x2, y2


def select_taillight_pair(
    candidates: list[tuple[int, int, int, int, float]],
    search_width: int,
    search_height: int,
) -> tuple[
    tuple[int, int, int, int, float],
    tuple[int, int, int, int, float],
] | None:
    """좌우 대칭에 가까운 빨간 윤곽 2개를 후미등 쌍으로 선택한다."""
    candidates.sort(key=lambda item: item[0])
    best_pair = None
    best_score = float("-inf")

    for index, left in enumerate(candidates):
        for right in candidates[index + 1 :]:
            lx, ly, lw, lh, left_area = left
            rx, ry, rw, rh, right_area = right
            left_center_x = lx + lw / 2
            left_center_y = ly + lh / 2
            right_center_x = rx + rw / 2
            right_center_y = ry + rh / 2

            separation = right_center_x - left_center_x
            vertical_gap = abs(right_center_y - left_center_y)
            area_ratio = max(left_area, right_area) / max(
                1.0,
                min(left_area, right_area),
            )
            pair_center_x = (left_center_x + right_center_x) / 2

            if not 0.25 * search_width <= separation <= 0.72 * search_width:
                continue
            if vertical_gap > 0.10 * search_height:
                continue
            if area_ratio > 5.0:
                continue
            if left_center_x >= search_width * 0.50:
                continue
            if right_center_x <= search_width * 0.50:
                continue
            if abs(pair_center_x - search_width / 2) > 0.16 * search_width:
                continue

            score = (
                left_area
                + right_area
                - vertical_gap * 8
                - abs(pair_center_x - search_width / 2) * 4
            )
            if score > best_score:
                best_score = score
                best_pair = (left, right)

    return best_pair


def detect_taillight_roi(
    frame: np.ndarray,
) -> tuple[
    tuple[int, int, int, int] | None,
    np.ndarray,
    list[tuple[int, int, int, int]],
]:
    """HSV 빨간색 후미등 쌍을 찾아 차량 주변 ROI를 반환한다."""
    search_x1, search_y1, search_x2, search_y2 = roi_coordinates(
        frame,
        TAILLIGHT_SEARCH_ROI,
    )
    search = frame[search_y1:search_y2, search_x1:search_x2]

    # PDF 7p 야간 확장:
    # BGR -> HSV -> 빨강 2범위 inRange -> bitwise_or
    hsv = cv2.cvtColor(search, cv2.COLOR_BGR2HSV)
    red_low = cv2.inRange(
        hsv,
        TAILLIGHT_RED_LOW_1,
        TAILLIGHT_RED_HIGH_1,
    )
    red_high = cv2.inRange(
        hsv,
        TAILLIGHT_RED_LOW_2,
        TAILLIGHT_RED_HIGH_2,
    )
    red_mask = cv2.bitwise_or(red_low, red_high)

    # 작은 반사광을 제거하고 같은 후미등에 속한 빨간 영역을 연결한다.
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    red_mask = cv2.morphologyEx(
        red_mask,
        cv2.MORPH_OPEN,
        open_kernel,
    )
    red_mask = cv2.morphologyEx(
        red_mask,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=2,
    )

    contours, _ = cv2.findContours(
        red_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    search_height, search_width = search.shape[:2]
    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, width, height = cv2.boundingRect(contour)
        center_y = y + height / 2
        if (
            35 <= area <= search_width * search_height * 0.05
            and search_height * 0.12 <= center_y <= search_height * 0.68
            and width >= 3
            and height >= 3
        ):
            candidates.append((x, y, width, height, area))

    pair = select_taillight_pair(candidates, search_width, search_height)
    if pair is None:
        return None, red_mask, []

    left, right = pair
    lx, ly, lw, lh, _ = left
    rx, ry, rw, rh, _ = right
    left_center_x = lx + lw / 2
    left_center_y = ly + lh / 2
    right_center_x = rx + rw / 2
    right_center_y = ry + rh / 2
    separation = right_center_x - left_center_x
    center_x = (left_center_x + right_center_x) / 2
    center_y = (left_center_y + right_center_y) / 2

    # 후미등은 차량 위치 탐색에만 사용한다. 실제 차영상 ROI는
    # 램프 밝기 변화의 영향을 덜 받는 두 후미등 사이 차체 중심부로 좁힌다.
    roi_x1 = search_x1 + int(center_x - separation * 0.40)
    roi_x2 = search_x1 + int(center_x + separation * 0.40)
    roi_y1 = search_y1 + int(center_y - separation * 0.15)
    roi_y2 = search_y1 + int(center_y + separation * 0.35)

    frame_height, frame_width = frame.shape[:2]
    roi_x1 = max(0, roi_x1)
    roi_y1 = max(0, roi_y1)
    roi_x2 = min(frame_width, roi_x2)
    roi_y2 = min(frame_height, roi_y2)

    if roi_x2 - roi_x1 < 160 or roi_y2 - roi_y1 < 120:
        return None, red_mask, []

    boxes = [
        (search_x1 + lx, search_y1 + ly, lw, lh),
        (search_x1 + rx, search_y1 + ry, rw, rh),
    ]
    return (roi_x1, roi_y1, roi_x2, roi_y2), red_mask, boxes


def preprocess(
    frame: np.ndarray,
    roi: tuple[int, int, int, int],
) -> np.ndarray:
    """ROI만 잘라 그레이스케일, 리사이즈, 블러를 적용한다."""
    x1, y1, x2, y2 = roi
    cropped = frame[y1:y2, x1:x2]

    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, PROCESS_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray


def detect_motion(
    previous: np.ndarray,
    current: np.ndarray,
    profile: DetectionProfile,
) -> tuple[float, np.ndarray, np.ndarray]:
    """이전 ROI와 현재 ROI의 움직임 화소 비율을 반환한다."""
    diff = cv2.absdiff(previous, current)
    _, mask = cv2.threshold(
        diff,
        profile.diff_threshold,
        255,
        cv2.THRESH_BINARY,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)

    moving_pixels = cv2.countNonZero(mask)
    moving_ratio = moving_pixels / mask.size
    return moving_ratio, diff, mask


def draw_status(
    frame: np.ndarray,
    roi: tuple[int, int, int, int],
    profile: DetectionProfile,
    state: str,
    motion_ratio: float,
    stable_count: int,
    moving_count: int,
    stable_required: int,
    moving_required: int,
    cpu_percent: float | None,
    gpu_percent: float | None,
    taillight_boxes: list[tuple[int, int, int, int]],
    taillight_status: str,
) -> None:
    """ROI, 상태, 검출 수치를 원본 프레임 위에 표시한다."""
    x1, y1, x2, y2 = roi
    state_colors = {
        "SEARCHING_TAILLIGHTS": (255, 120, 255),
        "SEARCHING_STOP": (0, 200, 255),
        "ARMED": (255, 220, 0),
        "DEPARTED": (0, 255, 0),
    }
    color = state_colors[state]

    # 상태 글자가 밝은 배경에서도 잘 보이도록 반투명 패널을 먼저 그린다.
    panel = frame.copy()
    cv2.rectangle(panel, (10, 10), (610, 242), (0, 0, 0), cv2.FILLED)
    cv2.addWeighted(panel, 0.62, frame, 0.38, 0, frame)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    for box_x, box_y, box_width, box_height in taillight_boxes:
        cv2.rectangle(
            frame,
            (box_x, box_y),
            (box_x + box_width, box_y + box_height),
            (0, 0, 255),
            3,
        )
    cv2.putText(
        frame,
        f"MODE: {profile.name}",
        (25, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"TAIL ROI: {taillight_status}",
        (25, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 180, 255),
        2,
        cv2.LINE_AA,
    )
    cpu_text = "N/A" if cpu_percent is None else f"{cpu_percent:.1f}%"
    gpu_text = "N/A" if gpu_percent is None else f"{gpu_percent:.1f}%"
    cv2.putText(
        frame,
        f"CPU: {cpu_text}   GPU: {gpu_text}",
        (25, 184),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (180, 255, 180),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"STATE: {state}",
        (25, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"MOTION: {motion_ratio:.3f} / {profile.moving_ratio:.3f}",
        (25, 116),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"STOP {stable_count}/{stable_required}  MOVE {moving_count}/{moving_required}",
        (25, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def play_departure_voice(path: Path = DEPARTURE_VOICE_PATH):
    """출발 확정 시 m4a 음성을 별도 창 없이 한 번 재생한다.
    반환값(플레이어 객체)을 호출부에서 계속 들고 있어야 재생 도중 COM 객체가
    GC되어 끊기지 않는다. 재생을 실제로 진행시키려면 호출 이후 루프에서
    pythoncom.PumpWaitingMessages()를 계속 불러줘야 한다(안 그러면 WMPlayer가
    playState=Transitioning에서 멈춰 소리가 안 남)."""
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
        print(f"[VOICE] 출발 음성을 재생하지 못했습니다: {error}")
        return None


def run(video_path: Path, mode: str, display: bool) -> int:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    profile = select_profile(mode, video_path, capture)
    sample_step = max(1, round(fps * PROCESS_INTERVAL_SECONDS))
    # 60fps 영상은 한 프레임씩 건너뛰어 30fps로 표시한다.
    # 움직임 검출은 원래 6프레임 간격이므로 분석 프레임은 그대로 유지된다.
    playback_step = 2 if fps >= 45 else 1
    sample_period = sample_step / fps
    stable_required = max(
        1,
        math.ceil(profile.stable_seconds / sample_period),
    )
    moving_required = max(
        1,
        math.ceil(profile.moving_seconds / sample_period),
    )

    use_taillight_roi = (
        profile.name == "NIGHT"
        and video_path.name.casefold() == "night_car.mp4"
    )
    state = "SEARCHING_TAILLIGHTS" if use_taillight_roi else "SEARCHING_STOP"
    previous = None
    last_mask = np.zeros(PROCESS_SIZE[::-1], dtype=np.uint8)
    last_taillight_mask = np.zeros(PROCESS_SIZE[::-1], dtype=np.uint8)
    taillight_boxes: list[tuple[int, int, int, int]] = []
    taillight_history: deque[tuple[int, int, int, int]] = deque(
        maxlen=TAILLIGHT_CONFIRM_SAMPLES,
    )
    active_roi: tuple[int, int, int, int] | None = None
    taillight_roi_locked = False
    motion_ratio = 0.0
    stable_count = 0
    moving_count = 0
    frame_index = 0
    alert_time = None
    audio_player = None
    performance = PerformanceMonitor()
    cpu_percent = None
    gpu_percent = None

    print(f"[VIDEO] {video_path.name}")
    print(f"[PROFILE] {profile.name}, FPS={fps:.2f}, sample_step={sample_step}")
    print(
        f"[PLAYBACK] display_fps={fps / playback_step:.2f}, "
        f"frame_step={playback_step}"
    )
    print(
        f"[CONFIG] diff={profile.diff_threshold}, "
        f"stable<={profile.stable_ratio:.3f}, "
        f"moving>={profile.moving_ratio:.3f}"
    )
    if use_taillight_roi:
        print(
            "[TAIL] HSV red mask + contour pair로 "
            "Night_Car 차량 ROI를 찾습니다."
        )

    if display:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        cv2.namedWindow(MASK_TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_TITLE, 1280, 720)
        cv2.resizeWindow(MASK_TITLE, 640, 360)
        if use_taillight_roi:
            cv2.namedWindow(TAILLIGHT_MASK_TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(TAILLIGHT_MASK_TITLE, 640, 360)

    try:
        while True:
            frame_started = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                break

            cpu_percent, gpu_percent = performance.update()

            if frame_index % sample_step == 0:
                if use_taillight_roi:
                    if not taillight_roi_locked:
                        (
                            candidate_roi,
                            last_taillight_mask,
                            taillight_boxes,
                        ) = detect_taillight_roi(frame)

                        if candidate_roi is None:
                            taillight_history.clear()
                        else:
                            taillight_history.append(candidate_roi)

                        if len(taillight_history) >= TAILLIGHT_CONFIRM_SAMPLES:
                            coordinates = np.array(
                                taillight_history,
                                dtype=np.float64,
                            )
                            active_roi = tuple(
                                int(value)
                                for value in np.median(
                                    coordinates,
                                    axis=0,
                                )
                            )
                            taillight_roi_locked = True
                            state = "SEARCHING_STOP"
                            previous = None
                            stable_count = 0
                            moving_count = 0
                            print(
                                f"[TAIL] 후미등 ROI 고정: {active_roi}, "
                                f"{frame_index / fps:.2f}초"
                            )
                elif active_roi is None:
                    active_roi = roi_coordinates(frame, profile.roi)

                if active_roi is not None:
                    current = preprocess(frame, active_roi)

                    if previous is not None:
                        motion_ratio, _, last_mask = detect_motion(
                            previous,
                            current,
                            profile,
                        )

                        if state == "SEARCHING_STOP":
                            if motion_ratio <= profile.stable_ratio:
                                stable_count += 1
                            else:
                                stable_count = 0

                            if stable_count >= stable_required:
                                state = "ARMED"
                                print(
                                    f"[READY] 앞차 정차 확인: "
                                    f"{frame_index / fps:.2f}초"
                                )

                        elif state == "ARMED":
                            if motion_ratio >= profile.moving_ratio:
                                moving_count += 1
                            else:
                                moving_count = 0

                            if moving_count >= moving_required:
                                state = "DEPARTED"
                                alert_time = frame_index / fps
                                print(
                                    f"[ALERT] 앞차가 출발했습니다: "
                                    f"{alert_time:.2f}초"
                                )
                                if display:
                                    # COM 재생기가 음성 재생 중 해제되지 않도록 보관한다.
                                    audio_player = play_departure_voice()

                    previous = current

            if active_roi is not None:
                roi = active_roi
            elif use_taillight_roi:
                roi = roi_coordinates(frame, TAILLIGHT_SEARCH_ROI)
            else:
                roi = roi_coordinates(frame, profile.roi)

            if use_taillight_roi:
                if taillight_roi_locked:
                    taillight_status = "LOCKED (HSV OFF)"
                else:
                    taillight_status = (
                        f"SEARCH {len(taillight_history)}/"
                        f"{TAILLIGHT_CONFIRM_SAMPLES}"
                    )
            else:
                taillight_status = "NOT USED (DAY)"

            draw_status(
                frame,
                roi,
                profile,
                state,
                motion_ratio,
                stable_count,
                moving_count,
                stable_required,
                moving_required,
                cpu_percent,
                gpu_percent,
                taillight_boxes,
                taillight_status,
            )

            # 고FPS 영상에서 화면에 사용하지 않는 중간 프레임은
            # retrieve하지 않고 grab만 하여 디코딩·화면 변환 부담을 줄인다.
            advanced_frames = 1
            for _ in range(playback_step - 1):
                if not capture.grab():
                    break
                advanced_frames += 1

            if display:
                cv2.imshow(WINDOW_TITLE, frame)
                cv2.imshow(MASK_TITLE, last_mask)
                if use_taillight_roi:
                    cv2.imshow(TAILLIGHT_MASK_TITLE, last_taillight_mask)

                if pythoncom is not None:
                    # WMPlayer(win32com) 재생이 실제로 시작·진행되려면 COM 메시지
                    # 펌프가 필요하다. 없으면 play()를 불러도 playState가 계속
                    # "Transitioning"에 멈춰 소리가 안 난다 — 매 프레임 비워준다.
                    pythoncom.PumpWaitingMessages()

                # 영상 처리에 이미 걸린 시간을 제외하고 남은 시간만 기다린다.
                # 특히 60fps 1080p 야간 영상에서 처리시간 + 17ms가
                # 중복되어 재생 속도가 절반으로 느려지는 현상을 방지한다.
                frame_interval_ms = 1000.0 * advanced_frames / fps
                processing_ms = (
                    time.perf_counter() - frame_started
                ) * 1000.0
                delay = max(1, round(frame_interval_ms - processing_ms))
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), 27):
                    break

            frame_index += advanced_frames
    finally:
        capture.release()
        performance.close()
        if display:
            cv2.destroyAllWindows()

    if alert_time is None:
        print("[RESULT] 출발을 검출하지 못했습니다.")
        return 1

    print(f"[RESULT] 출발 검출 성공: {alert_time:.2f}초")
    return 0


def main() -> int:
    args = parse_args()
    video_path = resolve_video_path(args.video)
    return run(video_path, args.mode, display=not args.no_display)


if __name__ == "__main__":
    raise SystemExit(main())
