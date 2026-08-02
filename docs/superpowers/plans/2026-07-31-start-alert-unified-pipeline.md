# 출발 알림 시스템 통합 파이프라인 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `start_alert.py`를 미션 A/B 분기 구조에서, 영상 3종 모두 동일하게 동작하는 통합
상태 머신(모션 ROI 우선 → 무움직임 지속 시 신호등 ROI로 자동 전환) 파이프라인으로
재작성하고, CPU/메모리 사용량 오버레이를 추가한다.

**Architecture:** 단일 파일 `start_alert.py`에 순수 로직 함수(`detect_motion`,
`detect_light`, `update_mode`, `decide`, `get_usage`)와 OpenCV I/O를 다루는 `main()`을
분리 배치한다. 순수 로직 함수는 numpy 배열만 입출력해 실제 비디오 없이 단위 테스트가
가능하고, `main()`은 `headless`/`max_frames` 옵션을 받아 GUI 없이도 실제 영상 3종에 대해
자동화된 정확도 회귀 테스트를 돌릴 수 있게 한다.

**Tech Stack:** Python 3.11 (프로젝트 전용 `.venv`), OpenCV(`opencv-python`), NumPy,
`psutil`, `pytest`

## Global Constraints

- 전역 Python 환경(anaconda base, pyenv 표준 설치)에는 어떤 패키지도 설치하지 않는다.
  반드시 프로젝트 루트의 `.venv`(`C:\Users\skdla\cv_roi\.venv`, 이미 생성됨: opencv-python,
  numpy, psutil, pytest 설치 완료)를 사용한다. 모든 `python`/`pip` 명령은
  `.venv/Scripts/python.exe`를 통해 실행한다.
- 비디오 경로는 `OpenCV_팀프로젝트_자료/도로영상/{Day_Car,Night_Car,Night_Nocar}.mp4`
  (현재 저장소 기준 상대경로)이다.
- 리사이즈 해상도는 모든 영상에 대해 `(480, 270)`으로 고정한다(원본이 1280×720이든
  1920×1080이든 16:9라 동일 해상도로 귀결됨).
- CONFIG의 ROI·임계값은 `docs/superpowers/specs/2026-07-31-start-alert-unified-pipeline-design.md`
  부록에 정리된 실측 기반 값을 그대로 사용한다(임의로 재추정하지 말 것 — 이미 실제
  영상 프레임에서 contour 기반으로 검증된 값이다).
- 이 프로젝트는 git 저장소가 아니므로 각 태스크의 "커밋" 스텝은 생략한다(대신 각 스텝
  종료 시 관련 파일이 저장되어 있으면 충분).

---

### Task 1: 프로젝트 의존성 고정 및 테스트 디렉터리 준비

**Files:**
- Create: `requirements.txt`
- Modify: (없음, `.venv`는 이미 생성·검증됨)
- Test: (수동 확인)

**Interfaces:**
- Consumes: 없음
- Produces: `.venv/Scripts/python.exe -m pytest`가 동작하는 환경, `requirements.txt`

- [ ] **Step 1: requirements.txt 작성**

```text
opencv-python
numpy
psutil
pytest
```

- [ ] **Step 2: venv에 requirements.txt 기준으로 재설치되는지 확인**

Run (PowerShell 또는 Bash):
```bash
"/c/Users/skdla/cv_roi/.venv/Scripts/python.exe" -m pip install -r requirements.txt
```
Expected: 이미 설치되어 있으므로 `Requirement already satisfied` 메시지들과 함께 종료 코드 0

- [ ] **Step 3: import 스모크 테스트**

Run:
```bash
"/c/Users/skdla/cv_roi/.venv/Scripts/python.exe" -c "import cv2, numpy, psutil, pytest; print('OK')"
```
Expected: `OK` 출력

---

### Task 2: CONFIG 재작성 + `resize_frame`/`preprocess`

**Files:**
- Modify: `start_alert.py` (전체 재작성 시작 — 상단 CONFIG와 전처리 함수부터)
- Test: `tests/test_logic.py` (신규 생성, 이후 태스크에서 계속 추가됨)

**Interfaces:**
- Produces:
  - `RESIZE_TARGET: tuple[int, int]` = `(480, 270)`
  - `CONFIG: dict[int, dict]` (키 1,2,3)
  - `resize_frame(frame: np.ndarray, target: tuple = RESIZE_TARGET) -> np.ndarray`
  - `preprocess(frame: np.ndarray, cfg: dict) -> np.ndarray` (그레이스케일 1채널 반환)

- [ ] **Step 1: `start_alert.py` 상단을 아래 내용으로 전체 교체**

```python
import cv2
import numpy as np
import psutil

# ──────────────────────────────────────────────
# 전역 상수 · CONFIG — 실측(프레임 추출 + contour 검증) 기반값.
# docs/superpowers/specs/2026-07-31-start-alert-unified-pipeline-design.md 부록 참고.
# ──────────────────────────────────────────────
RESIZE_TARGET = (480, 270)  # (width, height) — 480x270 리사이즈 후 좌표 기준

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
        "debug": True,
    },
    3: {  # Night_Nocar — 밤, 앞차 없음 (신호등 검출 전용)
        "video": "OpenCV_팀프로젝트_자료/도로영상/Night_Nocar.mp4",
        "roi_motion": (163, 188, 313, 225),  # 근접 도로, 대시보드(원본 y~920+) 위로 회피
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
```

- [ ] **Step 2: `tests/test_logic.py` 생성, CONFIG 무결성 테스트 작성**

```python
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import start_alert as sa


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
```

- [ ] **Step 3: 테스트 실행 (일부는 이후 태스크 함수가 없어 실패해도 무방 — 이 태스크
  범위인 CONFIG/resize/preprocess 테스트만 확인)**

Run:
```bash
"/c/Users/skdla/cv_roi/.venv/Scripts/python.exe" -m pytest tests/test_logic.py -k "config or resize_frame or preprocess" -v
```
Expected: 5개 테스트 모두 PASS

---

### Task 3: `detect_motion`

**Files:**
- Modify: `start_alert.py` (Task 2 코드 아래에 추가)
- Test: `tests/test_logic.py` (추가)

**Interfaces:**
- Consumes: `preprocess()`가 만든 그레이스케일 배열과 동일한 shape의 두 배열
- Produces: `detect_motion(prev_gray, cur_gray, roi: tuple[int,int,int,int], cfg: dict) -> tuple[int, np.ndarray]`
  (움직인 화소 수, 시각화용 마스크)

- [ ] **Step 1: `start_alert.py`에 함수 추가**

```python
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
```

- [ ] **Step 2: 테스트 추가**

```python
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
```

- [ ] **Step 3: 테스트 실행**

Run:
```bash
"/c/Users/skdla/cv_roi/.venv/Scripts/python.exe" -m pytest tests/test_logic.py -k detect_motion -v
```
Expected: 3개 PASS

---

### Task 4: `detect_light`

**Files:**
- Modify: `start_alert.py`
- Test: `tests/test_logic.py`

**Interfaces:**
- Consumes: 리사이즈된 BGR 프레임 전체(크롭은 함수 내부에서 `cfg["roi_light"]`로 수행)
- Produces: `detect_light(frame: np.ndarray, cfg: dict) -> tuple[str | None, np.ndarray]`
  (`'RED'`/`'GREEN'`/`None`, 시각화용 합성 마스크)

- [ ] **Step 1: `start_alert.py`에 함수 추가**

```python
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
```

- [ ] **Step 2: 테스트 추가**

```python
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
```

- [ ] **Step 3: 테스트 실행**

Run:
```bash
"/c/Users/skdla/cv_roi/.venv/Scripts/python.exe" -m pytest tests/test_logic.py -k detect_light -v
```
Expected: 4개 PASS

---

### Task 5: `get_usage` (CPU/메모리/GPU)

**Files:**
- Modify: `start_alert.py`
- Test: `tests/test_logic.py`

**Interfaces:**
- Produces: `get_usage() -> dict` with keys `cpu` (float, %), `mem_mb` (float), `gpu` (str, 항상 `"N/A"`)
- 모듈 레벨 `_process = psutil.Process()`도 함께 정의(테스트에서 monkeypatch 대상)

- [ ] **Step 1: `start_alert.py`에 추가**

CPU는 시스템 전체가 아니라 **이 프로세스만의** CPU 사용률을 사용한다
(`psutil.Process().cpu_percent()`). 첫 호출은 기준점만 세우고 항상 `0.0`을 반환하는
psutil 특성상, 모듈 로드 시점에 한 번 미리 호출해 소진해둔다.

```python
_process = psutil.Process()
_process.cpu_percent(interval=None)  # 최초 호출은 기준점만 세우므로 0.0 — 미리 소진해둔다


def get_usage():
    """이 프로세스만의 CPU%(멀티코어 활용 시 100% 초과 가능), 메모리(MB), GPU(N/A 고정) 반환."""
    cpu = _process.cpu_percent(interval=None)
    mem_mb = _process.memory_info().rss / (1024 * 1024)
    return {"cpu": cpu, "mem_mb": mem_mb, "gpu": "N/A"}
```

- [ ] **Step 2: 테스트 추가**

```python
def test_get_usage_reports_cpu_mem_and_na_gpu(monkeypatch):
    class FakeMemInfo:
        rss = 100 * 1024 * 1024

    class FakeProcess:
        def cpu_percent(self, interval=None):
            return 42.0

        def memory_info(self):
            return FakeMemInfo()

    monkeypatch.setattr(sa, "_process", FakeProcess())
    usage = sa.get_usage()
    assert usage["cpu"] == 42.0
    assert usage["mem_mb"] == 100.0
    assert usage["gpu"] == "N/A"
```

- [ ] **Step 3: 테스트 실행**

Run:
```bash
"/c/Users/skdla/cv_roi/.venv/Scripts/python.exe" -m pytest tests/test_logic.py -k get_usage -v
```
Expected: 1개 PASS

---

### Task 6: `State` / `update_mode` / `decide`

**Files:**
- Modify: `start_alert.py`
- Test: `tests/test_logic.py`

**Interfaces:**
- Consumes: 없음 (순수 로직, cfg 딕셔너리만 필요)
- Produces:
  - `class State: __init__(self, cfg)` — 속성 `cfg, mode ("MOTION"|"LIGHT"), no_motion_counter, consecutive_motion, prev_light, light`
  - `update_mode(state: State, pixel_count: int) -> None`
  - `decide(state: State, pixel_count: int | None = None, light_color: str | None = None) -> tuple[bool, str | None]`

- [ ] **Step 1: `start_alert.py`에 추가**

**중요 — 정차 확인 게이트:** 실제 영상 3종으로 전체 파이프라인을 시뮬레이션해보면, 영상이
"이미 정차한 상태"에서 시작하지 않고 자아차량이 교차로로 주행해 들어가는 구간을 포함하는
경우가 있다(예: 영상 1의 frame 0~150은 카메라 자체가 움직이는 구간). 이 구간의 모션도
`motion_px_thresh`를 넘기 때문에, 아무 게이트 없이 "N프레임 연속 초과 시 발동"만 있으면
주행 중에도 "앞차 출발!"이 반복 오발동한다(실측: frame 4,8,12,16...에서 계속 발동함을
확인). 미션의 의도는 "정차 → 출발"이므로, **정차가 먼저 확인된 적이 있어야만** 모션 기반
출발 알림을 허용해야 한다. `state.stopped_confirmed`로 이를 추적한다: `no_motion_frames`
연속 무움직임이 확인되는 순간(=LIGHT 모드로 전환하는 바로 그 조건) `stopped_confirmed`를
True로 세우고, 모션 알림이 발동되면 다시 False로 리셋해 다음 정차가 확인되기 전까지는
재발동하지 않게 한다.

```python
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
    반환: (발동 여부, 알림 문구 또는 None)."""
    cfg = state.cfg
    fired = False
    label = None

    if state.mode == "MOTION" and pixel_count is not None:
        if state.stopped_confirmed and pixel_count > cfg["motion_px_thresh"]:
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

    return fired, label
```

- [ ] **Step 2: 테스트 추가**

```python
def _state_test_cfg(**overrides):
    cfg = {
        "motion_px_thresh": 50,
        "confirm_frames": 3,
        "no_motion_frames": 3,
    }
    cfg.update(overrides)
    return cfg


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


def _settle(state, frames=None):
    """무움직임 프레임을 충분히 흘려보내 '정차 확인' 상태로 만드는 테스트 헬퍼."""
    n = frames if frames is not None else state.cfg["no_motion_frames"]
    for _ in range(n):
        sa.update_mode(state, pixel_count=0)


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
```

- [ ] **Step 3: 테스트 실행**

Run:
```bash
"/c/Users/skdla/cv_roi/.venv/Scripts/python.exe" -m pytest tests/test_logic.py -k "update_mode or decide" -v
```
Expected: 8개 PASS

---

### Task 7: `draw_overlay`

**Files:**
- Modify: `start_alert.py`
- Test: `tests/test_logic.py`

**Interfaces:**
- Consumes: `get_usage()`가 반환하는 형태의 dict
- Produces: `draw_overlay(frame: np.ndarray, fired: bool, label: str | None, usage: dict) -> np.ndarray`

- [ ] **Step 1: `start_alert.py`에 추가**

```python
def draw_overlay(frame, fired, label, usage):
    """알림 오버레이(발동 시에만) + CPU/MEM/GPU 텍스트(항상)를 프레임에 그린다."""
    if fired:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, h), (0, 255, 0), 4)
        cv2.putText(frame, label, (10, h // 2), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 0), 2)
        print(f"[ALERT] {label}")

    usage_text = f"CPU: {usage['cpu']:.0f}% | MEM: {usage['mem_mb']:.0f}MB | GPU: {usage['gpu']}"
    cv2.putText(frame, usage_text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return frame
```

- [ ] **Step 2: 테스트 추가**

```python
def test_draw_overlay_changes_frame_and_keeps_shape():
    import numpy as np

    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    usage = {"cpu": 10.0, "mem_mb": 50.0, "gpu": "N/A"}
    out = sa.draw_overlay(frame.copy(), True, "앞차 출발!", usage)
    assert out.shape == frame.shape
    assert not (out == frame).all()


def test_draw_overlay_without_fired_still_draws_usage_text():
    import numpy as np

    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    usage = {"cpu": 5.0, "mem_mb": 30.0, "gpu": "N/A"}
    out = sa.draw_overlay(frame.copy(), False, None, usage)
    assert not (out == frame).all()  # usage 텍스트는 항상 그려짐
```

- [ ] **Step 3: 테스트 실행**

Run:
```bash
"/c/Users/skdla/cv_roi/.venv/Scripts/python.exe" -m pytest tests/test_logic.py -k draw_overlay -v
```
Expected: 2개 PASS

---

### Task 8: `main()` 통합 루프 + 실제 영상 기반 정확도 회귀 테스트

**Files:**
- Modify: `start_alert.py` (파일 마지막에 `main()`과 `if __name__ == "__main__":` 블록 추가)
- Test: `tests/test_integration.py` (신규 생성)

**Interfaces:**
- Consumes: Task 2~7에서 만든 모든 함수
- Produces: `main(video_id: int = 1, headless: bool = False, max_frames: int | None = None) -> list[tuple[int, str]]`
  (발동된 (프레임 인덱스, 알림 문구) 리스트를 반환 — 테스트에서 정확도 검증에 사용)

- [ ] **Step 1: `start_alert.py` 마지막에 추가**

```python
def main(video_id=1, headless=False, max_frames=None):
    """영상을 읽어 통합 파이프라인(모션 ROI 우선 → 무움직임 지속 시 신호등 ROI)을 돌린다.
    headless=True면 GUI 창을 띄우지 않는다(자동화 테스트용).
    반환값: 발동된 (프레임 인덱스, 알림 문구) 리스트."""
    cfg = CONFIG[video_id]
    cap = cv2.VideoCapture(cfg["video"])
    state = State(cfg)
    fired_events = []

    ret, frame = cap.read()
    if not ret:
        print("영상 로드 실패")
        return fired_events
    frame = resize_frame(frame)
    prev_gray = preprocess(frame, cfg)

    delay_ms = max(1, int(1000 / (cap.get(cv2.CAP_PROP_FPS) or 30)))
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if max_frames and frame_idx > max_frames:
            break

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

        usage = get_usage()
        frame = draw_overlay(frame, fired, label, usage)

        if not headless:
            if cfg.get("debug", False):
                cv2.imshow("[DEBUG] 현재 모드 마스크", debug_mask)
            cv2.imshow("Start Alert System", frame)
            if cv2.waitKey(delay_ms) & 0xFF == ord('q'):
                break

        prev_gray = cur_gray

    cap.release()
    if not headless:
        cv2.destroyAllWindows()
    return fired_events


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="출발 알림 시스템 (통합 파이프라인)")
    parser.add_argument(
        "--video", type=int, default=1, choices=[1, 2, 3],
        help="영상 번호: 1=낮/앞차, 2=밤/앞차, 3=밤/신호등",
    )
    args = parser.parse_args()
    main(video_id=args.video)
```

- [ ] **Step 2: `tests/test_integration.py` 작성 (실제 영상으로 정확도 회귀 검증)**

```python
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import start_alert as sa


def test_main_runs_headless_without_crashing_on_all_videos():
    for video_id in (1, 2, 3):
        events = sa.main(video_id=video_id, headless=True, max_frames=60)
        assert isinstance(events, list)


def _events_with_label(events, label):
    return [e for e in events if e[1] == label]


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
```

- [ ] **Step 3: 전체 테스트 스위트 실행 (단위 + 통합)**

Run:
```bash
"/c/Users/skdla/cv_roi/.venv/Scripts/python.exe" -m pytest tests/ -v
```
Expected: 모든 테스트 PASS (통합 테스트는 실제 영상 전체를 읽으므로 수십 초 정도 걸릴 수
있음). `test_day_car_does_not_fire_during_initial_driving_segment`,
`test_day_car_fires_motion_alert_near_departure_frame_range`,
`test_night_car_fires_light_alert_near_transition_frame_range`,
`test_night_nocar_fires_light_alert_near_transition_frame_range`가 모두 통과하면 통합
파이프라인이 실제 3개 영상에서 설계 의도대로(정차 확인 → 모션 우선 감지 → 신호등 폴백)
동작함이 자동으로 검증된 것이다.

- [ ] **Step 4: 실패 시 대응**

만약 프레임 범위 assert가 실패하면, 원인은 대개 (a) 리사이즈/ROI 좌표가 실제와 미묘하게
어긋났거나 (b) confirm_frames/no_motion_frames 타이밍이 예상과 다른 경우다. 이 경우
`tests/test_integration.py`에 임시로 `print(events)`를 추가해 실제 발동 프레임을 확인하고,
Task 2의 CONFIG 값 또는 이 스텝의 assert 범위를 실측값에 맞게 조정한다. 절대 assert
범위를 무의미하게 넓혀 테스트를 통과시키지 말 것 — 범위가 너무 넓으면 회귀를 못 잡는다.

---

### Task 9: README 업데이트

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: 없음
- Produces: 없음 (문서만)

- [ ] **Step 1: `README.md` 전체를 아래 내용으로 교체**

```markdown
# 출발 알림 시스템 · Start Alert System

정차 중인 앞차 또는 신호등을 감지해 "지금 출발하세요"를 알리는 OpenCV 기반 시스템.
모든 영상에서 동일한 통합 파이프라인이 동작한다: 앞차 ROI(하단)에서 움직임을 우선
감지하고, 일정 프레임 동안 움직임이 없으면 신호등 ROI를 자동으로 활성화해 신호 전이로
출발을 판정한다.

## 설치

전역 Python 환경을 건드리지 않도록 프로젝트 전용 가상환경을 사용한다.

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

## 파일 구조

```
프로젝트/
├── start_alert.py
├── requirements.txt
├── tests/
│   ├── test_logic.py         # 순수 로직 단위 테스트 (비디오 불필요)
│   └── test_integration.py   # 실제 영상 3종 기반 정확도 회귀 테스트
└── OpenCV_팀프로젝트_자료/
    └── 도로영상/
        ├── Day_Car.mp4       # 영상 1 — 낮, 앞차 있음
        ├── Night_Car.mp4     # 영상 2 — 밤, 앞차 있음
        └── Night_Nocar.mp4   # 영상 3 — 밤, 앞차 없음
```

## 실행

```bash
.venv/Scripts/python.exe start_alert.py --video 1   # 낮, 앞차
.venv/Scripts/python.exe start_alert.py --video 2   # 밤, 앞차
.venv/Scripts/python.exe start_alert.py --video 3   # 밤, 신호등만
```

`q` 누르면 종료. 실행 중 화면 좌상단에 `CPU: xx% | MEM: xxxMB | GPU: N/A`가 항상
표시된다(이 환경은 NVIDIA GPU가 없어 GPU 사용량은 측정 불가 — 항상 N/A로 고정).

## 통합 파이프라인 동작 방식

1. 매 프레임 `roi_motion`(앞차 위치)에서 `absdiff` 기반 모션을 계산한다.
2. 화소수가 `motion_px_thresh`를 넘으면 MOTION 모드 유지, `confirm_frames` 연속 초과 시
   "앞차 출발!" 알림.
3. `no_motion_frames` 프레임 연속으로 무움직임이면 LIGHT 모드로 전환해 `roi_light`에서
   HSV 신호등 색을 검출한다.
4. LIGHT 모드 중에도 `roi_motion`은 계속 확인되며, 움직임이 감지되는 즉시 MOTION 모드로
   복귀한다.
5. LIGHT 모드에서 RED→GREEN 전이가 확인되면 "출발 가능!" 알림.

## 파라미터 튜닝

`start_alert.py` 상단 `CONFIG` 딕셔너리에서 영상별로 수정한다. 값들은 실제 영상 프레임을
추출해 `absdiff`/HSV 픽셀수 시계열로 캘리브레이션한 결과이며, 근거는
`docs/superpowers/specs/2026-07-31-start-alert-unified-pipeline-design.md` 부록 참고.

| 키 | 설명 |
|----|------|
| `roi_motion` | 앞차 감지 ROI (리사이즈 480x270 기준 x1,y1,x2,y2) |
| `roi_light` | 신호등 ROI |
| `diff_thresh` | 차영상 이진화 임계값 |
| `motion_px_thresh` | MOTION 모드 판정/출발 판정 화소 수 임계값 |
| `confirm_frames` | 출발 확정까지 필요한 연속 프레임 수 |
| `no_motion_frames` | LIGHT 모드로 전환하기까지 필요한 연속 무움직임 프레임 수 |
| `light_px_thresh` | 신호등 색 판정 화소 수 임계값 |
| `require_hough` | 신호등 판정에 HoughCircles 원형 검증을 요구할지 여부 |
| `hsv_red1/2`, `hsv_green` | 신호등 HSV 범위 |
| `debug` | 디버그 마스크 창 표시 여부 |

## 디버그 창

`debug: True`(기본값)면 현재 모드(MOTION/LIGHT)에 해당하는 마스크를 보여주는 창
(`[DEBUG] 현재 모드 마스크`) 하나가 함께 뜬다. 끄려면 CONFIG에서 해당 영상의
`debug`를 `False`로 바꾼다.

## 테스트

```bash
.venv/Scripts/python.exe -m pytest tests/ -v
```

`tests/test_logic.py`는 비디오 파일 없이 순수 로직만 검증하고,
`tests/test_integration.py`는 실제 영상 3종을 끝까지 읽어 출발 알림이 실측 캘리브레이션
범위 안에서 발동하는지 회귀 검증한다(수십 초 소요).
```

- [ ] **Step 2: 문서 내 경로·명령어가 실제 파일 구조와 일치하는지 확인**

Run:
```bash
"/c/Users/skdla/cv_roi/.venv/Scripts/python.exe" -c "import os; assert os.path.isfile('requirements.txt'); assert os.path.isdir('tests'); print('OK')"
```
Expected: `OK`

---

### Task 10: 수동 GUI 시연 검증 (사람이 직접 수행)

**Files:** 없음 (실행만)

**Interfaces:** 없음

이 태스크는 자동화할 수 없다 — `cv2.imshow`/`waitKey` GUI 루프는 에이전트의 Bash 도구가
상호작용할 수 없으므로, 실제 데스크톱 세션에서 사람이 직접 실행해 눈으로 확인해야 한다.

- [ ] **Step 1: 영상 1 실행 및 확인**

```bash
.venv/Scripts/python.exe start_alert.py --video 1
```
확인: 좌상단에 CPU/MEM/GPU 텍스트가 매 프레임 갱신되는지, 앞차가 출발하는 순간
"앞차 출발!" 녹색 테두리 알림이 뜨는지, `[DEBUG]` 창에 모션 마스크가 보이는지.

- [ ] **Step 2: 영상 2 실행 및 확인**

```bash
.venv/Scripts/python.exe start_alert.py --video 2
```
확인: 신호가 초록으로 바뀌는 순간 "출발 가능!" 알림이 뜨는지 (이 영상은 실제 앞차 출발
모션이 거의 녹화되지 않아 신호 전이 알림이 주로 뜬다 — 정상 동작).

- [ ] **Step 3: 영상 3 실행 및 확인**

```bash
.venv/Scripts/python.exe start_alert.py --video 3
```
확인: 처음부터 LIGHT 모드로 전환되어 신호등을 추적하는지, 신호가 초록으로 바뀔 때
"출발 가능!" 알림이 뜨는지.

- [ ] **Step 4: 발표/제출용 캡처**

각 영상에서 알림이 뜨는 순간을 스크린샷 또는 화면 녹화로 저장해 발표 자료에 사용한다.

---

## 구현 후 변경 이력 (사용자 실사용 피드백 반영)

이 플랜대로 구현·검증(29개 테스트 통과)까지 마친 뒤, 실제 실행해본 사용자 피드백으로 아래
항목들이 추가/수정됐다. Task 2~8의 코드 블록은 최초 설계 시점 스냅샷이므로, 아래 변경사항과
`start_alert.py` 실제 코드가 최종 소스오브트루스다.

1. **ROI 시각화 추가 (`draw_rois`)**: 메인 화면에 ROI가 안 보인다는 피드백에 따라, 신규
   함수 `draw_rois(frame, cfg, mode)`를 추가해 매 프레임 `roi_motion`(하늘색)과
   `roi_light`(주황색) 사각형을 그린다. 현재 활성 모드의 ROI는 굵게 표시. `main()`에서
   `draw_overlay()` 호출 직전에 `draw_rois()`를 호출한다.

2. **CPU 사용량 기준을 시스템 전체 → 이 프로세스 전용으로 변경**: `get_usage()`가
   `psutil.cpu_percent()`(시스템 전체) 대신 `psutil.Process().cpu_percent()`(이
   프로세스만)를 사용하도록 변경. 모듈 로드 시 `_process.cpu_percent(interval=None)`을
   한 번 미리 호출해 첫 호출이 0.0을 반환하는 psutil 특성을 소진해둔다. MEM과 측정
   대상이 일관되도록 맞춘 것.

3. **알림 문구 화면 유지 시간 추가**: 기존에는 `decide()`가 `fired=True`를 반환하는
   "그 프레임 한 장"에만 알림 텍스트가 그려져, 실제 재생 시 한 프레임(수십 ms)만
   반짝이고 사라져 사람 눈에 거의 안 보였다. `main()`에 `alert_label`/`alert_remaining`
   상태를 추가해, 알림이 발동하면 약 1.5초(`alert_hold_frames = int(fps * 1.5)`) 동안
   화면에 문구를 유지한다. `fired_events`(정확도 회귀 테스트용 반환값)는 여전히 실제
   발동 프레임만 기록하며, 유지 표시와는 분리되어 있다. 콘솔 로그(`print`)도
   `draw_overlay` 내부가 아니라 `main()`의 `if fired:` 블록으로 옮겨, 유지되는 매 프레임마다
   중복 출력되지 않고 실제 발동 시점에 한 번만 `[ALERT] frame {frame_idx}: {label}`이
   출력되게 했다.

4. **영상 3(Night_Nocar) `roi_motion` 재조정**: 실사용 중 영상 3에서 앞차 감지 ROI가
   자기 차량 대시보드/보닛과 겹쳐 오탐한다는 피드백. 원본 해상도(1920×1080) 프레임에
   grid를 그려 실측한 결과 대시보드가 y≈920부터 시작함을 확인. 기존
   `(175,205,300,268)`(원본 환산 y 820~1072, 아래쪽이 대시보드와 겹침) →
   `(163,188,313,225)`(원본 환산 y 750~900, 대시보드보다 확실히 위)로 이동. 재보정 후
   전체 영상 정차 구간 오탐 0건 확인.

5.5. **신호 알림 이후 모션 알림 억제 옵션 (`suppress_motion_after_light`)**: 영상 3에서
   신호 기반 "출발 가능!" 발동 후, 자아차량 자신이 출발하며 생기는 화면 흐름이
   `roi_motion`에 잡혀 "앞차 출발!"이 중복으로 뜨는 문제 피드백. `State`에 `departed`
   플래그를 추가해 LIGHT 모드에서 RED→GREEN이 발동되면 `True`로 세우고, `decide()`의
   MOTION 분기에서 `cfg.get("suppress_motion_after_light", False) and state.departed`이면
   모션 카운트 자체를 누적하지 않도록 막는다. 앞차가 실제로 존재하는 영상 1·2는 이
   옵션을 `False`로 둬서 신호 알림과 모션 알림이 각각 다른 의미(신호 전이 vs 실제
   앞차 움직임)로 둘 다 뜨는 기존 동작을 유지한다. 영상 3만 `True`.

6. **영상 1·2를 별도 스크립트(`mission_a_departure_alert.py`)로 위임**: 사용자가 직접
   작성/보유하고 있던 비율 기반 ROI + `absdiff` 모션 검출 스크립트(야간은 후미등 HSV
   페어 검출로 차량 ROI를 먼저 찾는 `SEARCHING_TAILLIGHTS → SEARCHING_STOP → ARMED →
   DEPARTED` 상태 머신)를 그대로 `mission_a_departure_alert.py`로 저장했다. 원본의
   m4a 음성 재생 코드(`play_departure_voice`, win32com)는 제거했다 — 음성은
   "출발 가능!"(신호 전이)에만 재생하기로 했고 이 스크립트는 그 문구를 내지 않기
   때문이다. `start_alert.py`에 `run_cli(video_id)`를 추가해 CLI에서 `--video 1`/`2`는
   `mission_a_departure_alert.resolve_video_path()` + `run()`으로 위임하고, `--video 3`만
   `start_alert.py`의 `main()`(이 플랜의 통합 파이프라인)을 사용하도록 분기했다.
   `start_alert.py`의 `CONFIG`/`main()` 자체는 영상 1·2 설정을 그대로 유지하고 있고
   `tests/test_integration.py`가 계속 그 경로를 검증하므로, 필요하면 여전히 우리
   통합 파이프라인으로도 영상 1·2를 돌려볼 수 있다(다만 CLI 기본 경로는 아님).

7. **"출발 가능!" 전용 음성 알림**: `play_alert_voice(path=VOICE_PATH)`를 추가해
   Windows Media Player COM(`pywin32`, `requirements.txt`에 추가)으로
   `OpenCV_팀프로젝트_자료/음성 260731_153641.m4a`를 재생한다. `main()`의 `if fired:`
   블록에서 `label == "출발 가능!"`이고 `headless`가 아닐 때만 호출하며, 재생 중 COM
   객체가 GC되지 않도록 반환값을 `audio_player` 지역 변수에 계속 들고 있는다.

   **버그 수정**: 처음 구현에서는 `player.controls.play()`를 호출해도 실제로 소리가
   안 났다. 원인은 WMPlayer ActiveX 재생이 COM 메시지 펌프 없이는 `playState`가
   9(Transitioning)에서 멈춰버리기 때문 — `cv2.waitKey()`는 이 메시지를 처리해주지
   않는다. `main()` 루프에 `pythoncom.PumpWaitingMessages()`를 매 프레임(비헤드리스
   모드에서만) 호출하도록 추가해 해결. 영상 3의 실제 알림 발동 프레임으로 seek해
   `playState`가 9 → 3(Playing) → 1(Stopped, 재생 완료)로 정상 전이하는 것을 직접
   확인했다.

8. **처리 지연을 고려한 재생 속도 보정**: 기존에는 `cv2.waitKey(delay_ms)`의
   `delay_ms`를 fps에서만 고정 계산해, 프레임 처리 시간이 대기시간에 더해지면서
   fps가 높은 야간 영상에서 체감 재생 속도가 실제보다 느려지는 문제가 있었다.
   매 루프 시작 시각(`time.perf_counter()`)을 기록해 처리에 걸린 시간을 실측하고,
   `delay = max(1, round(frame_interval_ms - processing_ms))`로 대기시간에서 그만큼
   빼도록 수정했다. 프레임별 검출 자체는 여전히 매 프레임 수행하므로(캘리브레이션된
   프레임 인덱스 기반 테스트를 깨지 않기 위해) 프레임을 건너뛰지는 않는다 —
   `mission_a_departure_alert.py`처럼 별도 스크립트가 아닌 경우 프레임 스킵으로
   체감 속도를 낮추는 방식은 이번 변경 범위에서 제외했다.

9. **음성 알림 범위를 영상 1·2·3 전체로 확장**: 처음엔 "출발 가능!"(영상 3)에만 음성을
   재생하기로 했으나, 사용자가 영상 1·2("앞차가 출발했습니다")에도 같은 음성이 필요하다고
   확인해 `mission_a_departure_alert.py`에도 `play_departure_voice()`를 추가했다.
   `DEPARTED` 상태 진입 시(`display=True`일 때만) 호출하며, `start_alert.py`와 동일하게
   `pythoncom.PumpWaitingMessages()`를 `if display:` 루프에서 매 프레임 호출해 재생이
   실제로 진행되게 한다. `play_departure_voice()`를 단독으로 호출해 `playState`가
   9(Transitioning) → 3(Playing)로 전이하는 것을 직접 확인했다.

10. **영상 3 재생 시작 시각 지정 (`--start`)**: `main()`에 `start_seconds` 파라미터를
    추가해 `cap.set(cv2.CAP_PROP_POS_MSEC, ...)`로 원하는 지점부터 재생을 시작할 수
    있게 했다. `frame_idx`는 시크 여부와 무관하게 항상 영상 절대 프레임 번호를
    유지하도록 시크 직후 `cap.get(cv2.CAP_PROP_POS_FRAMES)`로 초기화한다 —
    캘리브레이션 문서의 프레임 번호(예: "출발 가능!" ≈ frame 2600~2900)와 그대로
    비교 가능하게 하기 위함. CLI에 `--start`(초) 플래그를 추가했고 현재 영상 3에서만
    지원한다. `start_seconds=45.0`으로 시크해도 같은 신호 전이 알림이 같은 절대
    프레임 범위에서 뜨는지 통합 테스트로 검증했다. 이후 사용자 요청으로 CLI
    `--start` 기본값을 0 → 24초로 변경했다(정차 대기 초반부를 매번 건너뛰기 위함).
    `--start 0`을 명시하면 처음부터 볼 수 있다. `main(start_seconds=...)` 자체의
    기본값은 여전히 0.0으로 두어, 테스트가 직접 `sa.main(...)`을 호출할 때는
    영향받지 않는다(CLI(`__main__`) 레벨에서만 24초 기본값을 적용).

11. **CPU/GPU 표시 기준을 영상 1·2·3 전체에서 통일**: 사용자가 실사용 중 영상 1·2와
    영상 3의 CPU/GPU 계산 기준이 서로 다르다는 것을 발견했다 — 영상 1·2
    (`mission_a_departure_alert.py`의 `PerformanceMonitor`)는 시스템 전체 CPU +
    NVML 실제 GPU 조회 시도, 영상 3(`start_alert.py`의 `get_usage()`)는 이
    프로세스만의 CPU + MEM + GPU 문자열 고정("N/A")이었다. 영상 1·2 기준으로
    통일하기로 하고, `start_alert.py`가 `mission_a_departure_alert.PerformanceMonitor`를
    직접 import해서 재사용하도록 바꿨다: `_performance_monitor = PerformanceMonitor()`,
    `get_usage()`는 `{"cpu": ..., "gpu": ...}`만 반환(MEM 필드 제거). `draw_overlay()`는
    `cpu`/`gpu`가 `None`일 수 있음을 감안해 `"N/A"`로 표시하도록 수정. `_process`
    기반 옛 구현과 관련 테스트(`test_get_usage_reports_cpu_mem_and_na_gpu`,
    `usage["mem_mb"]` 참조)는 `PerformanceMonitor`를 monkeypatch하는 새 테스트로
    교체했다.

5. **임계치 튜닝 트랙바 추가 (PDF 선택 항목 10)**: `create_trackbars(cfg)` /
   `read_trackbars(cfg)`를 추가해, `headless=False`로 실행할 때 `Threshold Tuning`
   창에 `diff_thresh`, `motion_px_thresh`, `confirm_frames`, `no_motion_frames`,
   `light_px_thresh` 5개 슬라이더가 뜬다. `main()`은 매 프레임 `read_trackbars(cfg)`로
   같은 `cfg` dict 객체를 in-place 갱신하므로 `state.cfg`(같은 참조)에도 즉시 반영된다.
   전역 `CONFIG`를 직접 건드리지 않도록 `main()` 진입 시 `cfg = dict(CONFIG[video_id])`로
   얕은 복사를 사용하도록 함께 변경했다. `confirm_frames`/`no_motion_frames`는 0이면
   의미가 없어(0이면 즉시/매프레임 발동) 최소 1로 clamp한다. `read_trackbars`는
   `cv2.getTrackbarPos`를 monkeypatch해 GUI 없이 단위 테스트 가능하다.
