# 출발 알림 시스템 · Start Alert System

정차 중인 앞차 또는 신호등을 감지해 "지금 출발하세요"를 알리는 OpenCV 기반 시스템.
두 개의 검출 코드가 영상별로 나뉘어 동작한다.

- **영상 1·2 (앞차 있음)** → `mission_a_departure_alert.py`: 비율 기반 ROI +
  `absdiff` 모션으로 앞차 정차→출발을 판정하는 별도 구현(야간은 후미등 HSV 검출로
  차량 ROI를 먼저 찾음). `start_alert.py`가 CLI 진입점에서 이 모듈에 위임한다.
- **영상 3 (앞차 없음)** → `start_alert.py`의 통합 파이프라인: 앞차 ROI(하단)에서
  움직임을 우선 감지하고, 일정 프레임 동안 움직임이 없으면 신호등 ROI를 자동으로
  활성화해 신호 전이로 출발을 판정한다.

## 설치

전역 Python 환경을 건드리지 않도록 프로젝트 전용 가상환경을 사용한다.

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

## 파일 구조

```
프로젝트/
├── start_alert.py                  # 진입점(CLI), 영상 3 통합 파이프라인
├── mission_a_departure_alert.py    # 영상 1·2 전용 앞차 출발 검출
├── requirements.txt
├── tests/
│   ├── test_logic.py         # 순수 로직 단위 테스트 (비디오 불필요)
│   └── test_integration.py   # 실제 영상 3종 기반 정확도 회귀 테스트
└── OpenCV_팀프로젝트_자료/
    ├── 음성 260731_153641.m4a   # "출발 가능!" 알림 음성
    └── 도로영상/
        ├── Day_Car.mp4       # 영상 1 — 낮, 앞차 있음
        ├── Night_Car.mp4     # 영상 2 — 밤, 앞차 있음
        └── Night_Nocar.mp4   # 영상 3 — 밤, 앞차 없음
```

## 실행

```bash
.venv/Scripts/python.exe start_alert.py --video 1   # 낮, 앞차 (mission_a_departure_alert.py에 위임)
.venv/Scripts/python.exe start_alert.py --video 2   # 밤, 앞차 (mission_a_departure_alert.py에 위임)
.venv/Scripts/python.exe start_alert.py --video 3   # 밤, 신호등만 (통합 파이프라인) — 기본 24초부터 시작
.venv/Scripts/python.exe start_alert.py --video 3 --start 0    # 처음(0초)부터 보고 싶을 때
.venv/Scripts/python.exe start_alert.py --video 3 --start 40   # 다른 지점부터 시작하고 싶을 때
```

`--start`(초 단위)는 영상 3에서만 지원하며 **기본값이 24초**다(정차 대기 초반부를
건너뛰기 위함). 재생 시작 지점만 건너뛸 뿐, 화면에 표시되는 프레임 번호나 콘솔 로그의
`[ALERT] frame N`은 항상 영상 처음부터 센 절대 프레임 번호를 유지하므로, 이 문서의
캘리브레이션 수치(예: "출발 가능!"이 frame 2600~2900 사이 발동)와 그대로 비교할 수 있다.

영상 1·2는 `mission_a_departure_alert.py`를 직접 실행해도 된다:
```bash
.venv/Scripts/python.exe mission_a_departure_alert.py --video "OpenCV_팀프로젝트_자료/도로영상/Day_Car.mp4"
```

`q`(또는 Esc) 누르면 종료. 두 스크립트 모두 실행 중 처리 시간을 고려해 대기시간을
동적으로 계산하므로(밤 영상처럼 fps가 높아도) 재생 속도가 실제보다 느려지지 않는다.
`mission_a_departure_alert.py`는 60fps대 영상에서 화면에 안 쓰는 프레임은 디코딩만
건너뛰어(grab-only) 체감 속도를 30fps 수준으로 유지한다.

영상 1·2·3 모두 출발 알림이 뜨면 `OpenCV_팀프로젝트_자료/음성 260731_153641.m4a`를 한 번
재생한다(Windows Media Player COM 사용, `pywin32` 필요, `--no-display`로 실행하면 음성도
재생하지 않는다). WMPlayer ActiveX는 COM 메시지 펌프 없이는 재생 상태가 계속
"Transitioning"에 멈춰 소리가 안 나므로, 두 스크립트 모두 화면을 띄우는 동안 매 프레임
`pythoncom.PumpWaitingMessages()`를 호출해 재생이 실제로 진행되게 한다.

영상 1·2·3 모두 화면에 `CPU: xx%   GPU: xx%`가 표시되며(1초에 한 번 갱신),
`mission_a_departure_alert.py`의 `PerformanceMonitor`를 `start_alert.py`도 그대로
재사용해 세 영상의 표시 기준을 통일했다.

- **CPU**: `psutil.cpu_percent()` — **시스템 전체** CPU 사용률(이 스크립트만이 아니라
  PC 전체).
- **GPU**: `ctypes`로 `nvml.dll`을 직접 호출해 **실제 NVIDIA GPU 사용률**을 조회
  시도한다. 이 환경은 NVIDIA GPU가 없는 Intel 내장 그래픽이라 `nvmlInit_v2()`가
  실패해서 항상 `N/A`로 표시되지만, 실제 NVIDIA GPU가 있는 PC에서 실행하면 진짜
  사용률이 표시된다.
- MEM(메모리)은 표시하지 않는다(영상 1·2 원본 구현 기준에 맞춤).

화면에는 항상 `MOTION ROI`(하늘색)와 `LIGHT ROI`(주황색) 사각형이 표시되며, 현재 파이프라인이
보고 있는 쪽이 굵은 선으로 강조된다. "앞차 출발!"/"출발 가능!" 알림 문구는 실제 발동 시점부터
약 1.5초간 화면에 유지되고, 콘솔에도 `[ALERT] frame {번호}: {문구}`로 한 번만 출력된다.

아래 트랙바 · 통합 파이프라인 · 파라미터 · 디버그 창 섹션은 모두 `start_alert.py`
자체 파이프라인(`main()`) 이야기다. CLI로는 `--video 3`일 때만 이 경로를 타지만,
`main()`/`CONFIG`는 영상 1·2 설정도 그대로 갖고 있고 테스트에서 계속 검증하므로
(`tests/test_integration.py`) 필요하면 `python -c "import start_alert as sa;
sa.main(video_id=1)"`처럼 직접 이 파이프라인으로도 실행해볼 수 있다.

## 임계치 튜닝 트랙바

실행하면 `Threshold Tuning` 창이 함께 뜨고, 아래 5개 핵심 임계치를 슬라이더로 실시간
조정할 수 있다(CONFIG의 초기값에서 시작). 슬라이더로 바꾼 값은 화면에는 즉시 반영되지만
`start_alert.py`의 CONFIG 자체는 바뀌지 않으므로, 원하는 값을 찾으면 직접 CONFIG에
옮겨 적어야 한다.

| 트랙바 | 대응 CONFIG 키 | 범위 |
|---|---|---|
| diff_thresh | `diff_thresh` | 0~100 |
| motion_px_thresh | `motion_px_thresh` | 0~5000 |
| confirm_frames | `confirm_frames` | 1~30 (0은 1로 보정) |
| no_motion_frames | `no_motion_frames` | 1~100 (0은 1로 보정) |
| light_px_thresh | `light_px_thresh` | 0~500 |

## 통합 파이프라인 동작 방식

1. 매 프레임 `roi_motion`(앞차 위치)에서 `absdiff` 기반 모션을 계산한다.
2. 화소수가 `motion_px_thresh`를 넘으면 MOTION 모드 유지, `confirm_frames` 연속 초과 시
   "앞차 출발!" 알림. 단, 이전에 한 번이라도 "정차 확인"(무움직임이 `no_motion_frames`
   연속 지속)된 적이 있어야만 발동한다 — 영상 시작 시 자아차량이 아직 교차로로 주행
   중인 구간에서 오발동하지 않도록 하기 위함이다.
3. `no_motion_frames` 프레임 연속으로 무움직임이면 LIGHT 모드로 전환해 `roi_light`에서
   HSV 신호등 색을 검출한다(이때 "정차 확인"도 함께 세워진다).
4. LIGHT 모드 중에도 `roi_motion`은 계속 확인되며, 움직임이 감지되는 즉시 MOTION 모드로
   복귀한다.
5. LIGHT 모드에서 RED→GREEN 전이가 확인되면 "출발 가능!" 알림.
6. `suppress_motion_after_light: True`로 설정된 영상(영상 3처럼 애초에 앞차가 없는 경우)은
   신호 기반 "출발 가능!"이 한 번 뜬 뒤로는 모션 기반 "앞차 출발!"을 다시 내지 않는다 —
   그 이후의 모션은 앞차가 아니라 자아차량 자신이 출발하며 생기는 화면 흐름이기 때문이다.
   앞차가 실제로 있는 영상(1·2)은 이 옵션이 꺼져 있어 신호 알림과 모션 알림이 서로 다른
   의미로 둘 다 뜬다.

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
| `no_motion_frames` | LIGHT 모드 전환 및 "정차 확인"까지 필요한 연속 무움직임 프레임 수 |
| `light_px_thresh` | 신호등 색 판정 화소 수 임계값 |
| `require_hough` | 신호등 판정에 HoughCircles 원형 검증을 요구할지 여부 |
| `hsv_red1/2`, `hsv_green` | 신호등 HSV 범위 |
| `debug` | 디버그 마스크 창 표시 여부 |
| `suppress_motion_after_light` | 신호 알림 발동 이후 모션 기반 알림을 억제할지(앞차가 없는 영상용) |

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
범위 안에서 발동하는지 회귀 검증한다(수십 초 소요). 현재 34개 테스트 모두 통과.
이 테스트들은 `start_alert.py`의 자체 파이프라인만 검증하며, `mission_a_departure_alert.py`는
`--no-display`로 직접 실행해 눈으로/로그로 확인한다(자동화 테스트 없음).
