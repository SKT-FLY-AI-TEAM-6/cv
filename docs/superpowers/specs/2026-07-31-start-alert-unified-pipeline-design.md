# 출발 알림 시스템 · 통합 파이프라인 설계

날짜: 2026-07-31
상태: 승인됨 (구현 대기)

## 배경

`OpenCV_미니팀프로젝트_출발알림_과제.pdf`에 따라 정차 중인 차량에게 "지금 출발하세요"를 알리는
시스템을 만든다. 초안 `start_alert.py`는 `--video {1,2,3}` 인자로 미션 A(1,2)/미션 B(3)를
분기 실행하는 구조였다. 이번 설계는 다음 요구사항을 반영해 구조를 재설계한다.

1. 화면에 CPU/GPU 사용량 표시
2. 교재(PDF)에서 다룬 함수 6개 이상 활용 (이미 충족, 유지)
3. 최대한 가볍게 동작 (프레임 리사이즈, 디버그 창 최소화)
4. 인식 정확도 우선
5. 영상 3종 모두 하나의 통합 파이프라인으로 동작: 앞차 ROI(하단) 우선 감지, 일정 프레임
   동안 움직임이 없으면 신호등 ROI를 활성화해 신호 감지로 전환

## 목표 / 비목표

**목표**
- 영상 1·2·3을 동일한 메인 루프·상태 머신으로 처리 (미션 A/B 분기 제거)
- 낮/밤 조도차에 안정적으로 동작 (영상별 CONFIG 파라미터 분리 유지)
- CPU/메모리 사용량을 실시간 오버레이로 표시, GPU는 측정 불가 환경이므로 "N/A" 고정 표시
- 처리 경량화: 리사이즈 적용, 디버그 창을 1개로 축소

**비목표**
- YOLO 등 딥러닝 기반 검출 (요구사항 밖, 배운 OpenCV 함수만 사용)
- Optical Flow 기반 주변 차량 안전 확인 (PDF의 선택 항목, 이번 스코프에서는 제외 — 필요 시 후속 확장)
- 실제 NVIDIA GPU 사용량 측정 (하드웨어가 Intel 내장 GPU라 표준 라이브러리로 측정 불가)

## 아키텍처

### 모드 전환 상태 머신

```
MOTION 모드 (기본, 항상 최우선으로 시도)
  └─ roi_motion에서 detect_motion() 실행
      ├─ 화소수 > motion_px_thresh → no_motion_counter = 0, MOTION 모드 유지
      │      └─ N프레임(confirm_frames) 연속 초과 시 "앞차 출발!" 알림 발동
      └─ 화소수 <= motion_px_thresh → no_motion_counter += 1
             └─ no_motion_counter >= no_motion_frames 이면 → LIGHT 모드로 전환

LIGHT 모드
  └─ roi_light에서 detect_light() 실행 (HSV + HoughCircles)
      ├─ RED → GREEN 전이 감지 시 "출발 가능!" 알림 발동
      └─ 매 프레임 roi_motion도 계속 확인 → 화소수 > motion_px_thresh 감지되는 즉시 MOTION 모드로 복귀
```

- 영상 1·2(앞차 있음): 앞차가 정차해 있는 동안 MOTION 모드에 머물다가, 출발 시 화소수 급증 →
  N프레임 연속 조건으로 알림
- 영상 3(앞차 없음): 시작 직후 no_motion_frames 누적 → LIGHT 모드 전환 → 신호 전이로 알림
- `video_id`는 이제 "어떤 영상·CONFIG를 로드할지"만 결정하고, 미션 분기 로직 자체는 제거

### 함수 구성 (교재 함수 매핑)

| 함수 | 교재 함수 | 역할 |
|---|---|---|
| `preprocess(frame, cfg)` | `cvtColor`, `GaussianBlur`, `normalize` | 그레이 변환 + 블러 + 야간 밝기 보정 |
| `detect_motion(prev, cur, roi, cfg)` | `absdiff`, `threshold`, `morphologyEx`, `dilate` | ROI 내 움직인 화소 수 반환 |
| `detect_light(frame, cfg)` | `cvtColor(HSV)`, `inRange`, `bitwise_or`, `HoughCircles` | 신호등 색('RED'/'GREEN'/None) 판정 |
| `get_usage()` | `psutil.cpu_percent`, `psutil.Process().memory_info` | CPU%, 메모리 사용량 (GPU는 N/A 고정) |
| `update_mode(state, pixel_count, cfg)` | (신규, 순수 로직) | MOTION/LIGHT 모드 전환 판정 |
| `decide(state, ...)` | (신규, 순수 로직) | 알림 발동 여부 판정 |
| `draw_overlay(frame, fired, label, usage)` | `rectangle`, `putText` | 알림 + 사용량 텍스트 오버레이 |

교재 함수 사용 개수는 `cvtColor, GaussianBlur, normalize, absdiff, threshold, morphologyEx,
dilate, inRange, bitwise_or, HoughCircles, rectangle, putText` 등으로 요구사항(3개 범주 이상,
6개 함수 이상)을 충분히 충족한다.

### CONFIG 변경

- 비디오 경로 버그 수정: `"도로영상/..."` → `"OpenCV_팀프로젝트_자료/도로영상/..."`
- `resize_width` 추가 (예: 480px로 축소, 비율 유지) — 연산량과 디버그 창 렌더링 부담을 함께 줄임
- `no_motion_frames` 추가 (예: 30프레임 ≈ 1초) — 이 이상 무움직임이 지속되면 LIGHT 모드로 전환
- 기존 `roi_motion`, `roi_light`, `diff_thresh`, `motion_px_thresh`, `confirm_frames`,
  `hsv_red1/2`, `hsv_green`은 영상별 값 유지 (리사이즈 비율에 맞춰 ROI 좌표 재계산 필요)

### State 클래스

```python
class State:
    mode: str            # "MOTION" | "LIGHT"
    no_motion_counter: int
    consecutive_motion: int
    prev_light: str | None
    light: str | None
```

### 사용량 오버레이

- `psutil.cpu_percent(interval=None)`: 논블로킹 호출로 매 프레임 최신 값 조회 (블로킹 방지로 경량 유지)
- `psutil.Process().memory_info().rss`: 현재 프로세스 메모리 사용량(MB)
- GPU: NVIDIA 전용 라이브러리(`pynvml`, `GPUtil`, `nvidia-smi`)가 이 환경(Intel Iris Xe 내장
  그래픽)에서 동작하지 않으므로 `"GPU: N/A"` 고정 문자열로 표시
- 프레임 좌상단에 `"CPU: {cpu}% | MEM: {mem}MB | GPU: N/A"` 형식으로 오버레이

### 디버그 창

- 기존 3개(`[R2] 차영상 마스크`, `[R3] 신호등 마스크 RED`, `[R3] 신호등 마스크 GREEN`) →
  1개(`[DEBUG] 현재 모드 마스크`)로 축소
- 현재 `state.mode`에 따라 motion mask 또는 (RED/GREEN 합성) light mask 중 하나만 표시
- `CONFIG`에 `debug: True/False` 플래그 추가, `False`면 디버그 창 자체를 띄우지 않음 (경량화)

## 오류 처리

- 영상 로드 실패 시 기존과 동일하게 에러 메시지 출력 후 종료
- `psutil` 미설치 환경 대비: 이미 설치 확인됨, 별도 예외 처리 불필요 (import 실패 시 프로그램
  시작 자체가 안 되므로 README에 의존성 명시)

## 검증 방법

- 영상 1·2·3 각각 실행하여 알림이 올바른 타이밍에 1회만 발동하는지 육안 확인
- 영상 1·2에서 앞차 출발 시 알림, 영상 3에서 LIGHT 모드 전환 및 신호 전이 알림 확인
- CPU/MEM 오버레이 값이 매 프레임 갱신되는지 확인, GPU는 N/A 고정 확인
- 리사이즈 적용 후에도 ROI 좌표가 화면 밖으로 벗어나지 않는지 확인

## 부록: 실측 기반 CONFIG 값 (실제 영상으로 캘리브레이션 완료)

브레인스토밍 단계에서 실제 3개 영상의 프레임을 추출해 픽셀 단위로 확인한 결과, 초안
`start_alert.py`의 CONFIG 값들이 실제 화면 속 차량·신호등 위치와 전혀 맞지 않았고,
`hsv_green` 범위(Hue 35~85)는 실제 신호등 초록불 색상(Hue 89~94, 카메라 렌더링상
청록색에 가까움)을 전혀 잡지 못하는 버그였다. 아래는 `absdiff` 픽셀수 시계열과 실제
HSV 샘플링으로 검증한 값이다. 모든 영상은 리사이즈 480×270 기준 좌표.

**공통**
- `resize_target = (480, 270)` — 원본이 1280×720(day)이든 1920×1080(night)이든 16:9라서
  동일한 리사이즈 해상도로 귀결됨
- `hsv_red1 = ((0,80,80),(10,255,255))`, `hsv_red2 = ((170,80,80),(179,255,255))` — 기존값 유지, 실측 샘플(H=0~3, H=176~177)과 일치 확인
- `hsv_green = ((75,80,80),(100,255,255))` — **버그 수정**, 실측 샘플(H=89~94) 기준

**영상 1 (Day_Car, 24fps)**
- `roi_motion = (131,143,338,225)` — 정차한 앞차(SUV) 위치 (frame 30/300/600에서 확인)
- `roi_light = (210,10,370,55)` — 상단 신호등 클러스터. contour 기반 blob 탐지로 재확인한 값
  (처음 육안으로 어림잡은 좌표는 실제로 차량 브레이크램프 위치였고, 실제 신호등은 그보다
  더 작고 높은 위치에 있었음 — 반드시 프레임을 직접 추출해 contour로 검증할 것)
- `diff_thresh=15`, `motion_px_thresh=300`, `confirm_frames=4`, `no_motion_frames=20`
- `light_px_thresh=25`, `require_hough=False` — 이 영상은 신호등 크기가 리사이즈 후
  약 9×8px로 매우 작아 기본 임계값(80)/Hough 원 검증을 통과하지 못함. 영상 1의 주 검출
  수단은 모션이고 신호등 검출은 보조 수단이므로 완화된 값 사용
- 실측: 정차 구간(frame 150~300) 임계값 300 초과 연속 프레임 최대 1개(노이즈), 출발 구간
  (frame ~700~750)은 최대 47개 연속 초과 → 오탐 없이 명확히 구분됨

**영상 2 (Night_Car, ~60fps)**
- `roi_motion = (190,93,310,205)` — 정차한 앞차(SUV 후미) 위치, frame 30~1500까지 거의
  고정
- `roi_light = (200,28,295,93)`
- `diff_thresh=10`, `motion_px_thresh=300`, `confirm_frames=6`, `no_motion_frames=15`
- `light_px_thresh=80`, `require_hough=True` — 신호등 blob이 충분히 커서(반경 5px 이상)
  Hough 원 검증(param2=15)이 안정적으로 통과함
- `no_motion_frames`를 짧게(15, 약 0.25초) 잡은 이유: 이 영상은 렌즈 플레어·제동등 소등
  등으로 단일 프레임 모션 스파이크(threshold 300 초과)가 간헐적으로 발생하는데, 이때마다
  MOTION 모드로 즉시 튕겨나갔다가 LIGHT 모드로 복귀하는 데 걸리는 지연이
  `no_motion_frames`다. 45처럼 크게 잡으면 신호 전이 시점 직전에 스파이크가 겹칠 경우
  RED→GREEN 감지가 최대 45프레임(~0.75초)까지 밀릴 수 있어, 실측 스파이크 간격을 고려해
  15로 줄임
- 실측: 이 영상은 실제로는 신호가 RED→GREEN으로 바뀌는 순간(frame ~1530)까지만 촬영되고
  앞차의 실제 출발 움직임은 녹화분에 거의 없음(전 구간 임계값 300 연속 초과 최대 3프레임,
  전부 렌즈 플레어/제동등 소등 잡음). → 통합 파이프라인의 LIGHT 모드 폴백이 이 영상에서
  실질적인 검출 수단이 되며, RED→GREEN 전이 시점(red_px가 ~3000에서 0으로 급락하는
  시점)과 정확히 일치해 신뢰도 높음

**영상 3 (Night_Nocar, ~56fps)**
- `roi_motion = (163,188,313,225)` — 카메라 바로 앞 근접 도로 스트립. 두 차례 수정을
  거쳤다: ① 처음 넓게 잡았을 때는 건너편을 지나가는 횡단 차량까지 걸려 오탐 발생 →
  근접 영역으로 좁힘. ② 좁힌 영역의 아래쪽 경계(y=268, 원본 환산 y≈1072)가 자기 차량
  대시보드/보닛 영역(원본 기준 y≈920부터 시작, grid 오버레이로 실측 확인)과 겹쳐 대시보드
  흔들림·반사가 모션으로 오탐 → y 범위를 원본 기준 750~900(대시보드 시작보다 확실히
  위)으로 다시 좁힘. 재보정 후 전체 영상에서 정차 구간 오탐 0건 확인(이전에는 프레임
  2600~3000 구간에서 산발적 스파이크 있었음)
- `roi_light = (175,20,300,120)`
- `diff_thresh=10`, `motion_px_thresh=300`, `confirm_frames=6`, `no_motion_frames=15`
- `light_px_thresh=80`, `require_hough=True`
- 영상 2와 같은 이유로 `no_motion_frames`를 15로 짧게 잡아, 전이 직전 스파이크로 인한
  LIGHT 모드 복귀 지연을 최소화
- 실측: red_px가 ~3400~3800 수준에서 frame ~2750 부근에 0으로 급락(신호 전이 확인),
  그 이후(frame 2800~3000)에 근접 ROI에서도 모션이 잡히는데 이는 자아차량 자체가
  출발하며 도로면이 흐르는 것으로, 이미 LIGHT 모드 알림이 발동된 이후라 문제 없음
