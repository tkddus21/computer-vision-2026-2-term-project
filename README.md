# 파노라마 스티칭 — Computer Vision Term Project

스마트폰으로 촬영한 영상에서 프레임을 뽑아, **NumPy 로 직접 구현한** 파이프라인으로
파노라마를 만들고 각 단계의 선택지를 비교한다.

검출 → 기술 → 매칭 → 호모그래피(DLT + RANSAC) → 체이닝 → 워핑 → 블렌딩

## 설치

```bash
pip install -r requirements.txt     # numpy, opencv-python, matplotlib
```

`scipy` 의존이 없는 것은 의도적이다 — 컨볼루션·거리 변환을 직접 구현했다는 뜻이다.

### ★ 교수님 제공 스크립트 배치

`extract_frames.py` 와 `test_pairs.py` 는 **이 저장소에 포함돼 있지 않다.** 교수님이 제공한
파일이라 재배포하지 않았다. 아래처럼 **`term_project/` 의 부모 폴더**에 두어야 한다.

```
실습/                        ← 여기에 교수님 제공 파일 2개
  extract_frames.py          프레임 추출 + 촬영 조건 검증
  test_pairs.py              E1a·E1b 채점기
  term_project/              ← 이 저장소
    run.py
    cvpano/ experiments/ tools/ data/ results/
```

경로 규약은 [`cvpano/__init__.py`](cvpano/__init__.py) 의 `REPO_ROOT = PROJECT_DIR.parent`
한 줄이 정한다. 두 파일은 **복사하거나 수정하지 않고** 그 자리에서 불러온다.

- `extract_frames.py` — 프레임 추출 전용. 파이프라인 코드는 이 파일을 import 하지 않는다.
- `test_pairs.py` — `experiments/__init__.py` 의 `import_test_pairs()` 가 `sys.path` 에
  부모 폴더를 넣고 import 한다. **E1a·E1b 는 이 파일 없이는 실행되지 않는다** —
  `downscaled_copy` / `rotated_copy` / `correct_matches` 와 상수 `FACTORS` / `ANGLES`
  를 전부 여기서 가져온다. 배율·각도를 하드코딩하지 않은 것은 의도적이다(명세가 요구하는
  "같은 배율·각도로 비교" 조건이 구조적으로 깨질 수 없게 하려고).
  없으면 배치 안내가 담긴 `ImportError` 가 난다.

즉 **E1a 의 정확 매칭 비율과 E1b 의 정확 매칭 개수는 전부 교수님 채점기가 낸 수치**이고,
자체 채점 코드는 없다.

## 빠른 시작

```bash
# 0. 촬영 전에도 가능: 합성 데이터로 단계별 점검. 다음에 채울 함수를 알려준다.
python run.py --selftest

# 1. 촬영 후 프레임 추출 (교수님 제공 스크립트, 상위 폴더에 있음)
python ../extract_frames.py set1.mp4 --hfov 73 --overlap 0.75 -o data/set1_frames
python ../extract_frames.py set2.mp4 --hfov 73 --set 2       -o data/set2_frames

# 2. 체크포인트 입력 (E3 용, 쌍당 5점을 직접 클릭)
python tools/pick_points.py --frames data/set1_frames --out data/checkpoints.json

# 3. 실험
python run.py --exp e4          # 실험 하나
python run.py --exp all         # 전체

# 4. 최종 파노라마
python run.py --panorama --reference middle
```

## 실험 — 플래그 하나로 재현

| 플래그 | 실험 | 바뀌는 설정 | 주요 지표 |
|---|---|---|---|
| `--exp e1a` | 검출기 | `detector.kind` = harris / sift | 정확 매칭 수, 정밀도 |
| `--exp e1b` | SIFT 개선 | `DescriptorConfig` 토글 누적 추가 → 개별 제거 | 정확 매칭 수, 정밀도 |
| `--exp e2` | 비율 검정 | `matcher.ratio` = off/0.6/0.75/0.9 | 매칭 수, 인라이어 비율, 필요 반복 수 |
| `--exp e3` | 호모그래피 | `ransac.normalize` × `refit_on_inliers` | 체크포인트 재투영 오차 |
| `--exp e4` | RANSAC | `iterations` × `tau`, 시드 0~9 | 인라이어 수, 10회 분산 |
| `--exp e5` | 워핑 | `warp.direction` × `interp` | 구멍 개수, 소요 시간 |
| `--exp e6` | 블렌딩 | `blend.band_px` = 0/10/50/200/전체 | 심 가시성, 고스팅 |
| `--exp e7` | 프레임 간격 | 5 / 15 / 30 / 60 | 쌍당 인라이어, 누적 오차 |
| `--exp e8` | 기준 프레임 | `reference` = first / middle | 면적 확대율, 캔버스 크기 |
| `--exp e9` | 시차 | Set 2 입력 | 인라이어 붕괴 지점, 실패 양상 |

각 실험은 `results/<실험>/` 에 다음을 남긴다.

- `stats.json` — 설정 전체 · 시드 · 환경(패키지 버전, git 커밋) · 예측 · 모든 측정값
- `table.csv` — 같은 내용의 표
- `fig_*.png`, `img_*.jpg` — 그림과 결과 영상

`stats.json` 에 설정과 시드가 통째로 들어 있으므로 **보고서의 모든 숫자를 역추적**할 수 있다.

### E7 를 정확히 하려면

전용 폴더를 미리 뽑아두면 원본 영상 기준의 "N프레임마다"가 된다. 없으면 기본 폴더를
솎아 근사하고, 그 사실을 `stats.json` 의 `경고` 에 기록한다.

```bash
for n in 5 15 30 60; do
  python ../extract_frames.py set1.mp4 --every $n -o data/set1_frames_every$n
done
```

## 주요 옵션

```
--frames DIR        Set 1 프레임 폴더 (기본 data/set1_frames)
--frames2 DIR       Set 2 프레임 폴더
--checkpoints PATH  Set 1 체크포인트 JSON (기본 data/checkpoints.json)
--checkpoints2 PATH Set 2 체크포인트 JSON (기본 data/checkpoints_set2.json)
                    — E9 가 '가까운 물체 위' 재투영 오차를 재는 데 쓴다
--out DIR           결과 폴더 (기본 results)
--reference         first | middle | last
--detector          harris | sift
--descriptor        improved(기본) | baseline
                    improved = 3σ 비례 창 + 삼선형 보간 + 가우시안 가중
                    baseline = 강의 그대로(16×16 고정 창)
                    E1a·E1b 는 이 값과 무관하게 두 설정을 모두 직접 돈다
--ratio / --iterations / --tau / --band / --seed
--limit N           프레임 수 제한 (빠른 점검)
--synthetic         실제 프레임 대신 합성 스윕 (촬영 전 실험 배관 점검)
--no-cache          특징점 캐시 끄기
--clear-cache       캐시 비우고 시작
```

## 구조

```
../extract_frames.py   ★ 교수님 제공 — 저장소 밖, 부모 폴더에 둘 것
../test_pairs.py       ★ 교수님 제공 — E1a·E1b 가 import 한다

cvpano/
  config.py      모든 실험 변수를 담은 dataclass — 실험은 필드 하나만 바꾼다
  imageio.py     프레임 입출력, 색 변환 (cv2 는 여기까지만)
  filters.py     가우시안 커널 · 분리형 컨볼루션 · Sobel · max filter   [직접 구현]
  detect.py      harris() / build_scale_space() / dog_pyramid() / sift_detect()
  describe.py    dominant_orientation() / sift_descriptor()
  match.py       match_descriptors()
  homography.py  normalize_points() / dlt() / ransac_homography() / refit_inliers()
  chain.py       choose_reference() / chain_homographies()
  canvas.py      캔버스 범위 · 평행이동 · 면적 확대율
  warp.py        bilinear_sample() / inverse_warp() / forward_warp()
  blend.py       distance_transform_edt() / alpha_map() / alpha_blend()
  pipeline.py    위 단계들을 조립한 build_panorama()
  cache.py       특징점 npz 캐시 (실험 간 재계산 방지)
  stats.py       Recorder — stats.json / table.csv
  figures.py     그림 헬퍼
experiments/     e1a … e9, 각각 run(ctx) 하나
tools/
  synthetic.py     정답 호모그래피를 아는 합성 스윕 (촬영 전 검증)
  pick_points.py   체크포인트 클릭 입력
  build_report.py  REPORT.md → PDF / Word
assets/fonts/      보고서용 한글 TrueType 폰트
data/              프레임 · summary.json · 체크포인트 JSON
results/           실험별 stats.json · table.csv · 그림 · 최종 파노라마
REPORT.md/.pdf/.docx
```

## 안전장치

구현을 다 채운 뒤에도 **조용히 틀리는** 경로가 있어 두 가지를 넣었다.

- `Context.check_pairs()` — 쌍별 호모그래피가 절반 이상 실패하면 예외를 던진다.
  전부 실패하면 체인이 항등 행렬이 되어 캔버스가 프레임 한 장 크기가 되고,
  E5 가 "구멍 0개"라는 **그럴듯하지만 무의미한 표**를 조용히 뱉는다. 실제로 겪었다.
- `max_canvas_pixels` — first 기준에서 캔버스가 발산할 수 있다(E8 참조).
  상한에 걸리면 `stats.json` 의 `canvas_clipped` 가 `true` 로 남는다.

## 보고서 생성

```bash
python tools/build_report.py            # REPORT.md → REPORT.pdf + REPORT.docx
python tools/build_report.py --pdf      # PDF 만
```

`assets/fonts/` 의 한글 TrueType 폰트를 쓴다. matplotlib 그림의 한글도
`figures.py` 가 플랫폼별 폰트를 찾아 등록하므로 두부(□)가 나오지 않는다.

## 라이브러리 제한 (명세 2.2절)

허용: 영상 입출력, 색 변환, 그리기, `numpy.linalg`.
금지: 단계 전체를 대체하는 함수 (`cv2.findHomography`, `cv2.warpPerspective`,
`cv2.BFMatcher`, `cv2.Stitcher`) — 교차검증 목적은 예외.

`cv2.GaussianBlur` 와 `cv2.resize` 도 허용 목록에 없으므로 `filters.py` 에서 직접 구현한다.
`cv2` 는 `imageio.py` 에서만 쓴다 (`imread` / `imwrite` / `cvtColor`).

## 검증

```bash
python run.py --selftest     # 단계별 점검 + 정답 호모그래피와 모서리 오차 비교
python ../test_pairs.py      # 교수님 제공 채점기 자기검증
```

`--selftest` 는 모든 스텁이 채워지면 합성 스윕으로 끝에서 끝까지 돌려
추정한 호모그래피를 **정답과 직접 비교**한다. 체이닝 순서가 뒤집혔거나 DLT 부호가
틀린 것처럼 눈으로는 안 보이는 버그가 여기서 잡힌다.

## 제출물 대응 (명세 3절)

| 요구 | 위치 |
|---|---|
| 최종 보고서 (PDF, 10쪽 이내) | `REPORT.pdf` (원본 `REPORT.md`, Word 판 `REPORT.docx`) |
| 소스 코드 — 단계당 함수 1개 | `cvpano/` |
| 실험별 단일 플래그 재현 | `python run.py --exp <id>` |
| README · requirements.txt | 이 파일 · `requirements.txt` |
| 추출 프레임 + `summary.json` | `data/set1_frames/`, `data/set2_frames/`, `data/set1_frames_every{5,15,30,60}/` |
| 실험 통계 | `results/e*/stats.json`, `results/e*/table.csv` |
| 체크포인트 JSON | `data/checkpoints.json` (Set 1), `data/checkpoints_set2.json` (Set 2) |
| 최종 파노라마 | `results/panorama_set1_middle/panorama.jpg` |
| 원본 영상 | `data/videos/set1_C004.mov` (75 MB), `data/videos/set2_C015.mov` (53 MB) |

## 촬영 각도 주의 ★

`extract_frames.py` 가 보고하는 스윕 각도는 픽셀→각도를 **선형**(`HFOV/width`)으로
환산하고 HFOV 기본값 70° 를 쓰기 때문에 실제보다 **약 12% 작게** 나온다.
이 프로젝트에서는 호모그래피로부터 `H = K R K^-1` 의 초점거리를 자가보정해
다시 측정했고(1280px 폭 기준 f = 866 px, HFOV 72.9°), 그 결과 두 테이크의
적합/부적합 판정이 뒤집혔다. 자세한 내용은 `REPORT.md` §1.2.

추출할 때 `--hfov 72.9` 를 넘기면 보고값이 조금 나아지지만, 주된 오차는
선형 환산 쪽이라 완전히 해결되지는 않는다.
