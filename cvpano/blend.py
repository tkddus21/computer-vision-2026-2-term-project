"""블렌딩 — 겹침 영역의 α 맵 (명세 2.2절).

E6: band_px 를 0 / 10 / 50 / 200 / None(겹침 전체) 으로 바꿔
심 가시성과 고스팅을 비교한다.

앞쪽 두 함수가 스텁이고, 뒤쪽 지표 두 개는 완성되어 있다.
"""
from __future__ import annotations

import numpy as np

from .config import BlendConfig

__all__ = ["distance_transform_edt", "alpha_map", "alpha_blend",
           "seam_visibility", "ghosting_rms"]

# 실제 거리의 제곱보다 크기만 하면 되는 유한한 '무한대'. inf 를 쓰면 포물선 교점
# 계산에서 inf − inf = nan 이 나와 스택이 무너진다.
_INF = 1e12

# E6 는 같은 마스크로 band_px 만 5번 바꾼다. 캐시가 없으면 EDT 를 10번 다시 돈다.
_EDT_CACHE: dict = {}
_EDT_CACHE_MAX = 8


def _dt1d_rows(f: np.ndarray) -> np.ndarray:
    """각 **행**에 대한 1D 제곱거리 변환. (L, n) → (L, n). Felzenszwalb & Huttenlocher.

    교과서 알고리즘은 한 줄씩 스택으로 포물선 하부 포락선을 훑는 O(n) 루프다.
    줄끼리는 독립이므로 **L개 줄을 동시에** 돌린다 (k·v·z 가 줄마다 하나씩).
    그러면 파이썬 루프가 L·n 번이 아니라 n 번으로 줄어든다 — 3000×1500 캔버스에서
    수십 초가 1초 아래로 내려간다. 줄 단위 파이썬 루프로 짜면 E6 가 못 끝난다.
    """
    f = np.ascontiguousarray(f, np.float64)
    n_rows, n = f.shape
    if n == 0:
        return f.copy()
    rows = np.arange(n_rows)
    out = np.empty_like(f)
    v = np.zeros((n_rows, n), np.int64)        # 포락선에 남은 포물선의 꼭짓점 위치
    z = np.empty((n_rows, n + 1), np.float64)  # 이웃 포물선의 교점
    k = np.zeros(n_rows, np.int64)             # 스택 꼭대기
    z[:, 0] = -np.inf
    z[:, 1] = np.inf

    def crossing(q: int) -> np.ndarray:
        vk = v[rows, k]
        return (((f[:, q] + q * q) - (f[rows, vk] + vk * vk))
                / (2.0 * q - 2.0 * vk))

    for q in range(1, n):
        s = crossing(q)
        while True:
            pop = s <= z[rows, k]
            if not pop.any():
                break
            k[pop] -= 1                        # z[:,0] = −inf 라 k 는 0 밑으로 안 간다
            s = np.where(pop, crossing(q), s)
        k += 1
        v[rows, k] = q
        z[rows, k] = s
        z[rows, k + 1] = np.inf

    k[:] = 0
    for q in range(n):
        while True:
            step = z[rows, k + 1] < q
            if not step.any():
                break
            k[step] += 1
        vk = v[rows, k]
        out[:, q] = (q - vk) ** 2 + f[rows, vk]
    return out


def distance_transform_edt(mask: np.ndarray) -> np.ndarray:
    """True 화소에서 가장 가까운 False 화소까지의 유클리드 거리. (H, W) float32

    cv2.distanceTransform 은 2.2절 허용 목록(입출력·색변환·그리기·linalg)에 없으므로
    직접 구현한다.

    구현 메모 — Felzenszwalb & Huttenlocher (2012)의 분리형 알고리즘
        제곱거리는 축마다 분리된다:
            D²(x,y) = min_x' [ (x−x')² + min_y' ((y−y')² + f(x',y')) ]
        1) f = 0 (False 화소), +∞ (True 화소) 로 시작
        2) 각 **열**에 대해 1D 제곱거리 변환 (아래 포물선 하한 알고리즘, O(n))
        3) 그 결과의 각 **행**에 대해 같은 1D 변환
        4) sqrt
        1D 변환은 포물선들의 하부 포락선을 스택으로 훑는 O(n) 알고리즘이다.

    더 간단한 대안 (정확도를 조금 포기)
        2-pass 체임퍼 거리(전진/후진 주사, 가중치 3/4 또는 5/7/11)면 20줄이고
        오차 2% 이내다. 어느 쪽을 썼는지 보고서에 적으면 된다.

    훨씬 간단한 대안 (프레임이 좌우로 나란한 경우에 한정)
        겹침이 사실상 세로 띠이므로 **x 좌표만으로** α 를 만들 수도 있다.
        일반성은 떨어지지만 Set 1 에서는 잘 동작한다. 쓰려면 한계를 명시할 것.
    """
    mask = np.asarray(mask, bool)
    key = (mask.shape, mask.tobytes())
    hit = _EDT_CACHE.get(key)
    if hit is not None:
        return hit

    # 테두리를 False 한 겹 두른다 → 캔버스 경계도 '덮이지 않은 곳'으로 친다.
    # 이걸 안 하면 캔버스 끝에 닿은 프레임의 α 가 끝에서 1 로 남아 심이 생긴다.
    padded = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), bool)
    padded[1:-1, 1:-1] = mask

    f = np.where(padded, _INF, 0.0)
    f = _dt1d_rows(f.T).T          # 열 방향 1D 제곱거리 변환
    f = _dt1d_rows(f)              # 그 결과에 행 방향으로 한 번 더
    out = np.sqrt(f[1:-1, 1:-1]).astype(np.float32)

    if len(_EDT_CACHE) >= _EDT_CACHE_MAX:
        _EDT_CACHE.pop(next(iter(_EDT_CACHE)))
    _EDT_CACHE[key] = out
    return out


def alpha_map(mask_a: np.ndarray, mask_b: np.ndarray,
              band_px: float | None) -> np.ndarray:
    """A 쪽 가중치 α. (H, W) float32, 값 범위 [0, 1].

    인자
        mask_a, mask_b : (H, W) bool — 각 영상이 값을 가진 화소
        band_px        : 0 = 하드 심, None = 겹침 전체, 그 외 = 띠 폭(px)
    반환
        α. 합성은 out = α·A + (1−α)·B

    규칙
        A 만 있는 곳            → α = 1
        B 만 있는 곳            → α = 0
        둘 다 없는 곳           → α = 0 (어차피 둘 다 안 쓰임)
        겹치는 곳               → 아래

    겹침 영역의 α — 명세 2.3절 E6 의 정의
        "α 가 겹침의 **중앙**을 중심으로 하는 띠를 가로지르며 1에서 0으로 선형 감소"

        거리 변환으로 깔끔하게 쓸 수 있다:
            da = distance_transform_edt(mask_a)     # A 안쪽으로 얼마나 깊은가
            db = distance_transform_edt(mask_b)
            u  = (da − db) / 2        # A 쪽으로 깊으면 양수, 겹침의 중앙선에서 0

        band_px == 0    → α = (u > 0)                     하드 심: 화소마다 한 영상만
        band_px is None → α = da / (da + db + eps)        겹침 전체에 걸친 선형
        그 외           → α = clip(0.5 + u / band_px, 0, 1)

        이 정의는 u = 0 (겹침의 중앙선)에서 항상 α = 0.5 라서 네 설정이 같은 중심선을
        공유한다 — E6 비교가 공정해지는 이유다.

    왜 띠 폭이 문제가 되는가 (E6 에서 할 얘기)
        좁은 띠  → 정렬 오차가 그대로 **선명한 심**으로 보인다
        넓은 띠  → 심은 사라지지만 어긋난 두 영상이 오래 섞여 **고스팅(이중상)** 이 생긴다
        정렬이 좋을수록 넓은 띠가 유리하다 — E3/E4 결과와 연결해 논하면 좋다.
    """
    mask_a = np.asarray(mask_a, bool)
    mask_b = np.asarray(mask_b, bool)
    alpha = np.zeros(mask_a.shape, np.float32)
    alpha[mask_a & ~mask_b] = 1.0               # A 만 있는 곳
    overlap = mask_a & mask_b                    # B 만 있는 곳·둘 다 없는 곳은 0
    if not overlap.any():
        return alpha

    da = distance_transform_edt(mask_a)          # A 안쪽으로 얼마나 깊은가
    db = distance_transform_edt(mask_b)
    da_o, db_o = da[overlap], db[overlap]

    if band_px is None:
        alpha[overlap] = da_o / np.maximum(da_o + db_o, 1e-9)
    elif float(band_px) <= 0.0:
        # 하드 심: 더 깊은 쪽이 전부 가져간다 (u > 0 과 같다)
        alpha[overlap] = (da_o > db_o).astype(np.float32)
    else:
        u = (da_o - db_o) / 2.0                  # 겹침의 중앙선에서 0
        alpha[overlap] = np.clip(0.5 + u / float(band_px), 0.0, 1.0)
    return alpha


def alpha_blend(img_a: np.ndarray, img_b: np.ndarray,
                mask_a: np.ndarray, mask_b: np.ndarray,
                cfg: BlendConfig) -> tuple[np.ndarray, np.ndarray]:
    """두 워핑 결과를 α 맵으로 합성한다.

    반환: (blended, mask_a | mask_b)

    구현
        alpha = alpha_map(mask_a, mask_b, cfg.band_px)
        컬러면 alpha 를 [..., None] 로 브로드캐스트
        out = alpha·img_a + (1−alpha)·img_b
        단 **한쪽만 있는 곳에서는 그쪽 값을 그대로** 써야 한다. α 가 이미 1/0 이므로
        자동으로 맞지만, 값이 없는 쪽 배열에 쓰레기(NaN 등)가 들어 있으면 0·NaN = NaN 이
        번진다. 워핑 결과의 빈 화소를 0 으로 채워 두거나 np.where 로 분기할 것.

    여러 장 합성
        파이프라인은 프레임을 하나씩 누적한다:
            acc, acc_mask = alpha_blend(acc, warped_i, acc_mask, mask_i, cfg)
        누적 순서에 따라 결과가 조금 달라진다 (기준 프레임에서 바깥으로 나가는 순서가 자연스럽다).
        순서를 고정하고 보고서에 적을 것.
    """
    mask_a = np.asarray(mask_a, bool)
    mask_b = np.asarray(mask_b, bool)
    a = np.asarray(img_a, np.float32)
    b = np.asarray(img_b, np.float32)

    # 값이 없는 쪽에 NaN/쓰레기가 있으면 0·NaN = NaN 이 번진다. 먼저 0 으로 눌러 둔다.
    ka = mask_a[..., None] if a.ndim == 3 else mask_a
    kb = mask_b[..., None] if b.ndim == 3 else mask_b
    a = np.where(ka & np.isfinite(a), a, 0.0)
    b = np.where(kb & np.isfinite(b), b, 0.0)

    alpha = alpha_map(mask_a, mask_b, cfg.band_px)
    w = alpha[..., None] if a.ndim == 3 else alpha
    out = (w * a + (1.0 - w) * b).astype(np.float32)
    return out, (mask_a | mask_b)


# ───────────────────────── 완성된 E6 지표 ─────────────────────────
def seam_visibility(image: np.ndarray, overlap: np.ndarray,
                    band: np.ndarray | None = None) -> float:
    """심 가시성 지표 — 겹침 영역의 그래디언트가 주변보다 얼마나 튀는가.

    하드 심은 밝기 계단을 만들어 그래디언트 크기를 크게 올린다.
    주변(겹치지 않는 영역)의 그래디언트로 나눠 장면 자체의 질감 영향을 상쇄한다.

    반환: 1.0 에 가까우면 심이 안 보이는 것, 클수록 심이 두드러진다.
    """
    img = image if image.ndim == 2 else image.mean(axis=2)
    img = np.asarray(img, np.float64)
    gy, gx = np.gradient(img)
    mag = np.sqrt(gx * gx + gy * gy)

    inside = overlap if band is None else (overlap & band)
    outside = (~overlap) & np.isfinite(mag)
    if inside.sum() < 10 or outside.sum() < 10:
        return float("nan")
    base = float(mag[outside].mean())
    return float(mag[inside].mean() / base) if base > 1e-9 else float("nan")


def ghosting_rms(img_a: np.ndarray, img_b: np.ndarray, overlap: np.ndarray) -> float:
    """고스팅의 원인 지표 — 겹침 영역에서 두 워핑 결과가 얼마나 다른가 (RMS).

    띠 폭과 무관한 값이다. **정렬 오차 자체**를 재는 것이라,
    "왜 넓은 띠에서 고스팅이 보이는가"를 설명하는 축이 된다.
    E3/E4 의 재투영 오차와 함께 보면 이야기가 이어진다.
    """
    if overlap.sum() < 10:
        return float("nan")
    a = img_a if img_a.ndim == 2 else img_a.mean(axis=2)
    b = img_b if img_b.ndim == 2 else img_b.mean(axis=2)
    d = (np.asarray(a, np.float64) - np.asarray(b, np.float64))[overlap]
    return float(np.sqrt((d * d).mean()))
