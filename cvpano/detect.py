"""키포인트 검출 — Harris 와 SIFT 검출기 (명세 2.2절, 둘 다 직접 구현).

E1a 가 이 둘을 비교한다. 같은 디스크립터를 써야 공정한 비교가 되므로
검출기는 **위치·스케일만** 내놓고 방향과 디스크립터는 describe.py 가 맡는다.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import filters
from .config import DetectorConfig

__all__ = ["Keypoints", "harris", "build_scale_space", "dog_pyramid",
           "detect_dog_extrema", "sift_detect", "detect_keypoints"]


# ─────────────────────────── 키포인트 컨테이너 ───────────────────────────
@dataclass
class Keypoints:
    """키포인트 묶음. 좌표는 항상 **원본 영상 픽셀 기준**으로 환산해 담는다.

    xy       : (N, 2) float64  — (x, y). 픽셀 중심이 정수 좌표.
    scale    : (N,)   float64  — σ (원본 스케일 기준). Harris 는 전부 같은 값.
    response : (N,)   float64  — Harris R 또는 |DoG|. 상위 N개를 고를 때 쓴다.
    angle    : (N,)   float64  — 주방향(라디안). describe 전에는 0.
    octave   : (N,)   int32    — 디버깅/시각화용.
    """

    xy: np.ndarray
    scale: np.ndarray
    response: np.ndarray
    angle: np.ndarray
    octave: np.ndarray

    def __len__(self) -> int:
        return len(self.xy)

    def __repr__(self) -> str:
        return f"Keypoints(n={len(self)})"

    @classmethod
    def empty(cls) -> "Keypoints":
        f = np.zeros(0, np.float64)
        return cls(np.zeros((0, 2), np.float64), f, f, f, np.zeros(0, np.int32))

    @classmethod
    def make(cls, xy, scale=1.0, response=None, angle=0.0, octave=0) -> "Keypoints":
        """스칼라를 주면 전체에 브로드캐스트한다."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        n = len(xy)
        fill = lambda v, dt: (np.full(n, v, dt) if np.isscalar(v)
                              else np.asarray(v, dt).reshape(n))
        return cls(xy, fill(scale, np.float64),
                   fill(0.0 if response is None else response, np.float64),
                   fill(angle, np.float64), fill(octave, np.int32))

    def take(self, idx) -> "Keypoints":
        """인덱스 배열/불리언 마스크로 부분집합을 만든다."""
        idx = np.asarray(idx)
        return Keypoints(self.xy[idx], self.scale[idx], self.response[idx],
                         self.angle[idx], self.octave[idx])

    def top(self, n: int) -> "Keypoints":
        """response 상위 n개. n 이 충분히 크면 그대로 돌려준다."""
        if n <= 0 or len(self) <= n:
            return self
        keep = np.argpartition(-self.response, n - 1)[:n]
        return self.take(np.sort(keep))

    @staticmethod
    def concat(parts: list["Keypoints"]) -> "Keypoints":
        parts = [p for p in parts if len(p)]
        if not parts:
            return Keypoints.empty()
        cat = lambda attr: np.concatenate([getattr(p, attr) for p in parts])
        return Keypoints(np.concatenate([p.xy for p in parts]), cat("scale"),
                         cat("response"), cat("angle"), cat("octave"))


# ──────────────────────────────── Harris ────────────────────────────────
def harris(gray: np.ndarray, cfg: DetectorConfig) -> Keypoints:
    """Harris 코너 검출 (고정 스케일). E1a 의 한쪽.

    1) Ix, Iy = sobel(가우시안 평활화된 영상)
    2) 구조 텐서를 **가우시안 창으로 모은다** — 이 단계가 Harris 의 전부다.
       모으지 않으면 M 의 rank 가 1 이라 det(M) 이 항상 0 이 된다.
           Sxx = G_σw * (Ix·Ix),  Syy = G_σw * (Iy·Iy),  Sxy = G_σw * (Ix·Iy)
    3) R = det(M) − k·trace(M)²
    4) R > rel·R.max() 이고 nms×nms 창에서 지역 최대인 점만

    scale 은 전부 cfg.harris_window_sigma 로 채운다 — "고정 스케일"이라는 사실을
    디스크립터 단계에 알려주는 값이다. E1a 가 비교하려는 차이가 바로 이것이다.
    """
    gray = np.asarray(gray, np.float32)
    smooth = filters.gaussian_blur(gray, cfg.harris_grad_sigma)
    ix, iy = filters.sobel_xy(smooth)

    sxx = filters.gaussian_blur(ix * ix, cfg.harris_window_sigma)
    syy = filters.gaussian_blur(iy * iy, cfg.harris_window_sigma)
    sxy = filters.gaussian_blur(ix * iy, cfg.harris_window_sigma)

    det = sxx * syy - sxy * sxy
    trace = sxx + syy
    R = det - cfg.harris_k * trace * trace

    peak_value = float(R.max())
    if not np.isfinite(peak_value) or peak_value <= 0.0:
        return Keypoints.empty()                       # 질감이 없는 영상

    nms = max(3, int(cfg.harris_nms_size) | 1)         # 홀수로
    is_peak = (R >= filters.max_filter(R, nms)) & (R > cfg.harris_rel_threshold * peak_value)

    # 테두리는 reflect 패딩이라도 응답이 튀고, 디스크립터 창도 못 만든다
    margin = max(2, nms)
    border = np.zeros_like(is_peak)
    border[margin:-margin, margin:-margin] = True
    is_peak &= border

    ys, xs = np.nonzero(is_peak)
    if len(xs) == 0:
        return Keypoints.empty()
    return Keypoints.make(np.column_stack([xs, ys]).astype(np.float64),
                          scale=float(cfg.harris_window_sigma),
                          response=R[ys, xs].astype(np.float64), octave=0)


# ────────────────────────────── SIFT 검출기 ──────────────────────────────
def octave_step(cfg: DetectorConfig) -> float:
    """옥타브 안에서 레이어 하나당 σ 배율 k = 2^(1/s)."""
    return 2.0 ** (1.0 / cfg.scales_per_octave)


def build_scale_space(gray: np.ndarray, cfg: DetectorConfig) -> list[np.ndarray]:
    """가우시안 스케일 공간. 반환: 옥타브마다 (s+3, h_o, w_o) float32.

    Lowe 의 구성 (s = scales_per_octave)
        옥타브당 블러 s+3 장 → DoG s+2 장 → 위아래 이웃이 있는 극값 탐색층 s 장
        레이어 i 의 σ_i = σ₀ · 2^(i/s)

    **누적 블러**로 쌓는다. 이미 σ_prev 인 영상에서 σ_i 로 가려면
        σ_add = √(σ_i² − σ_prev²)
    원본을 매번 σ_i 로 블러하는 것보다 훨씬 싸다 (커널이 작아지므로).

    첫 레이어는 입력이 이미 assumed_blur(0.5) 만큼 흐리다고 보고 그만큼 뺀다.
    다음 옥타브는 **σ = 2σ₀ 인 레이어(인덱스 s)** 를 1/2 로 솎아 시작한다 —
    그래야 블러가 이어지고 에일리어싱이 안 생긴다.
    """
    s = int(cfg.scales_per_octave)
    n_layers = s + 3
    k = octave_step(cfg)

    first_add = np.sqrt(max(cfg.sigma0 ** 2 - cfg.assumed_blur ** 2, 1e-8))
    base = filters.gaussian_blur(np.asarray(gray, np.float32), first_add)

    octaves: list[np.ndarray] = []
    for _o in range(int(cfg.n_octaves)):
        layers = [base]
        sigma_prev = cfg.sigma0
        for i in range(1, n_layers):
            sigma_i = cfg.sigma0 * (k ** i)
            sigma_add = np.sqrt(max(sigma_i ** 2 - sigma_prev ** 2, 1e-8))
            layers.append(filters.gaussian_blur(layers[-1], float(sigma_add)))
            sigma_prev = sigma_i
        octaves.append(np.stack(layers, axis=0))

        base = filters.downsample2(layers[s])          # σ = 2σ₀ 인 레이어
        if min(base.shape) < 4:
            break
    return octaves


def dog_pyramid(scale_space: list[np.ndarray]) -> list[np.ndarray]:
    """인접 레이어 차. 옥타브마다 (s+2, h_o, w_o)."""
    return [np.diff(octave, axis=0) for octave in scale_space]


def detect_dog_extrema(dog: list[np.ndarray], cfg: DetectorConfig) -> Keypoints:
    """26-이웃 극값 검출 (명세 2.2절이 명시한 조건).

    ★ 함정 5 — 벡터화.
        가운데 블록 c 와 26개 이웃 블록을 **슬라이싱으로** 비교한다. 루프는 26번만 돌고
        각 반복이 통째로 벡터 연산이다. 파이썬 3중 루프로 짜면 프레임당 수 분이 걸린다.

    이어서
        1) 대비:  |D| > contrast_threshold / s
           (레이어가 촘촘할수록 인접 차가 작아지므로 s 로 나눈다 — Lowe 의 관례)
        2) 엣지 응답 제거 (edge_ratio 가 None 이 아니면):
           tr²/det < (r+1)²/r 이고 det > 0 인 점만
        3) 부화소 보정 (subpixel_refine):
           x̂ = −H₃⁻¹·∇D 를 한 번 풀고, 어느 성분이든 |x̂| > 0.5 면 버린다
        4) 원본 좌표로 환산:
           xy = (격자 위치 + 오프셋) · 2^o,   σ = σ₀ · k^(j + Δs) · 2^o

    3)의 주의 — Lowe 는 |x̂| > 0.5 일 때 이웃 샘플로 옮겨 최대 5회 재시도한다.
    여기서는 한 번만 풀고 버리므로 **부화소 보정을 켜면 키포인트 수도 줄어든다**.
    E1b 에서 이 토글을 평가할 때 위치 정확도와 개수 변화가 섞인다는 점을 보고서에 적을 것.
    """
    s = int(cfg.scales_per_octave)
    k = octave_step(cfg)
    contrast = float(cfg.contrast_threshold) / max(1, s)
    parts: list[Keypoints] = []

    for o, D in enumerate(dog):
        n_s, h, w = D.shape
        if n_s < 3 or h < 3 or w < 3:
            continue

        centre = D[1:-1, 1:-1, 1:-1]
        is_max = np.ones(centre.shape, bool)
        is_min = np.ones(centre.shape, bool)
        for ds in range(3):
            for dy in range(3):
                for dx in range(3):
                    if (ds, dy, dx) == (1, 1, 1):
                        continue
                    nb = D[ds:ds + n_s - 2, dy:dy + h - 2, dx:dx + w - 2]
                    is_max &= centre >= nb
                    is_min &= centre <= nb

        cand = (is_max | is_min) & (np.abs(centre) > contrast)
        si, yi, xi = np.nonzero(cand)
        if len(si) == 0:
            continue
        si, yi, xi = si + 1, yi + 1, xi + 1          # D 안의 실제 인덱스
        d0 = D[si, yi, xi].astype(np.float64)

        # 같은 레이어에서의 2차 미분 (엣지 판정과 헤시안에 공용)
        dxx = D[si, yi, xi + 1] - 2.0 * d0 + D[si, yi, xi - 1]
        dyy = D[si, yi + 1, xi] - 2.0 * d0 + D[si, yi - 1, xi]
        dxy = 0.25 * (D[si, yi + 1, xi + 1] - D[si, yi + 1, xi - 1]
                      - D[si, yi - 1, xi + 1] + D[si, yi - 1, xi - 1])

        keep = np.ones(len(si), bool)
        if cfg.edge_ratio is not None:
            r = float(cfg.edge_ratio)
            tr = dxx + dyy
            det = dxx * dyy - dxy * dxy
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(det > 0, tr * tr / np.where(det > 0, det, 1.0), np.inf)
            keep &= (det > 0) & (ratio < (r + 1.0) ** 2 / r)

        off = np.zeros((len(si), 3))                 # (dx, dy, ds)
        if cfg.subpixel_refine:
            dss = D[si + 1, yi, xi] - 2.0 * d0 + D[si - 1, yi, xi]
            dxs = 0.25 * (D[si + 1, yi, xi + 1] - D[si + 1, yi, xi - 1]
                          - D[si - 1, yi, xi + 1] + D[si - 1, yi, xi - 1])
            dys = 0.25 * (D[si + 1, yi + 1, xi] - D[si + 1, yi - 1, xi]
                          - D[si - 1, yi + 1, xi] + D[si - 1, yi - 1, xi])
            grad = 0.5 * np.stack([D[si, yi, xi + 1] - D[si, yi, xi - 1],
                                   D[si, yi + 1, xi] - D[si, yi - 1, xi],
                                   D[si + 1, yi, xi] - D[si - 1, yi, xi]], axis=1)
            hess = np.empty((len(si), 3, 3))
            hess[:, 0, 0], hess[:, 1, 1], hess[:, 2, 2] = dxx, dyy, dss
            hess[:, 0, 1] = hess[:, 1, 0] = dxy
            hess[:, 0, 2] = hess[:, 2, 0] = dxs
            hess[:, 1, 2] = hess[:, 2, 1] = dys

            solvable = np.abs(np.linalg.det(hess)) > 1e-12
            if solvable.any():
                # b 는 (K, 3, 1) 이어야 한다. (K, 3) 으로 넘기면 NumPy 2 는 이를
                # '행렬 스택'으로 읽어 core dimension 불일치로 죽는다.
                off[solvable] = -np.linalg.solve(
                    hess[solvable], grad[solvable][..., None])[..., 0]
            keep &= solvable & np.all(np.abs(off) <= 0.5, axis=1)
            # 보정 후 대비 재검사 (Lowe §4): D(x̂) = D + ½·∇Dᵀ·x̂
            d0 = d0 + 0.5 * np.einsum("ij,ij->i", grad, off)
            keep &= np.abs(d0) > contrast

        if not keep.any():
            continue
        si, yi, xi = si[keep], yi[keep], xi[keep]
        off, d0 = off[keep], d0[keep]

        step = float(2 ** o)
        xy = np.column_stack([(xi + off[:, 0]) * step, (yi + off[:, 1]) * step])
        sigma = cfg.sigma0 * (k ** (si + off[:, 2])) * step
        parts.append(Keypoints.make(xy, scale=sigma,
                                    response=np.abs(d0), octave=o))

    return Keypoints.concat(parts) if parts else Keypoints.empty()


def sift_detect(gray: np.ndarray, cfg: DetectorConfig) -> Keypoints:
    """SIFT 검출기 전체: 스케일 공간 → DoG → 26-이웃 극값."""
    return detect_dog_extrema(dog_pyramid(build_scale_space(gray, cfg)), cfg)


# ─────────────────────────────── 디스패치 ───────────────────────────────
def detect_keypoints(gray: np.ndarray, cfg: DetectorConfig) -> Keypoints:
    """cfg.kind 에 따라 Harris 또는 SIFT 검출기를 부른다. (E1a 가 이 한 줄을 바꾼다)"""
    if cfg.kind == "harris":
        kp = harris(gray, cfg)
    elif cfg.kind == "sift":
        kp = sift_detect(gray, cfg)
    else:
        raise ValueError(f"알 수 없는 detector.kind: {cfg.kind!r} (harris | sift)")
    return kp.top(cfg.max_keypoints)
