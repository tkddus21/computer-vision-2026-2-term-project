"""SIFT 디스크립터 — 명세 2.2절, 직접 구현.

강의 그대로의 기준선 (6강 p.86–91, 명세 2.2절)
    36-bin 그래디언트 히스토그램으로 주방향
    → 그 방향으로 돌린 **16×16 픽셀** 창
    → 4×4 셀 × 8-bin 히스토그램 → 단위 길이 정규화 (128차원)

E1b 는 여기서 출발해 DescriptorConfig 토글을 하나씩 켠다. 그래서 **모든 개선은
if cfg.xxx 로 분기**되어야 하고, 전부 False 일 때 정확히 위 기준선이 나와야 한다.

주의: 기준선의 창은 **픽셀 고정**이다. σ 에 비례하는 창은 6강에 없으므로
E1b 의 개선 항목(scale_adaptive_window)이지 기준선이 아니다.
"""
from __future__ import annotations

import numpy as np

from . import filters
from .config import DescriptorConfig
from .detect import Keypoints

__all__ = ["dominant_orientation", "sift_descriptor", "describe_keypoints"]

_TWO_PI = 2.0 * np.pi


def _gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """영상 전체의 그래디언트 크기와 방향. 키포인트마다 다시 계산하지 않는다.

    방향 규약은 filters.sobel_xy 와 맞춘다: atan2(Iy, Ix), [0, 2π).
    여기가 어긋나면 **회전 쌍에서만** 정밀도가 무너져 원인을 찾기 어렵다.
    """
    ix, iy = filters.sobel_xy(gray)
    mag = np.sqrt(ix * ix + iy * iy)
    ori = np.mod(np.arctan2(iy, ix), _TWO_PI)
    return mag, ori


def dominant_orientation(gray: np.ndarray, kp: Keypoints,
                         cfg: DescriptorConfig) -> Keypoints:
    """주방향 할당. 36-bin 그래디언트 방향 히스토그램의 피크.

    반지름 r ≈ 3·(1.5σ) 의 원형 이웃에서 각 표본의 기여를
        m · exp(−(dx² + dy²) / (2·(1.5σ)²))
    로 가중해 히스토그램에 넣는다 (중심 가까운 그래디언트에 더 큰 표).

    토글
        orientation_parabola : 피크와 좌우 이웃 3점에 포물선을 맞춰 보간.
            히스토그램이 **원형**이므로 i−1, i+1 은 모듈로 연산이다.
        multi_orientation    : 최대값의 80% 이상인 **지역 피크**마다 키포인트를 복제.
            → 반환되는 키포인트 수가 입력보다 많아질 수 있다.
    """
    if len(kp) == 0:
        return Keypoints.empty()

    gray = np.asarray(gray, np.float32)
    mag, ori = _gradients(gray)
    h, w = gray.shape
    n_bins = int(cfg.n_orient_bins)
    bin_width = _TWO_PI / n_bins

    def peak_angle(hist: np.ndarray, b: int) -> float:
        """bin b 의 중심각. 포물선 보간을 켜면 하위 bin 단위로 보정."""
        offset = 0.0
        if cfg.orientation_parabola:
            hm, h0, hp = hist[(b - 1) % n_bins], hist[b], hist[(b + 1) % n_bins]
            denom = hm - 2.0 * h0 + hp
            if abs(denom) > 1e-12:
                offset = float(np.clip(0.5 * (hm - hp) / denom, -0.5, 0.5))
        return float(np.mod((b + 0.5 + offset) * bin_width, _TWO_PI))

    keep_idx: list[int] = []
    angles: list[float] = []

    for i in range(len(kp)):
        cx, cy, sigma = kp.xy[i, 0], kp.xy[i, 1], kp.scale[i]
        sigma_w = 1.5 * float(sigma)
        radius = max(1, int(round(3.0 * sigma_w)))

        x0, x1 = max(0, int(cx) - radius), min(w, int(cx) + radius + 2)
        y0, y1 = max(0, int(cy) - radius), min(h, int(cy) + radius + 2)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue

        gy, gx = np.mgrid[y0:y1, x0:x1]
        dx = gx - cx
        dy = gy - cy
        d2 = dx * dx + dy * dy
        inside = d2 <= float(radius * radius)              # 원형 이웃
        if not inside.any():
            continue

        weight = (mag[y0:y1, x0:x1] * np.exp(-d2 / (2.0 * sigma_w * sigma_w))) * inside
        bins = np.minimum((ori[y0:y1, x0:x1] / bin_width).astype(np.int64), n_bins - 1)
        hist = np.bincount(bins.ravel(), weights=weight.ravel(), minlength=n_bins)

        top = float(hist.max())
        if top <= 1e-12:
            continue                                        # 평탄한 영역

        if cfg.multi_orientation:
            found = [b for b in range(n_bins)
                     if hist[b] >= 0.8 * top
                     and hist[b] > hist[(b - 1) % n_bins]
                     and hist[b] >= hist[(b + 1) % n_bins]]
            if not found:
                found = [int(np.argmax(hist))]
        else:
            found = [int(np.argmax(hist))]

        for b in found:
            keep_idx.append(i)
            angles.append(peak_angle(hist, b))

    if not keep_idx:
        return Keypoints.empty()
    out = kp.take(np.asarray(keep_idx, np.int64))           # 중복 인덱스 = 복제
    out.angle = np.asarray(angles, np.float64)
    return out


def sift_descriptor(gray: np.ndarray, kp: Keypoints,
                    cfg: DescriptorConfig) -> tuple[Keypoints, np.ndarray]:
    """128차원 SIFT 디스크립터.

    반환 (kp_kept, desc) — desc (M, 128) float32.
    디스크립터를 만들 수 없는 키포인트(평탄한 영역 등)는 버려지므로 **kp_kept 를 함께
    돌려준다**. 이 쌍을 맞추지 않으면 매칭 결과를 좌표로 되돌릴 때 전부 어긋난다.

    창 크기
        기준선            : 셀 폭 = window / cells = 4 픽셀 → 전체 16×16 픽셀 (고정)
        scale_adaptive_window : 셀 폭 = 3σ → 전체 12σ (Lowe 의 3σ 규약)

    좌표계
        표본을 −θ 만큼 돌려 키포인트 좌표계로 옮기고, 그래디언트 방향에서도 θ 를 뺀다.
            u =  ( dx·cosθ + dy·sinθ) / cell
            v =  (−dx·sinθ + dy·cosθ) / cell
        셀 중심이 정수 0..cells−1 에 오도록 cells/2 − 0.5 를 더한다.

    토글
        gaussian_weighting : exp(−(u² + v²) / (2·(cells/2)²)) 가중
        trilinear_interp   : (u, v, 방향) 을 가장 가까운 bin 에 몰지 않고 8개 이웃에 분배.
                             키포인트가 1px 흔들릴 때 생기는 계단 변화를 없앤다
        clip_renormalize   : L2 정규화 → 0.2 클리핑 → 재정규화 (6강 p.92 가 SIFT 를
                             조명에 "부분적으로만" 불변이라 한 것에 대한 보완)
        root_sift          : L1 정규화 후 sqrt. 유클리드 거리가 Hellinger 거리와 같아진다

    경계 처리
        창이 영상 밖으로 나가면 **잘린 창으로** 계산한다 (밖의 표본은 기여 0).
        키포인트를 버리지 않으므로 토글을 켜고 꺼도 개수가 유지되어 E1b 비교가 깨끗하다.
        대신 테두리 키포인트의 디스크립터는 덜 신뢰할 만하다 — 보고서에 적을 것.
    """
    cells, n_bins = int(cfg.cells), int(cfg.bins)
    dim = cells * cells * n_bins
    if len(kp) == 0:
        return Keypoints.empty(), np.zeros((0, dim), np.float32)

    gray = np.asarray(gray, np.float32)
    mag, ori = _gradients(gray)
    h, w = gray.shape
    bin_width = _TWO_PI / n_bins
    fixed_cell = float(cfg.window) / cells
    gauss_var = 2.0 * (cells / 2.0) ** 2

    keep_idx: list[int] = []
    descriptors: list[np.ndarray] = []

    for i in range(len(kp)):
        cx, cy = kp.xy[i, 0], kp.xy[i, 1]
        theta = float(kp.angle[i])
        cell = (3.0 * float(kp.scale[i])) if cfg.scale_adaptive_window else fixed_cell
        if cell <= 0:
            continue
        # 회전을 고려한 외접 반지름
        radius = int(np.ceil(cells * cell * np.sqrt(2.0) / 2.0))

        x0, x1 = max(0, int(cx) - radius), min(w, int(cx) + radius + 2)
        y0, y1 = max(0, int(cy) - radius), min(h, int(cy) + radius + 2)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue

        gy, gx = np.mgrid[y0:y1, x0:x1]
        dx = (gx - cx).ravel()
        dy = (gy - cy).ravel()
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        u = (dx * cos_t + dy * sin_t) / cell
        v = (-dx * sin_t + dy * cos_t) / cell

        half = cells / 2.0
        near = (np.abs(u) < half + 0.5) & (np.abs(v) < half + 0.5)
        if not near.any():
            continue
        u, v = u[near], v[near]

        weight = mag[y0:y1, x0:x1].ravel()[near].astype(np.float64)
        if cfg.gaussian_weighting:
            weight = weight * np.exp(-(u * u + v * v) / gauss_var)

        # 방향도 θ 만큼 회전 → 회전 불변
        rel = np.mod(ori[y0:y1, x0:x1].ravel()[near] - theta, _TWO_PI) / bin_width

        cu = u + half - 0.5                 # 셀 중심이 0..cells-1
        cv = v + half - 0.5
        hist = np.zeros(dim, np.float64)

        if cfg.trilinear_interp:
            u0 = np.floor(cu).astype(np.int64); fu = cu - u0
            v0 = np.floor(cv).astype(np.int64); fv = cv - v0
            o0 = np.floor(rel).astype(np.int64); fo = rel - o0
            for du in (0, 1):
                wu = fu if du else (1.0 - fu)
                for dv in (0, 1):
                    wv = fv if dv else (1.0 - fv)
                    for do in (0, 1):
                        wo = fo if do else (1.0 - fo)
                        ci, cj = u0 + du, v0 + dv
                        ok = (ci >= 0) & (ci < cells) & (cj >= 0) & (cj < cells)
                        if not ok.any():
                            continue
                        contrib = weight * wu * wv * wo
                        flat = ((cj[ok] * cells + ci[ok]) * n_bins
                                + ((o0[ok] + do) % n_bins))
                        hist += np.bincount(flat, weights=contrib[ok], minlength=dim)
        else:
            ci = np.rint(cu).astype(np.int64)
            cj = np.rint(cv).astype(np.int64)
            oi = np.minimum(rel.astype(np.int64), n_bins - 1)
            ok = (ci >= 0) & (ci < cells) & (cj >= 0) & (cj < cells)
            if ok.any():
                flat = (cj[ok] * cells + ci[ok]) * n_bins + oi[ok]
                hist += np.bincount(flat, weights=weight[ok], minlength=dim)

        norm = float(np.linalg.norm(hist))
        if norm < 1e-10:
            continue                                        # 평탄 — 쓸모없는 디스크립터
        desc = hist / norm

        if cfg.clip_renormalize:
            np.minimum(desc, 0.2, out=desc)
            norm2 = float(np.linalg.norm(desc))
            if norm2 < 1e-10:
                continue
            desc = desc / norm2

        if cfg.root_sift:
            total = float(desc.sum())
            if total < 1e-10:
                continue
            desc = np.sqrt(desc / total)                    # L1 정규화 후 sqrt → ‖·‖₂ = 1

        keep_idx.append(i)
        descriptors.append(desc.astype(np.float32))

    if not keep_idx:
        return Keypoints.empty(), np.zeros((0, dim), np.float32)
    return kp.take(np.asarray(keep_idx, np.int64)), np.stack(descriptors, axis=0)


def describe_keypoints(gray: np.ndarray, kp: Keypoints,
                       cfg: DescriptorConfig) -> tuple[Keypoints, np.ndarray]:
    """주방향 → 디스크립터. 파이프라인이 부르는 진입점."""
    kp = dominant_orientation(gray, kp, cfg)
    return sift_descriptor(gray, kp, cfg)
