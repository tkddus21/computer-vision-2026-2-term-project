"""합성 장면 — **촬영 전에도 배관을 검증**하기 위한 가짜 데이터.

순수 회전으로 찍은 프레임들을 알려진 호모그래피로 만들어 낸다.
따라서 추정한 H 를 정답과 직접 비교할 수 있다 — 체이닝 순서가 뒤집혔는지,
DLT 부호가 틀렸는지 같은 "눈으로는 안 보이는" 버그가 여기서 잡힌다.

카메라 모형
    장면을 넓은 화각 카메라(Kw, 회전 없음)가 찍은 한 장으로 둔다.
    프레임 i 는 같은 중심에서 R_i 만큼 돌아간 카메라(K)가 찍은 것:
        H[source → frame_i] = K · R_i · Kw⁻¹
    그러면 인접 쌍의 정답은
        H[i → j] = K · R_j · R_iᵀ · K⁻¹
    이고 이것은 **장면 깊이와 무관하게 정확**하다 (순수 회전이므로).
    Set 1 이 지향하는 이상적인 상황이 바로 이것이다.

주의: 이 파일은 cvpano.warp 를 쓰지 않고 자체 쌍선형 샘플러를 쓴다.
      warp.py 가 비어 있어도 동작해야 하고, 동시에 warp.py 를 교차검증할
      독립 기준이 되기 때문이다.
"""
from __future__ import annotations

import numpy as np

from cvpano.imageio import Frame

__all__ = ["synthetic_source", "synthetic_frames", "true_pairwise"]


# ───────────────────────── 자체 쌍선형 샘플러 ─────────────────────────
def _sample_bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(H,W,C) 영상에서 실수 좌표를 쌍선형으로 읽는다. 밖이면 0."""
    h, w = img.shape[:2]
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    x0c, y0c = np.clip(x0, 0, w - 1), np.clip(y0, 0, h - 1)
    x1c, y1c = np.clip(x0 + 1, 0, w - 1), np.clip(y0 + 1, 0, h - 1)
    out = ((1 - fx) * (1 - fy) * img[y0c, x0c] + fx * (1 - fy) * img[y0c, x1c]
           + (1 - fx) * fy * img[y1c, x0c] + fx * fy * img[y1c, x1c])
    return out * valid[..., None]


def _intrinsics(width: int, height: int, hfov_deg: float) -> np.ndarray:
    f = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return np.array([[f, 0.0, (width - 1) / 2.0],
                     [0.0, f, (height - 1) / 2.0],
                     [0.0, 0.0, 1.0]], np.float64)


def _rot_y(deg: float) -> np.ndarray:
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], np.float64)


# ──────────────────────────── 장면 생성 ────────────────────────────
def synthetic_source(height: int = 900, width: int = 3200, seed: int = 0) -> np.ndarray:
    """특징점이 잘 잡히는 합성 장면 (H, W, 3) uint8.

    실제 운동장-건물 장면을 흉내 낸다: 여러 층의 창문(격자), 크고 작은 사각형,
    원, 기울어진 선. 모서리가 다양한 스케일과 높이에 퍼져 있어야
    Harris/SIFT 둘 다 의미 있는 수의 키포인트를 낸다.
    """
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 150, np.float64)

    # 하늘(위 25%)은 밋밋하게 — 실제 장면처럼 특징 없는 영역을 일부러 남긴다
    img[: height // 4] = 205

    # 건물 블록 + 창문 격자
    x = 0
    while x < width - 60:
        bw = int(rng.integers(140, 420))
        bh = int(rng.integers(int(height * 0.35), int(height * 0.72)))
        top = height - bh
        shade = float(rng.integers(70, 165))
        img[top:height, x:min(x + bw, width)] = shade

        cols = max(2, bw // 46)
        rows = max(3, bh // 52)
        for r in range(rows):
            for c in range(cols):
                wx = x + 12 + c * (bw - 20) // cols
                wy = top + 14 + r * (bh - 24) // rows
                ww, wh = max(6, (bw - 20) // cols - 12), max(8, (bh - 24) // rows - 16)
                if wx + ww < width:
                    img[wy:wy + wh, wx:wx + ww] = float(rng.integers(30, 250))
        x += bw + int(rng.integers(8, 40))

    # 흩뿌린 도형 — 스케일 다양성 확보
    for _ in range(170):
        cx, cy = int(rng.integers(0, width)), int(rng.integers(0, height))
        s = int(rng.integers(5, 46))
        v = float(rng.integers(20, 245))
        if rng.random() < 0.5:
            img[max(0, cy - s):cy + s, max(0, cx - s):cx + s] = v
        else:
            yy, xx = np.ogrid[-s:s, -s:s]
            disk = xx * xx + yy * yy <= s * s
            y0, x0 = max(0, cy - s), max(0, cx - s)
            sub = img[y0:cy + s, x0:cx + s]
            m = disk[: sub.shape[0], : sub.shape[1]]
            sub[m] = v

    img += rng.normal(0.0, 2.2, img.shape)          # 약한 센서 노이즈
    return np.clip(img, 0, 255).astype(np.uint8)


def synthetic_frames(n: int = 5, size: tuple[int, int] = (960, 540),
                     hfov_deg: float = 70.0, sweep_deg: float = 60.0,
                     seed: int = 0, noise: float = 1.5
                     ) -> tuple[list[Frame], list[np.ndarray]]:
    """순수 회전 스윕 프레임 n장과 **정답 쌍별 호모그래피**를 만든다.

    반환 (frames, H_true)
        frames : Frame 리스트 (BGR uint8)
        H_true : 길이 n-1. H_true[i] 는 프레임 i 를 프레임 i+1 로 보낸다.
                 estimate_pairwise 가 내놓은 H 와 직접 비교하면 된다.
    """
    w, h = size
    rng = np.random.default_rng(seed + 1000)

    # 소스는 전체 스윕 + 화각을 담을 만큼 넓게
    src_w = 3400
    src_h = int(src_w * h / w * 0.55)
    source = synthetic_source(src_h, src_w, seed)

    K = _intrinsics(w, h, hfov_deg)
    Kw = _intrinsics(src_w, src_h, min(170.0, sweep_deg + hfov_deg + 14.0))

    angles = np.linspace(-sweep_deg / 2.0, sweep_deg / 2.0, n)
    rots = [_rot_y(a) for a in angles]

    yy, xx = np.mgrid[0:h, 0:w]
    grid = np.stack([xx.ravel(), yy.ravel(), np.ones(h * w)], axis=0).astype(np.float64)
    src_f = source.astype(np.float64)

    frames: list[Frame] = []
    for i, R in enumerate(rots):
        H_src_to_frame = K @ R @ np.linalg.inv(Kw)
        back = np.linalg.inv(H_src_to_frame) @ grid         # 프레임 화소 → 소스 좌표
        sx = (back[0] / back[2]).reshape(h, w)
        sy = (back[1] / back[2]).reshape(h, w)
        img = _sample_bilinear(src_f, sx, sy)
        if noise:
            img = img + rng.normal(0.0, noise, img.shape)
        frames.append(Frame(f"synth_{i:03d}", None,
                            np.clip(img, 0, 255).astype(np.uint8)))

    H_true = [K @ rots[i + 1] @ rots[i].T @ np.linalg.inv(K) for i in range(n - 1)]
    H_true = [H / H[2, 2] for H in H_true]
    return frames, H_true


def true_pairwise(n: int = 5, size=(960, 540), hfov_deg=70.0,
                  sweep_deg=60.0) -> list[np.ndarray]:
    """프레임을 만들지 않고 정답 호모그래피만."""
    w, h = size
    K = _intrinsics(w, h, hfov_deg)
    rots = [_rot_y(a) for a in np.linspace(-sweep_deg / 2, sweep_deg / 2, n)]
    out = [K @ rots[i + 1] @ rots[i].T @ np.linalg.inv(K) for i in range(n - 1)]
    return [H / H[2, 2] for H in out]


def homography_error(H_est: np.ndarray, H_true: np.ndarray,
                     size: tuple[int, int]) -> float:
    """두 호모그래피의 차이를 **네 모서리가 얼마나 어긋나는가(px)** 로 잰다.

    행렬 원소를 직접 비교하면 스케일·조건수 때문에 해석이 안 된다.
    모서리 거리로 재면 바로 픽셀 단위로 읽힌다.
    """
    w, h = size
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)

    def apply(H, p):
        q = np.c_[p, np.ones(len(p))] @ np.asarray(H, np.float64).T
        return q[:, :2] / q[:, 2:3]

    return float(np.linalg.norm(apply(H_est, corners) - apply(H_true, corners), axis=1).mean())
