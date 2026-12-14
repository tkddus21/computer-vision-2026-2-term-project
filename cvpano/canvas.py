"""출력 캔버스 계산 — 모든 프레임을 담을 범위와 평행이동.

E8 의 지표(끝 프레임 면적 확대율, 캔버스 크기)가 여기서 나온다.
이 파일은 완성되어 있다. apply_homography 외에는 스텁에 의존하지 않는다.
"""
from __future__ import annotations

import numpy as np

from .homography import apply_homography

__all__ = ["frame_corners", "project_corners", "polygon_area", "area_stretch",
           "canvas_bounds", "canvas_transform", "CanvasPlan"]


def frame_corners(w: int, h: int) -> np.ndarray:
    """영상의 네 모서리 (4,2). 픽셀 중심이 정수 좌표이므로 바깥 경계는 ±0.5."""
    return np.array([[-0.5, -0.5], [w - 0.5, -0.5],
                     [w - 0.5, h - 0.5], [-0.5, h - 0.5]], np.float64)


def project_corners(H: np.ndarray, w: int, h: int) -> np.ndarray:
    """H 를 적용한 네 모서리 (4,2)."""
    return apply_homography(H, frame_corners(w, h))


def polygon_area(pts: np.ndarray) -> float:
    """신발끈 공식. 볼록/오목 상관없이 단순 다각형이면 맞는다."""
    x, y = np.asarray(pts, np.float64).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def area_stretch(H: np.ndarray, w: int, h: int) -> float:
    """워핑 후 면적 / 원래 면적. E8 이 '끝 프레임의 면적 확대율'로 보고하는 값.

    평면 파노라마에서 스윕 끝쪽 프레임은 심하게 늘어난다. 기준을 가운데로 옮기면
    양 끝의 최대 확대율이 줄어드는 것이 E8 의 가설이다.
    """
    return polygon_area(project_corners(H, w, h)) / float(w * h)


class CanvasPlan:
    """캔버스 계획. 통계에 그대로 실릴 수 있게 필드를 단순하게 둔다."""

    __slots__ = ("width", "height", "offset", "T", "bounds", "scale", "clipped")

    def __init__(self, width, height, offset, T, bounds, scale=1.0, clipped=False):
        self.width = int(width)
        self.height = int(height)
        self.offset = offset            # (dx, dy) 평행이동량
        self.T = T                      # 3×3. 기준 좌표계 → 캔버스 픽셀 좌표
        self.bounds = bounds            # (xmin, ymin, xmax, ymax) 기준 좌표계에서
        self.scale = float(scale)       # max_canvas_pixels 때문에 줄였다면 < 1
        self.clipped = bool(clipped)

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def as_row(self) -> dict:
        return {"canvas_w": self.width, "canvas_h": self.height,
                "canvas_mpx": round(self.width * self.height / 1e6, 2),
                "canvas_scale": round(self.scale, 4), "canvas_clipped": self.clipped}

    def __repr__(self) -> str:
        return f"CanvasPlan({self.width}×{self.height}, scale={self.scale:.3f})"


def canvas_bounds(homographies: list[np.ndarray | None],
                  sizes: list[tuple[int, int]]) -> tuple[float, float, float, float]:
    """모든 프레임을 기준 좌표계로 보냈을 때의 바운딩 박스.

    homographies 의 None(체인이 끊긴 프레임)은 건너뛴다.
    sizes[i] = (h, w).
    """
    xs: list[float] = []
    ys: list[float] = []
    for H, (h, w) in zip(homographies, sizes):
        if H is None:
            continue
        c = project_corners(H, w, h)
        if not np.all(np.isfinite(c)):
            continue                       # 무한원점으로 날아간 프레임은 제외
        xs += [c[:, 0].min(), c[:, 0].max()]
        ys += [c[:, 1].min(), c[:, 1].max()]
    if not xs:
        raise RuntimeError("캔버스를 계산할 수 있는 프레임이 하나도 없습니다 "
                           "(호모그래피 추정이 전부 실패했을 가능성).")
    return min(xs), min(ys), max(xs), max(ys)


def canvas_transform(bounds: tuple[float, float, float, float],
                     max_pixels: int = 60_000_000) -> CanvasPlan:
    """바운딩 박스를 (0,0) 기준 픽셀 좌표로 옮기는 평행이동 T 와 캔버스 크기.

    스윕이 넓거나 호모그래피가 퇴화하면 캔버스가 수십억 픽셀로 폭발할 수 있다.
    max_pixels 를 넘으면 등방 축소 s 를 함께 넣어 메모리 사고를 막고,
    clipped=True 로 기록한다 (통계에 남아야 보고서에서 설명할 수 있다).

        T = [[s, 0, −s·xmin], [0, s, −s·ymin], [0, 0, 1]]
    """
    xmin, ymin, xmax, ymax = bounds
    w_f, h_f = xmax - xmin, ymax - ymin
    if not (np.isfinite(w_f) and np.isfinite(h_f)) or w_f <= 0 or h_f <= 0:
        raise RuntimeError(f"캔버스 범위가 비정상입니다: {bounds}")

    scale, clipped = 1.0, False
    if w_f * h_f > max_pixels:
        scale = float(np.sqrt(max_pixels / (w_f * h_f)))
        clipped = True

    width = max(1, int(np.ceil(w_f * scale)))
    height = max(1, int(np.ceil(h_f * scale)))
    T = np.array([[scale, 0.0, -scale * xmin],
                  [0.0, scale, -scale * ymin],
                  [0.0, 0.0, 1.0]], np.float64)
    return CanvasPlan(width, height, (-xmin, -ymin), T, bounds, scale, clipped)
