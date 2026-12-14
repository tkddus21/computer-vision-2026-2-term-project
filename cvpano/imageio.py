"""영상 입출력과 색 변환.

명세 2.2절이 cv2 사용을 허용하는 범위가 정확히 이 모듈까지다
(입출력 · 색 변환 · 그리기). 필터·워핑·매칭은 cv2 를 쓰지 않는다.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import cv2
import numpy as np

__all__ = ["load_frames", "load_gray", "to_gray", "save_image", "Frame"]


class Frame:
    """프레임 한 장. 파일 이름을 들고 다녀 캐시 키와 통계에 쓴다."""

    __slots__ = ("name", "path", "bgr", "_gray")

    def __init__(self, name: str, path: str | None, bgr: np.ndarray):
        self.name = name
        self.path = path
        self.bgr = bgr
        self._gray: np.ndarray | None = None

    @property
    def gray(self) -> np.ndarray:
        """float32 그레이스케일, 값 범위 [0, 1]. 처음 호출할 때 만들어 캐싱."""
        if self._gray is None:
            self._gray = to_gray(self.bgr)
        return self._gray

    @property
    def shape(self) -> tuple[int, int]:
        """(h, w)"""
        return self.bgr.shape[0], self.bgr.shape[1]

    @property
    def cache_id(self) -> str:
        """캐시 키에 들어갈 식별자. 파일이면 경로+수정시각, 메모리 영상이면 이름+내용 해시."""
        if self.path and os.path.exists(self.path):
            return f"{self.path}:{os.path.getmtime(self.path):.0f}"
        return f"{self.name}:{hash(self.bgr.tobytes()) & 0xFFFFFFFF:08x}"

    def __repr__(self) -> str:
        h, w = self.shape
        return f"Frame({self.name!r}, {w}×{h})"


def to_gray(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 → float32 그레이, [0, 1].

    색 변환은 2.2절이 허용한다. 이후 모든 연산은 [0,1] 실수 기준이므로
    contrast_threshold 같은 임계값도 이 스케일에서 해석된다.
    """
    if bgr.ndim == 2:
        gray = bgr
    else:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return (gray.astype(np.float32) / 255.0) if gray.dtype == np.uint8 else gray.astype(np.float32)


def load_frames(directory: str | Path, pattern: str = "frame_*", limit: int | None = None,
                interval: int | None = None) -> list[Frame]:
    """extract_frames.py 가 만든 폴더에서 프레임을 이름 순으로 읽는다.

    interval 을 주면 N장마다 하나씩만 남긴다 (E7 에서 쓰지만, E7 은 보통
    extract_frames.py --every 로 따로 뽑은 폴더를 쓰는 쪽이 정확하다).
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"프레임 폴더가 없습니다: {directory}\n"
            f"  먼저 촬영한 영상에서 프레임을 뽑으세요:\n"
            f"    python extract_frames.py set1.mp4 -o {directory}"
        )
    paths = sorted(
        p for ext in ("jpg", "jpeg", "png")
        for p in glob.glob(str(directory / f"{pattern}.{ext}"))
    )
    if not paths:
        raise FileNotFoundError(f"{directory} 안에 {pattern}.(jpg|png) 파일이 없습니다.")
    if interval:
        paths = paths[::interval]
    if limit:
        paths = paths[:limit]

    frames: list[Frame] = []
    for p in paths:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"읽을 수 없는 영상: {p}")
        frames.append(Frame(Path(p).stem, p, bgr))
    return frames


def load_gray(path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"읽을 수 없는 영상: {path}")
    return to_gray(bgr)


def save_image(path: str | Path, img: np.ndarray) -> Path:
    """float [0,1] 또는 uint8 영상을 저장한다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.dtype != np.uint8:
        img = np.clip(img * 255.0 if img.max() <= 1.5 else img, 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"저장 실패: {path}")
    return path
