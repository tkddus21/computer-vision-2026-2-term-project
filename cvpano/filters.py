"""직접 구현한 기본 필터들.

★ 함정 1 — cv2.GaussianBlur / cv2.resize 를 쓰지 않는다.
   명세 2.2절의 허용 목록은 "영상 입출력, 색 변환, 그리기, numpy.linalg" 뿐이고
   가우시안 평활화는 거기에 없다. (extract_frames.py 가 cv2 필터를 쓰는 것은
   교수님의 전처리 스크립트이기 때문이지, 평가 대상 파이프라인이 아니다.)

속도
   파이썬 2중 루프로 컨볼루션을 짜면 1280×720 한 장에 수십 초가 걸려 실험이 불가능하다.
   여기서는 **패딩 후 시프트된 슬라이스를 가중합한다:

       out = Σ_i w[i] · padded[:, i : i+W]

   커널 길이 k 번의 벡터 연산으로 끝나고, k=13 이어도 13번이면 된다.

상관(correlation) vs 합성곱(convolution)
   아래는 커널을 뒤집지 않는 **상관**이다. 가우시안처럼 대칭인 커널은 둘이 같지만
   Sobel 같은 비대칭 커널은 부호가 달라진다. 이 파일의 규약은
       Ix > 0  ⟺  오른쪽으로 갈수록 밝아짐
       Iy > 0  ⟺  아래로 갈수록 밝아짐
   이고, describe.py 의 atan2(Iy, Ix) 가 이 규약을 그대로 따른다.
"""
from __future__ import annotations

import numpy as np

__all__ = ["gaussian_kernel1d", "convolve_separable", "gaussian_blur",
           "sobel_xy", "max_filter", "downsample2"]

# Sobel 의 분리 성분
_SOBEL_DIFF = np.array([-1.0, 0.0, 1.0], np.float32)     # 미분
_SOBEL_SMOOTH = np.array([1.0, 2.0, 1.0], np.float32)    # 평활


def _pad_axis(a: np.ndarray, radius: int, axis: int, mode: str = "reflect") -> np.ndarray:
    """한 축만 radius 만큼 패딩. 축 길이가 1 이면 reflect 가 불가능하므로 edge 로 낮춘다."""
    if radius <= 0:
        return a
    width = [(0, 0)] * a.ndim
    width[axis] = (radius, radius)
    if a.shape[axis] < 2 and mode == "reflect":
        mode = "edge"
    return np.pad(a, width, mode=mode)


def gaussian_kernel1d(sigma: float, truncate: float = 4.0) -> np.ndarray:
    """1차원 가우시안 커널. 반환 (k,) float32, 홀수 길이, 합이 정확히 1.

    정규화를 빼먹으면 스케일 공간을 쌓을수록 영상이 어두워져
    contrast_threshold 가 옥타브마다 다른 의미를 갖게 된다.
    """
    sigma = float(sigma)
    if sigma <= 0.0:
        return np.ones(1, np.float32)                 # 블러 없음 = 항등 커널
    radius = max(1, int(np.ceil(truncate * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    w = np.exp(-(x * x) / (2.0 * sigma * sigma))
    w /= w.sum()
    return w.astype(np.float32)


def convolve_separable(img: np.ndarray, kx: np.ndarray,
                       ky: np.ndarray | None = None) -> np.ndarray:
    """분리형 상관: 가로로 kx, 세로로 ky (생략하면 kx 와 같은 것).

    img (H, W) float → (H, W) float32. 경계는 reflect 패딩.

    reflect 를 쓰는 이유: zero 패딩이면 테두리에 가짜 계단이 생겨 Harris 와 DoG 가
    영상 가장자리를 코너로 검출한다.
    """
    out = np.asarray(img, np.float32)
    if ky is None:
        ky = kx

    kx = np.asarray(kx, np.float32).ravel()
    if kx.size > 1:
        r = kx.size // 2
        W = out.shape[1]
        pad = _pad_axis(out, r, axis=1)
        acc = np.zeros_like(out)
        for i in range(kx.size):
            if kx[i] != 0.0:
                acc += kx[i] * pad[:, i:i + W]
        out = acc

    ky = np.asarray(ky, np.float32).ravel()
    if ky.size > 1:
        r = ky.size // 2
        H = out.shape[0]
        pad = _pad_axis(out, r, axis=0)
        acc = np.zeros_like(out)
        for i in range(ky.size):
            if ky[i] != 0.0:
                acc += ky[i] * pad[i:i + H, :]
        out = acc

    return out


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """가우시안 평활화. sigma <= 0 이면 입력을 그대로 돌려준다."""
    if sigma <= 0.0:
        return np.asarray(img, np.float32).copy()
    k = gaussian_kernel1d(sigma)
    return convolve_separable(img, k, k)


def sobel_xy(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sobel 그래디언트 (Ix, Iy), 둘 다 (H, W) float32.

    1/8 로 정규화하지 않은 원시 Sobel 이다. Harris 임계값은 R.max() 대비 상대값이고
    디스크립터는 단위 길이로 정규화되므로 전체 스케일은 결과에 영향이 없다.
    """
    ix = convolve_separable(img, _SOBEL_DIFF, _SOBEL_SMOOTH)
    iy = convolve_separable(img, _SOBEL_SMOOTH, _SOBEL_DIFF)
    return ix, iy


def max_filter(img: np.ndarray, size: int) -> np.ndarray:
    """size×size 지역 최대값. Harris 의 비최대 억제용.

    호출 쪽에서 `img == max_filter(img, size)` 로 지역 최대인 점을 고른다.
    최대값 필터도 분리 가능하다 — 가로 1D 최대 → 세로 1D 최대.
    경계는 edge 패딩 (reflect 를 쓰면 테두리에서 가짜 최대가 생긴다).
    """
    out = np.asarray(img, np.float32)
    if size <= 1:
        return out.copy()
    r = int(size) // 2

    W = out.shape[1]
    pad = _pad_axis(out, r, axis=1, mode="edge")
    acc = pad[:, 0:W].copy()
    for i in range(1, 2 * r + 1):
        np.maximum(acc, pad[:, i:i + W], out=acc)
    out = acc

    H = out.shape[0]
    pad = _pad_axis(out, r, axis=0, mode="edge")
    acc = pad[0:H, :].copy()
    for i in range(1, 2 * r + 1):
        np.maximum(acc, pad[i:i + H, :], out=acc)
    return acc


def downsample2(img: np.ndarray) -> np.ndarray:
    """옥타브 사이 1/2 다운샘플. (H, W) → (⌈H/2⌉, ⌈W/2⌉)

    SIFT 에서는 **이미 σ = 2σ₀ 로 블러된 레이어**를 골라 거기서 2칸씩 솎는다.
    그 레이어가 충분히 흐려져 있어 추가 안티에일리어싱이 필요 없다 —
    Lowe 가 스케일 공간을 그렇게 쌓는 이유다. 블러 안 된 영상을 그냥 ::2 로 솎으면
    에일리어싱 때문에 상위 옥타브 키포인트가 엉뚱한 곳에 잡힌다.
    """
    return np.ascontiguousarray(np.asarray(img, np.float32)[::2, ::2])
