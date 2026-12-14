"""워핑 — 역방향(쌍선형/최근접)과 비교용 순방향 (명세 2.2절).

E5 가 direction × interp 네 조합의 **구멍 개수**를 비교한다.
"""
from __future__ import annotations

import numpy as np

from .config import WarpConfig
from .homography import apply_homography

__all__ = ["bilinear_sample", "nearest_sample", "inverse_warp", "forward_warp",
           "warp_image", "warped_quad_mask", "WarpResult"]


class WarpResult:
    """워핑 결과. E5 가 n_holes 와 seconds 를 기록한다."""

    __slots__ = ("image", "mask", "n_holes", "seconds", "direction", "interp")

    def __init__(self, image, mask, n_holes=0, seconds=0.0, direction="", interp=""):
        self.image = image          # (H, W) 또는 (H, W, 3) float32
        self.mask = mask            # (H, W) bool — 값이 채워진 화소
        self.n_holes = int(n_holes)
        self.seconds = float(seconds)
        self.direction = direction
        self.interp = interp

    def as_row(self) -> dict:
        return {"direction": self.direction, "interp": self.interp,
                "n_holes": self.n_holes, "covered_px": int(self.mask.sum()),
                "hole_ratio": round(self.n_holes / max(1, self.n_holes + int(self.mask.sum())), 5),
                "seconds": round(self.seconds, 3)}


def bilinear_sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """실수 좌표 (x, y) 에서 쌍선형 보간으로 값을 읽는다.

    인자 : img (H, W) 또는 (H, W, C) float32,  x, y (N,) float
    반환 : (values, valid)
           values (N,) 또는 (N, C),  valid (N,) bool — 영상 안에 들어온 표본

    구현 메모 (루프 없이)
        x0 = floor(x).astype(int);  x1 = x0 + 1;  fx = x - x0
        y0, y1, fy 도 같은 식
        valid = (x >= 0) & (x <= W-1) & (y >= 0) & (y <= H-1)
        인덱스를 clip 해 둔 뒤 네 모서리를 읽고 가중합:
            v = (1-fx)(1-fy)·I[y0,x0] + fx(1-fy)·I[y0,x1]
              + (1-fx)fy·I[y1,x0]     + fx·fy·I[y1,x1]
        마지막에 valid 가 False 인 표본을 0 으로 지운다.

    함정
        - 인덱스를 clip 하지 않고 바로 쓰면 음수 인덱스가 **반대쪽 끝을 읽어** 파노라마
          가장자리에 엉뚱한 띠가 생긴다. clip 먼저, valid 마스크 적용은 나중에.
        - 픽셀 중심이 정수 좌표라는 규약을 test_pairs.py 의 downscaled_copy 가 쓰는
          x' = s(x + 0.5) − 0.5 와 맞춰야 E1a 채점이 맞는다.
    """
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    x = np.asarray(x, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()

    # 네 이웃이 전부 영상 안에 있는 구간. 이 밖은 보간이 정의되지 않는다.
    valid = (x >= 0.0) & (x <= w - 1) & (y >= 0.0) & (y <= h - 1)

    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = x - x0
    fy = y - y0
    # clip 을 **먼저** 한다. 음수 인덱스를 그대로 쓰면 반대쪽 끝을 읽어
    # 파노라마 가장자리에 엉뚱한 띠가 생긴다.
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)

    if img.ndim == 3:
        fx = fx[:, None]
        fy = fy[:, None]
        keep = valid[:, None]
    else:
        keep = valid

    values = ((1.0 - fx) * (1.0 - fy) * img[y0c, x0c]
              + fx * (1.0 - fy) * img[y0c, x1c]
              + (1.0 - fx) * fy * img[y1c, x0c]
              + fx * fy * img[y1c, x1c])
    values = np.where(keep, values, 0.0).astype(np.float32)
    return values, valid


def nearest_sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """최근접 이웃 샘플링. E5 의 비교 대상.

    np.rint(x).astype(int) 로 반올림한 뒤 bilinear_sample 과 같은 valid 규칙을 적용한다.
    (np.round 는 0.5 에서 짝수로 가는 은행가 반올림이라 쌍선형과 미세하게 어긋난다 —
    어느 쪽을 썼는지 보고서에 적으면 좋다.)
    """
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    x = np.asarray(x, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()

    # 쌍선형과 **같은** 유효 구간을 쓴다. 다르면 E5 의 구멍 수 비교가 공정하지 않다.
    valid = (x >= 0.0) & (x <= w - 1) & (y >= 0.0) & (y <= h - 1)
    # np.rint 는 0.5 에서 짝수로 가는 은행가 반올림이라 쌍선형과 미세하게 어긋난다.
    # floor(v + 0.5) 로 통일한다 (항상 위로).
    xi = np.clip(np.floor(x + 0.5).astype(np.int64), 0, w - 1)
    yi = np.clip(np.floor(y + 0.5).astype(np.int64), 0, h - 1)

    values = img[yi, xi]
    keep = valid[:, None] if img.ndim == 3 else valid
    values = np.where(keep, values, 0.0).astype(np.float32)
    return values, valid


def _sampler(interp: str):
    if interp == "bilinear":
        return bilinear_sample
    if interp == "nearest":
        return nearest_sample
    raise ValueError(f"알 수 없는 warp.interp: {interp!r} (bilinear | nearest)")


def warped_quad_mask(H: np.ndarray, w: int, h: int,
                     out_size: tuple[int, int]) -> np.ndarray:
    """H 로 보낸 **픽셀 중심 사각형** (0,0)–(w−1, h−1) 의 내부 마스크. (Hout, Wout) bool

    ★ 함정 8 의 '사각형 내부' 판정이 이것이다. 구멍은 이 안에서만 센다.

    경계를 frame_corners(±0.5) 가 아니라 픽셀 **중심** 사각형으로 잡는 이유:
    샘플링이 유효한 구간이 x ∈ [0, w−1] 이므로 여기를 맞춰야 역방향 워핑에서
    반 화소짜리 테두리가 가짜 구멍으로 잡히지 않는다.

    볼록 사각형이므로 네 변의 외적 부호를 & 하면 내부다. 호모그래피가 방향을
    뒤집을 수 있으므로 부호 기준은 부호 면적으로 정한다.

    한계: 호모그래피가 사각형을 무한원선 너머로 보내면(카메라 뒤쪽) 상이 볼록하지
    않게 되어 이 판정이 깨진다. 스윕 파노라마에서는 발생하지 않지만 전제이므로 적어 둔다.
    """
    w_out, h_out = int(out_size[0]), int(out_size[1])
    mask = np.zeros((h_out, w_out), bool)
    q = apply_homography(H, np.array([[0.0, 0.0], [w - 1, 0.0],
                                      [w - 1, h - 1], [0.0, h - 1]], np.float64))
    if not np.isfinite(q).all():
        return mask

    x0 = max(0, int(np.floor(q[:, 0].min())))
    x1 = min(w_out, int(np.ceil(q[:, 0].max())) + 1)
    y0 = max(0, int(np.floor(q[:, 1].min())))
    y1 = min(h_out, int(np.ceil(q[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return mask

    twice_area = float(np.dot(q[:, 0], np.roll(q[:, 1], -1))
                       - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
    if abs(twice_area) < 1e-9:
        return mask
    sign = 1.0 if twice_area > 0 else -1.0

    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = np.ones(xx.shape, bool)
    for i in range(4):
        ax, ay = q[i]
        bx, by = q[(i + 1) % 4]
        cross = (bx - ax) * (yy - ay) - (by - ay) * (xx - ax)
        inside &= (sign * cross) >= -1e-9
    mask[y0:y1, x0:x1] = inside
    return mask


def inverse_warp(img: np.ndarray, H: np.ndarray, out_size: tuple[int, int],
                 interp: str = "bilinear") -> WarpResult:
    """역방향 워핑. **권장 방식**이고 구멍이 생기지 않는다.

    인자
        img      : 원본 (h, w) 또는 (h, w, 3)
        H        : 원본 → 출력 캔버스로 보내는 3×3
        out_size : (W, H) 출력 크기
        interp   : "bilinear" | "nearest"
    반환 : WarpResult

    알고리즘
        1) 출력 화소 격자를 만든다
               yy, xx = np.mgrid[0:Hout, 0:Wout]     (또는 meshgrid)
        2) **H 의 역행렬**로 원본 좌표를 역추적한다
               src = apply_homography(inv(H), 출력좌표)
        3) 그 실수 좌표에서 샘플링
        4) mask = valid

    왜 구멍이 없는가: 출력의 모든 화소를 한 번씩 방문하기 때문이다.
    출력 화소마다 '어디서 가져올지'를 묻는 방식이라 빠진 화소가 생길 수 없다.
    E5 에서 n_holes = 0 이 나오는 것이 정상이며, 그것이 순방향과의 핵심 차이다.

    메모리
        캔버스가 크면 (Hout·Wout, 2) 좌표 배열이 수백 MB가 된다.
        **행 단위(또는 1024행 블록)로 끊어서** 처리하면 메모리가 평평해진다.
        캔버스 전체가 아니라 '이 프레임이 실제로 덮는 바운딩 박스'만 계산하면
        훨씬 빠르다 (project_corners 로 범위를 먼저 구할 것).
    """
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    w_out, h_out = int(out_size[0]), int(out_size[1])
    shape = (h_out, w_out, img.shape[2]) if img.ndim == 3 else (h_out, w_out)
    out = np.zeros(shape, np.float32)
    mask = np.zeros((h_out, w_out), bool)

    H = np.asarray(H, np.float64)
    try:
        h_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return WarpResult(out, mask, 0, direction="inverse", interp=interp)

    sample = _sampler(interp)

    # 캔버스 전체가 아니라 이 프레임이 실제로 덮는 바운딩 박스만 돈다.
    corners = apply_homography(H, np.array([[-0.5, -0.5], [w - 0.5, -0.5],
                                            [w - 0.5, h - 0.5], [-0.5, h - 0.5]]))
    if not np.isfinite(corners).all():
        return WarpResult(out, mask, 0, direction="inverse", interp=interp)
    bx0 = max(0, int(np.floor(corners[:, 0].min())))
    bx1 = min(w_out, int(np.ceil(corners[:, 0].max())) + 1)
    by0 = max(0, int(np.floor(corners[:, 1].min())))
    by1 = min(h_out, int(np.ceil(corners[:, 1].max())) + 1)
    if bx1 <= bx0 or by1 <= by0:
        return WarpResult(out, mask, 0, direction="inverse", interp=interp)

    n_col = bx1 - bx0
    xs = np.arange(bx0, bx1, dtype=np.float64)
    # 행 블록으로 끊어 (블록행·열, 2) 좌표 배열이 수백 MB 가 되지 않게 한다.
    block = max(1, int(2_000_000 // max(1, n_col)))

    for ya in range(by0, by1, block):
        yb = min(by1, ya + block)
        ys = np.arange(ya, yb, dtype=np.float64)
        xx, yy = np.meshgrid(xs, ys)                    # (n_row, n_col)
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        src = apply_homography(h_inv, pts)              # 출력 → 원본 역추적
        values, valid = sample(img, src[:, 0], src[:, 1])
        n_row = yb - ya
        if img.ndim == 3:
            out[ya:yb, bx0:bx1] = values.reshape(n_row, n_col, img.shape[2])
        else:
            out[ya:yb, bx0:bx1] = values.reshape(n_row, n_col)
        mask[ya:yb, bx0:bx1] = valid.reshape(n_row, n_col)

    # 순방향과 **같은 잣대**로 센다 (사각형 내부의 미기록 화소). 역방향은 0 이 정상.
    n_holes = int((warped_quad_mask(H, w, h, out_size) & ~mask).sum())
    return WarpResult(out, mask, n_holes, direction="inverse", interp=interp)


def forward_warp(img: np.ndarray, H: np.ndarray, out_size: tuple[int, int],
                 interp: str = "nearest") -> WarpResult:
    """순방향 워핑. 비교 전용 — 구멍이 생기는 것을 보여주는 것이 목적이다.

    알고리즘
        1) 원본의 모든 화소 좌표를 H 로 **앞으로** 보낸다
        2) 도착 좌표를 반올림해 출력 배열에 쓴다 (겹치면 나중 것이 덮어쓴다)
        3) 쓰인 화소를 mask 에 표시

    ★ 함정 8 — 구멍 집계 범위.
        확대되는 영역에서는 원본 화소보다 출력 화소가 많아 **사이가 빈다**. 이것이 구멍이다.
        n_holes 는 **워핑된 사각형 내부**에서 한 번도 쓰이지 않은 출력 화소 수여야 한다.
        캔버스 전체의 빈 화소를 세면 "이 프레임이 덮지도 않는 영역"까지 포함되어
        숫자가 무의미해진다.

        내부 판정: project_corners(H, w, h) 로 사각형을 얻고 그 다각형 내부를 채운 마스크
        (볼록 사각형이므로 네 변에 대한 부호 검사 4개를 & 하면 된다)와
        `~mask` 를 교집합한 화소 수.

    interp 인자
        순방향에서 "쌍선형"은 산란(scatter) 이라 의미가 다르다. 도착 좌표 주변
        네 화소에 가중치를 나눠 누적하고 마지막에 누적 가중치로 나누는 방식(splatting)을
        구현해 두었다. 측정값 (160×120 → 500×400 캔버스, 사각형 내부 기준):

            변환              순방향-최근접   순방향-산란
            2.0배 (정수)         57041        57041   (0% 감소)
            2.3배                81363        31503   (61% 감소)
            2.0배 + 7° 회전      56760          994   (98% 감소)
            원근(가장자리 확대)   21946            0   (100% 감소)

        ★ **정수 배율이 병리적 예외**다. 원본 화소가 목적지 화소 중심에 정확히 떨어져
        네 가중치가 (1, 0, 0, 0) 으로 무너지므로 산란이 최근접과 완전히 같아진다.
        각도가 조금만 섞여도 소수 좌표가 생겨 산란이 구멍을 거의 없앤다.
        실제 파노라마는 늘 회전이 섞이므로 후자에 해당한다 — E5 에 적을 것.
    """
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    n_ch = img.shape[2] if img.ndim == 3 else 1
    w_out, h_out = int(out_size[0]), int(out_size[1])
    shape = (h_out, w_out, n_ch) if img.ndim == 3 else (h_out, w_out)
    out = np.zeros(shape, np.float32)
    mask = np.zeros((h_out, w_out), bool)
    H = np.asarray(H, np.float64)

    yy, xx = np.mgrid[0:h, 0:w]
    dst = apply_homography(H, np.column_stack([xx.ravel().astype(np.float64),
                                               yy.ravel().astype(np.float64)]))
    flat_src = img.reshape(h * w, n_ch).astype(np.float64)
    finite = np.isfinite(dst).all(axis=1)

    if interp == "nearest":
        xi = np.floor(dst[:, 0] + 0.5).astype(np.int64)
        yi = np.floor(dst[:, 1] + 0.5).astype(np.int64)
        ok = finite & (xi >= 0) & (xi < w_out) & (yi >= 0) & (yi < h_out)
        if ok.any():
            # 겹치면 나중 것이 덮어쓴다 (명시적 선택. z-버퍼가 없으므로 임의다)
            vals = flat_src[ok] if img.ndim == 3 else flat_src[ok, 0]
            out[yi[ok], xi[ok]] = vals
            mask[yi[ok], xi[ok]] = True

    elif interp == "bilinear":
        # 산란(splatting): 도착 좌표 주변 네 화소에 가중치를 나눠 누적한 뒤
        # 누적 가중치로 나눈다. 구멍이 **줄어드는** 것이 E5 에서 할 얘기다.
        x0 = np.floor(dst[:, 0]).astype(np.int64)
        y0 = np.floor(dst[:, 1]).astype(np.int64)
        fx = dst[:, 0] - x0
        fy = dst[:, 1] - y0
        n_px = h_out * w_out
        num = np.zeros((n_px, n_ch), np.float64)
        den = np.zeros(n_px, np.float64)
        for du in (0, 1):
            wx = fx if du else (1.0 - fx)
            for dv in (0, 1):
                wy = fy if dv else (1.0 - fy)
                xi, yi = x0 + du, y0 + dv
                ok = finite & (xi >= 0) & (xi < w_out) & (yi >= 0) & (yi < h_out)
                if not ok.any():
                    continue
                weight = (wx * wy)[ok]
                flat = yi[ok] * w_out + xi[ok]
                den += np.bincount(flat, weights=weight, minlength=n_px)
                for c in range(n_ch):
                    num[:, c] += np.bincount(flat, weights=weight * flat_src[ok, c],
                                             minlength=n_px)
        hit = den > 1e-8
        vals = np.zeros_like(num)
        vals[hit] = num[hit] / den[hit, None]
        filled = vals.reshape(h_out, w_out, n_ch)
        out[...] = filled if img.ndim == 3 else filled[..., 0]
        mask[...] = hit.reshape(h_out, w_out)
    else:
        raise ValueError(f"알 수 없는 warp.interp: {interp!r} (bilinear | nearest)")

    # ★ 함정 8 — 캔버스 전체가 아니라 워핑된 사각형 **내부**의 미기록 화소만 센다.
    n_holes = int((warped_quad_mask(H, w, h, out_size) & ~mask).sum())
    return WarpResult(out, mask, n_holes, direction="forward", interp=interp)


def warp_image(img: np.ndarray, H: np.ndarray, out_size: tuple[int, int],
               cfg: WarpConfig) -> WarpResult:
    """설정에 따라 역/순방향을 고른다. (E5 가 이 두 필드를 바꾼다)"""
    import time
    t0 = time.perf_counter()
    if cfg.direction == "inverse":
        res = inverse_warp(img, H, out_size, cfg.interp)
    elif cfg.direction == "forward":
        res = forward_warp(img, H, out_size, cfg.interp)
    else:
        raise ValueError(f"알 수 없는 warp.direction: {cfg.direction!r} (inverse | forward)")
    res.seconds = time.perf_counter() - t0
    res.direction, res.interp = cfg.direction, cfg.interp
    return res
