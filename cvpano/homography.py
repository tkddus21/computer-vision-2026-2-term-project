"""호모그래피 추정 — DLT (A h = 0) + RANSAC (명세 2.2절).

E3: normalize × refit_on_inliers 네 조합을 비교한다.
E4: iterations × tau, seed 0~9 로 10회 반복해 분산을 본다.

앞부분(apply_homography, transfer_error, reprojection_error, iterations_needed)은
공통 유틸리티이고, 뒷부분 네 개가 DLT·RANSAC 본체다.
"""
from __future__ import annotations

import math

import numpy as np

from .config import RansacConfig

__all__ = ["apply_homography", "transfer_error", "reprojection_error",
           "iterations_needed", "normalize_points", "dlt",
           "refit_inliers", "ransac_homography", "RansacResult"]


# ───────────────────────── 완성된 보조 함수들 ─────────────────────────
def apply_homography(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """(N,2) 점들에 3×3 H 를 적용. 동차 나눗셈 포함. 반환 (N,2) float64."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    if len(xy) == 0:
        return xy.copy()
    h = np.c_[xy, np.ones(len(xy))] @ np.asarray(H, np.float64).T
    w = h[:, 2:3]
    # w ≈ 0 은 무한원점으로 날아간 경우. 그대로 나누면 inf 가 번지므로 막는다.
    # 부호를 보존해야 한다: sign(w)*1e-12 + 1e-12 로 쓰면 w = −5e-13 일 때
    # 정확히 0 이 되어 오히려 0 나눗셈을 만든다 (실제로 밟았던 버그).
    w = np.where(np.abs(w) < 1e-12, np.where(w < 0.0, -1e-12, 1e-12), w)
    return h[:, :2] / w


def transfer_error(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """점별 전방 전달 오차 ‖H·src − dst‖ (N,). RANSAC 의 인라이어 판정에 쓴다."""
    return np.linalg.norm(apply_homography(H, src) - np.asarray(dst, np.float64), axis=1)


def reprojection_error(H: np.ndarray, pts: np.ndarray) -> float:
    """명세 2.3절이 정의한 재투영 오차 (E3 의 지표).

    pts : (N, 4) — 각 행이 [x, y, x', y'] (앞 프레임 좌표, 뒤 프레임 좌표)
    반환: H 를 (x,y) 에 적용한 점과 (x',y') 사이 거리의 **평균** (픽셀)
    """
    pts = np.asarray(pts, np.float64).reshape(-1, 4)
    if len(pts) == 0:
        return float("nan")
    return float(transfer_error(H, pts[:, :2], pts[:, 2:]).mean())


def iterations_needed(inlier_ratio: float, s: int = 4, p: float = 0.99,
                      cap: int = 1_000_000) -> float:
    """인라이어 비율 w 에서 적어도 한 번은 전부 인라이어인 표본을 뽑을 확률이 p 가 되는
    최소 반복 수 (E2 가 보고하는 'RANSAC iterations needed').

        N = log(1 − p) / log(1 − w^s)

    w 가 0 이거나 1 이면 식이 발산/0 이 되므로 막아 둔다.
    """
    w = float(np.clip(inlier_ratio, 0.0, 1.0))
    if w <= 0.0:
        return float("inf")
    denom = 1.0 - w ** s
    if denom <= 1e-12:          # w ≈ 1 → 한 번이면 충분
        return 1.0
    return float(min(cap, math.ceil(math.log(1.0 - p) / math.log(denom))))


class RansacResult:
    """RANSAC 한 번의 결과. 실험 통계가 이 필드들을 그대로 기록한다."""

    __slots__ = ("H", "inliers", "n_matches", "n_inliers", "inlier_ratio",
                 "mean_inlier_error", "iterations", "ok", "reason")

    def __init__(self, H, inliers, n_matches, mean_inlier_error=float("nan"),
                 iterations=0, ok=True, reason=""):
        self.H = H
        self.inliers = inliers
        self.n_matches = int(n_matches)
        self.n_inliers = int(inliers.sum()) if inliers is not None else 0
        self.inlier_ratio = (self.n_inliers / n_matches) if n_matches else 0.0
        self.mean_inlier_error = float(mean_inlier_error)
        self.iterations = int(iterations)
        self.ok = bool(ok)
        self.reason = reason

    def as_row(self) -> dict:
        return {"n_matches": self.n_matches, "n_inliers": self.n_inliers,
                "inlier_ratio": round(self.inlier_ratio, 4),
                "mean_inlier_error": round(self.mean_inlier_error, 4),
                "iterations_needed": round(iterations_needed(self.inlier_ratio), 1),
                "ok": self.ok, "reason": self.reason}

    def __repr__(self) -> str:
        return (f"RansacResult(inliers={self.n_inliers}/{self.n_matches}, "
                f"err={self.mean_inlier_error:.2f}px, ok={self.ok})")


# ───────────────────────────── 추정 본체 ─────────────────────────────
def normalize_points(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley 좌표 정규화. 반환 (xy_n, T) — xy_n = T 를 적용한 점들, T 는 3×3.

    ★ 함정 3 — 명세의 첫 번째 힌트가 가리키는 것.
        "A h = 0 을 풀 때, 수백 단위의 픽셀 좌표가 A 열들의 스케일에 무슨 일을
        하는지 생각해 보라."

        픽셀 좌표가 (1000, 700) 쯤이면 A 의 한 행에 1, 10³, 10⁶ 규모의 값이 섞인다.
        열 사이 스케일 차가 10⁶ 배라 SVD 의 최소 특이벡터가 수치적으로 무너진다.

    방법
        1) 무게중심을 원점으로 평행이동
        2) 원점까지의 평균 거리가 √2 가 되도록 등방 스케일
        3) T = [[s, 0, −s·cx], [0, s, −s·cy], [0, 0, 1]]

    호출 쪽은 H = T_dst⁻¹ · H_n · T_src 로 반드시 되돌려야 한다 (dlt 가 처리한다).
    점이 한 곳에 몰려 평균 거리가 0 이면 s 가 발산하므로 s=1 로 막는다.
    """
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    centroid = xy.mean(axis=0)
    centred = xy - centroid
    mean_dist = float(np.linalg.norm(centred, axis=1).mean())
    s = (np.sqrt(2.0) / mean_dist) if mean_dist > 1e-12 else 1.0
    T = np.array([[s, 0.0, -s * centroid[0]],
                  [0.0, s, -s * centroid[1]],
                  [0.0, 0.0, 1.0]], np.float64)
    return centred * s, T


def dlt(src: np.ndarray, dst: np.ndarray, normalize: bool = True) -> np.ndarray | None:
    """직접 선형 변환으로 A h = 0 을 푼다. 반환 3×3 H (H[2,2]=1), 퇴화하면 None.

    대응 한 쌍 (x, y) → (u, v) 마다 두 행:
        [ −x, −y, −1,   0,   0,  0,  x·u,  y·u,  u ]
        [  0,  0,  0,  −x,  −y, −1,  x·v,  y·v,  v ]

    풀이: SVD 의 가장 작은 특이값에 대응하는 우특이벡터가 h.

    퇴화 판정
        유일한 해가 있으려면 S[-1] ≈ 0 이면서 S[-2] 는 충분히 커야 한다.
        4점 중 3점이 일직선이거나 같은 점이 중복 선택되면 영공간 차원이 2 이상이 되어
        S[-2] 도 0 에 붙는다. 그래서 S[-2] 를 **최대 특이값 S[0] 에 대한 비율**로 본다.
        (RANSAC 이 무작위로 4점을 뽑으므로 실제로 자주 걸린다.)
    """
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    n = len(src)
    if n < 4 or len(dst) != n:
        return None
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        return None

    if normalize:
        s_n, T_src = normalize_points(src)
        d_n, T_dst = normalize_points(dst)
    else:
        s_n, d_n = src, dst
        T_src = T_dst = np.eye(3)

    x, y = s_n[:, 0], s_n[:, 1]
    u, v = d_n[:, 0], d_n[:, 1]
    zero, one = np.zeros(n), np.ones(n)

    A = np.empty((2 * n, 9), np.float64)
    A[0::2] = np.column_stack([-x, -y, -one, zero, zero, zero, x * u, y * u, u])
    A[1::2] = np.column_stack([zero, zero, zero, -x, -y, -one, x * v, y * v, v])

    try:
        _U, S, Vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return None
    if S[0] <= 1e-12 or S[-2] <= 1e-12 * S[0]:
        return None                                  # 영공간이 1차원이 아니다 = 퇴화

    H = Vt[-1].reshape(3, 3)
    if normalize:
        H = np.linalg.inv(T_dst) @ H @ T_src

    if not np.all(np.isfinite(H)):
        return None
    if abs(H[2, 2]) < 1e-12:
        frob = np.linalg.norm(H)                     # 원점이 무한원으로 가는 퇴화 직전
        return H / frob if frob > 1e-12 else None
    return H / H[2, 2]


def refit_inliers(src: np.ndarray, dst: np.ndarray, inliers: np.ndarray,
                  normalize: bool = True) -> np.ndarray | None:
    """인라이어 **전체**로 DLT 를 다시 푼다.

    ★ 함정 4 — 명세의 두 번째 힌트.
        "RANSAC 이 고른 네 개의 대응은 최선의 **표본**이지 최선의 호모그래피가 아니다."

        4점으로 만든 H 는 그 4점만 정확히 통과하고 나머지 인라이어의 오차는
        최소화하지 않는다. 인라이어가 200개면 그 200개로 최소제곱 DLT 를 다시 푸는 것이
        당연히 낫다. E3 가 재는 것이 정확히 이 차이다.
    """
    inliers = np.asarray(inliers, bool)
    if int(inliers.sum()) < 4:
        return None
    return dlt(np.asarray(src, np.float64)[inliers],
               np.asarray(dst, np.float64)[inliers], normalize)


def ransac_homography(src: np.ndarray, dst: np.ndarray,
                      cfg: RansacConfig) -> RansacResult:
    """RANSAC 으로 호모그래피를 추정한다.

    인자 : src, dst (N, 2) — 매칭된 대응점 좌표
    반환 : RansacResult

    ★ 함정 7 — 시드를 반드시 주입한다.
        E4 가 "10회 반복의 분산"을 요구한다. 함수 안에서 시드 없이 default_rng() 를
        만들면 재현이 불가능해져 "모든 숫자는 재현 가능해야 한다"(명세 4절)를 위반한다.

    조기 종료를 하지 않는 이유
        E4 가 반복 수 20/100/500 을 **고정해서** 비교한다. 충분한 합의를 찾았다고
        중간에 멈추면 세 조건이 사실상 같아져 실험이 무의미해진다.

    실패를 예외로 던지지 않는 이유
        Set 2(E9)에서 실패는 **예상된 결과**다. ok=False 와 reason 으로 기록해야
        "어디서 어떻게 깨지는가"를 숫자로 보고할 수 있다.
    """
    src = np.ascontiguousarray(np.asarray(src, np.float64).reshape(-1, 2))
    dst = np.ascontiguousarray(np.asarray(dst, np.float64).reshape(-1, 2))
    n = len(src)
    if n < 4 or len(dst) != n:
        return RansacResult(None, np.zeros(n, bool), n, ok=False,
                            reason=f"대응 {n}개 (4개 미만)")

    rng = np.random.default_rng(cfg.seed)
    best_H: np.ndarray | None = None
    best_inliers = np.zeros(n, bool)
    best_count = 0
    best_error = float("inf")

    for _ in range(int(cfg.iterations)):
        idx = rng.choice(n, 4, replace=False)
        H = dlt(src[idx], dst[idx], normalize=cfg.normalize)
        if H is None:
            continue                                  # 퇴화한 표본
        err = transfer_error(H, src, dst)
        inliers = np.isfinite(err) & (err < cfg.tau)
        count = int(inliers.sum())
        if count < 4:
            continue
        mean_err = float(err[inliers].mean())
        # 인라이어가 더 많으면 채택, 같으면 평균 오차가 작은 쪽
        if count > best_count or (count == best_count and mean_err < best_error):
            best_H, best_inliers, best_count, best_error = H, inliers, count, mean_err

    if best_H is None:
        return RansacResult(None, np.zeros(n, bool), n, ok=False,
                            reason="유효한 4점 표본을 찾지 못함")

    # 함정 4 — 인라이어 전체로 재적합하고 합의를 다시 센다
    if cfg.refit_on_inliers:
        H_refit = refit_inliers(src, dst, best_inliers, cfg.normalize)
        if H_refit is not None:
            err = transfer_error(H_refit, src, dst)
            inliers = np.isfinite(err) & (err < cfg.tau)
            if int(inliers.sum()) >= 4:
                best_H, best_inliers = H_refit, inliers
                best_count = int(inliers.sum())
                best_error = float(err[inliers].mean())

    ok = best_count >= cfg.min_inliers
    reason = "" if ok else f"인라이어 {best_count} < 최소 {cfg.min_inliers}"
    return RansacResult(best_H, best_inliers, n, best_error,
                        int(cfg.iterations), ok, reason)
