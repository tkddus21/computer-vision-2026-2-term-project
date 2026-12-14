"""디스크립터 매칭 — 최근접 이웃 + Lowe 비율 검정 (6강 p.94–95, 명세 2.2절).

E2 가 cfg.ratio 를 None / 0.6 / 0.75 / 0.9 로 바꾼다.
"""
from __future__ import annotations

import numpy as np

from .config import MatchConfig

__all__ = ["match_descriptors", "pairwise_sq_distances"]


def pairwise_sq_distances(da: np.ndarray, db: np.ndarray) -> np.ndarray:
    """모든 쌍의 **제곱** 유클리드 거리 행렬 (N, M) float32.

    ★ 함정 2 — 브로드캐스트로 짜지 말 것.
        test_pairs.py 자기검증의
            np.linalg.norm(da[:, None] - db[None], axis=2)
        는 (N, M, 128) 중간 배열을 만든다. N=M=2000 이면 약 4 GB 라 실제 프레임에서 죽는다.
        (그 코드는 키포인트 150개짜리 자기검증용이라 문제가 없는 것이다.)

        전개식을 쓰면 matmul 한 번이다:
            ‖a − b‖² = ‖a‖² + ‖b‖² − 2·a·b
        (N, M) float32 는 2000×2000 에서 16 MB 로 충분히 작다.

    제곱근을 씌우지 않는 이유: 비율 검정 d₁/d₂ < r 은 양변이 양수이므로
    d₁²/d₂² < r² 와 동치다. 필요한 곳에서만 sqrt 를 쓴다.
    """
    da = np.ascontiguousarray(da, np.float32)
    db = np.ascontiguousarray(db, np.float32)
    aa = np.einsum("ij,ij->i", da, da)[:, None]
    bb = np.einsum("ij,ij->i", db, db)[None, :]
    d2 = aa + bb - 2.0 * (da @ db.T)
    np.maximum(d2, 0.0, out=d2)          # 수치 오차로 작은 음수가 나올 수 있다
    return d2


def match_descriptors(da: np.ndarray, db: np.ndarray,
                      cfg: MatchConfig) -> tuple[np.ndarray, np.ndarray]:
    """a → b 최근접 이웃 매칭 + 비율 검정.

    반환
        matches (K, 2) int   — (i, j). i 는 da 의 행, j 는 db 의 행
        ratios  (K,) float   — 각 매칭의 d₁/d₂ (검정을 꺼도 기록용으로 채운다.
                               E2 가 이 분포를 그림으로 쓴다)

    경계 조건
        - M < 2 면 두 번째 최근접이 없어 비율 검정을 적용할 수 없다.
          조용히 통과시키면 E2 숫자가 오염되므로 빈 매칭을 돌려준다.
        - N 또는 M 이 0 이면 빈 배열. E9(Set 2)에서 실제로 발생한다.
    """
    empty = (np.zeros((0, 2), np.int64), np.zeros(0, np.float64))
    da = np.asarray(da, np.float32).reshape(len(da), -1) if len(da) else np.zeros((0, 128), np.float32)
    db = np.asarray(db, np.float32).reshape(len(db), -1) if len(db) else np.zeros((0, 128), np.float32)
    n, m = len(da), len(db)
    if n == 0 or m == 0:
        return empty
    if m < 2 and cfg.ratio is not None:
        return empty

    d2 = pairwise_sq_distances(da, db)
    rows = np.arange(n)

    if m >= 2:
        two = np.argpartition(d2, 1, axis=1)[:, :2]
        first, second = two[:, 0], two[:, 1]
        swap = d2[rows, first] > d2[rows, second]           # argpartition 은 순서를 보장하지 않는다
        first, second = np.where(swap, second, first), np.where(swap, first, second)
        best, runner = d2[rows, first], d2[rows, second]
        ratios = np.sqrt(best / np.maximum(runner, 1e-20))
    else:
        first = np.argmin(d2, axis=1)
        ratios = np.zeros(n)

    keep = np.ones(n, bool) if cfg.ratio is None else (ratios < float(cfg.ratio))
    keep &= np.isfinite(ratios)

    if cfg.cross_check:
        back = np.argmin(d2, axis=0)                        # b 각각의 최근접 a
        keep &= back[first] == rows

    if not keep.any():
        return empty
    return (np.column_stack([rows[keep], first[keep]]).astype(np.int64),
            ratios[keep].astype(np.float64))
