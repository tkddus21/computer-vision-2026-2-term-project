"""체인 누적 오차 — E7·E8·E9 가 공유하는 지표.

"마지막 프레임에서의 누적 오차"를 추가 정답 데이터 없이 재는 방법.

    쌍 i 의 인라이어 대응 (p ∈ 프레임 i, q ∈ 프레임 i+1) 을 각각 기준 좌표계로 보낸다:
        a = H[i→ref] · p,     b = H[i+1→ref] · q
    체인이 완벽하면 a = b 다. 둘의 거리가 그 링크의 오차이고, **기준 좌표계 픽셀 단위**다.

왜 이것이 '누적'인가
    H[i→ref] = H[i+1→ref] · P_i 이므로 쌍 자체의 잔차는 작아도,
    기준에서 멀수록 H[i+1→ref] 의 야코비안이 커져 같은 1 px 오차가 수십 px 로 확대된다.
    기준에서 먼 링크일수록 값이 커지는 것이 바로 드리프트다.
"""
from __future__ import annotations

import numpy as np

from cvpano.homography import apply_homography

__all__ = ["chain_consistency"]


def chain_consistency(pairs, H_to_ref, corr=None) -> list[float]:
    """쌍마다 기준 좌표계에서의 불일치 평균(px). 계산 불가한 링크는 nan.

    pairs    : PairResult 리스트
    H_to_ref : chain_homographies 의 결과
    corr     : [(key, src, dst)] — 없으면 pairs 의 인라이어를 쓸 수 없으므로
               호출 쪽에서 반드시 넘겨야 한다.
    """
    out: list[float] = []
    for k, p in enumerate(pairs):
        Ha, Hb = H_to_ref[k], H_to_ref[k + 1]
        if Ha is None or Hb is None or corr is None or p.ransac is None or not p.ok:
            out.append(float("nan"))
            continue
        _key, src, dst = corr[k]
        inl = p.ransac.inliers
        if inl is None or len(src) != len(inl) or inl.sum() < 1:
            out.append(float("nan"))
            continue
        a = apply_homography(Ha, src[inl])
        b = apply_homography(Hb, dst[inl])
        d = np.linalg.norm(a - b, axis=1)
        out.append(float(np.mean(d[np.isfinite(d)])) if np.isfinite(d).any() else float("nan"))
    return out
