"""체이닝 — 쌍별 호모그래피를 곱해 모든 프레임을 하나의 기준 좌표계로 (명세 2.2절).

강의는 두 장짜리 경우만 다뤘다. 기준 프레임 선택은 E8 이 비교한다.
이 파일은 완성되어 있다.
"""
from __future__ import annotations

import numpy as np

__all__ = ["choose_reference", "normalize_h", "chain_homographies"]


def choose_reference(n_frames: int, mode: str = "middle") -> int:
    """기준 프레임 인덱스. E8 이 "first" 와 "middle" 을 비교한다.

    가운데를 고르면 양 끝으로 누적되는 호모그래피가 절반씩으로 나뉘어
    끝 프레임의 면적 왜곡과 캔버스 크기가 줄어든다 — 그것이 E8 의 가설이다.
    """
    if n_frames < 1:
        raise ValueError("프레임이 없습니다.")
    if mode == "first":
        return 0
    if mode == "middle":
        return n_frames // 2
    if mode == "last":
        return n_frames - 1
    raise ValueError(f"알 수 없는 reference: {mode!r} (first | middle | last)")


def normalize_h(H: np.ndarray) -> np.ndarray:
    """H[2,2] = 1 로 맞춘다.

    호모그래피는 스케일 자유도가 있어 곱을 거듭하면 전체 스케일이 10^±k 로 흘러간다.
    곱할 때마다 정규화하지 않으면 긴 체인에서 수치가 넘친다.
    """
    H = np.asarray(H, np.float64)
    denom = H[2, 2]
    if abs(denom) < 1e-12:
        # 퇴화한 H. 프로베니우스 노름으로라도 스케일을 묶어 둔다.
        norm = np.linalg.norm(H)
        return H / norm if norm > 1e-12 else H
    return H / denom


def chain_homographies(pairwise: list[np.ndarray], ref: int) -> list[np.ndarray]:
    """인접 쌍 호모그래피를 기준 프레임으로 가는 호모그래피로 바꾼다.

    인자
        pairwise : 길이 n-1 의 리스트. pairwise[i] 는 **프레임 i 를 프레임 i+1 로** 보낸다.
                   추정에 실패한 구간은 None 을 넣는다 (E9 에서 발생).
        ref      : 기준 프레임 인덱스
    반환
        길이 n 의 리스트. 원소 i 는 프레임 i 를 기준 좌표계로 보내는 3×3.
        체인이 끊긴 구간(None) 너머의 프레임은 None 이 된다.

    유도
        H[i→i+1] = P[i],  H[i+1→i] = P[i]⁻¹

        i < ref :  H[i→ref] = P[ref-1] · P[ref-2] · … · P[i]
        i > ref :  H[i→ref] = P[ref]⁻¹ · P[ref+1]⁻¹ · … · P[i-1]⁻¹

        확인:  i = ref+1 → P[ref]⁻¹ = H[ref+1→ref] ✓
               i = ref+2 → H[ref+1→ref] · H[ref+2→ref+1] = P[ref]⁻¹ · P[ref+1]⁻¹ ✓

        행렬 곱의 **순서가 뒤집히면** 파노라마가 그럴듯하게 틀어진 채 나오기 때문에
        눈으로는 잡기 어렵다. tools/synthetic.py 의 알려진 호모그래피로 검증할 것.
    """
    n = len(pairwise) + 1
    if not 0 <= ref < n:
        raise ValueError(f"ref={ref} 가 0..{n-1} 범위를 벗어납니다.")

    out: list[np.ndarray | None] = [None] * n
    out[ref] = np.eye(3)

    # ref 에서 왼쪽으로: H[i→ref] = H[i+1→ref] · P[i]
    for i in range(ref - 1, -1, -1):
        nxt, P = out[i + 1], pairwise[i]
        out[i] = None if (nxt is None or P is None) else normalize_h(nxt @ np.asarray(P, np.float64))

    # ref 에서 오른쪽으로: H[i→ref] = H[i-1→ref] · P[i-1]⁻¹
    for i in range(ref + 1, n):
        prv, P = out[i - 1], pairwise[i - 1]
        if prv is None or P is None:
            out[i] = None
            continue
        try:
            inv = np.linalg.inv(np.asarray(P, np.float64))
        except np.linalg.LinAlgError:
            out[i] = None
            continue
        out[i] = normalize_h(prv @ inv)

    return out
