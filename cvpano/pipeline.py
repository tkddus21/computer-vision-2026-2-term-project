"""파이프라인 조립 — 검출 → 기술 → 매칭 → 호모그래피 → 체이닝 → 워핑 → 블렌딩.

이 파일은 **완성되어 있다**. 각 단계 함수를 호출만 하므로, 스텁이 채워지는 순서대로
점점 더 멀리까지 진행된다. 어느 함수가 비었는지는 NotYetImplemented 가 알려준다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from . import cache
from .blend import alpha_blend, ghosting_rms
from .canvas import CanvasPlan, area_stretch, canvas_bounds, canvas_transform
from .chain import chain_homographies, choose_reference
from .config import PipelineConfig
from .describe import describe_keypoints
from .detect import Keypoints, detect_keypoints
from .homography import RansacResult, ransac_homography
from .imageio import Frame
from .match import match_descriptors
from .warp import warp_image

__all__ = ["extract_features", "match_pair", "estimate_pairwise",
           "compose", "build_panorama", "PairResult", "PanoramaResult"]


# ──────────────────────────────── 결과 타입 ────────────────────────────────
@dataclass
class PairResult:
    """인접 프레임 한 쌍의 결과. 거의 모든 실험이 이 필드들을 표로 뽑는다."""

    index: int                              # 쌍 (index, index+1)
    name: str                               # "frame_000-frame_001"
    n_kp_a: int
    n_kp_b: int
    n_matches: int
    ransac: Optional[RansacResult]
    H: Optional[np.ndarray]                 # 프레임 index → index+1
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.ransac is not None and self.ransac.ok

    def as_row(self) -> dict:
        row = {"pair": self.name, "n_kp_a": self.n_kp_a, "n_kp_b": self.n_kp_b,
               "n_matches": self.n_matches, "seconds": round(self.seconds, 2)}
        row.update(self.ransac.as_row() if self.ransac else
                   {"n_inliers": 0, "inlier_ratio": 0.0, "ok": False, "reason": "추정 안 됨"})
        return row


@dataclass
class PanoramaResult:
    panorama: Optional[np.ndarray]
    mask: Optional[np.ndarray]
    plan: Optional[CanvasPlan]
    reference: int
    pairs: list[PairResult]
    H_to_ref: list[Optional[np.ndarray]]
    area_stretch: list[Optional[float]] = field(default_factory=list)
    warp_rows: list[dict] = field(default_factory=list)
    ghosting: list[float] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def n_broken(self) -> int:
        """체인이 끊겨 기준계로 보낼 수 없는 프레임 수 (E9 의 핵심 지표)."""
        return sum(h is None for h in self.H_to_ref)

    def summary(self) -> dict:
        ok = [p for p in self.pairs if p.ok]
        stretch = [s for s in self.area_stretch if s is not None and np.isfinite(s)]
        return {
            "n_frames": len(self.H_to_ref),
            "reference": self.reference,
            "n_pairs": len(self.pairs),
            "n_pairs_ok": len(ok),
            "n_frames_unreachable": self.n_broken,
            "median_inliers": int(np.median([p.ransac.n_inliers for p in ok])) if ok else 0,
            "median_inlier_ratio": round(float(np.median([p.ransac.inlier_ratio for p in ok])), 4) if ok else 0.0,
            "max_area_stretch": round(max(stretch), 3) if stretch else None,
            "mean_ghosting": round(float(np.mean(self.ghosting)), 4) if self.ghosting else None,
            "seconds": round(self.seconds, 1),
            **(self.plan.as_row() if self.plan else {}),
        }


# ──────────────────────────────── 단계 ────────────────────────────────
def extract_features(frame: Frame, cfg: PipelineConfig,
                     use_cache: bool = True) -> tuple[Keypoints, np.ndarray]:
    """검출 + 기술. 같은 설정이면 캐시에서 꺼낸다."""
    key = cache.cache_key(frame.cache_id, cfg.detector, cfg.descriptor)
    if use_cache:
        hit = cache.load(key)
        if hit is not None:
            return hit
    kp = detect_keypoints(frame.gray, cfg.detector)
    kp, desc = describe_keypoints(frame.gray, kp, cfg.descriptor)
    if use_cache:
        cache.store(key, kp, desc)
    return kp, desc


def match_pair(kp_a: Keypoints, desc_a: np.ndarray,
               kp_b: Keypoints, desc_b: np.ndarray,
               cfg: PipelineConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """매칭 후 대응 좌표를 뽑는다. 반환 (matches, src_xy, dst_xy)."""
    matches, _ratios = match_descriptors(desc_a, desc_b, cfg.matcher)
    matches = np.asarray(matches, int).reshape(-1, 2)
    if len(matches) == 0:
        empty = np.zeros((0, 2), np.float64)
        return matches, empty, empty
    return matches, kp_a.xy[matches[:, 0]], kp_b.xy[matches[:, 1]]


def estimate_pairwise(frames: list[Frame], cfg: PipelineConfig,
                      use_cache: bool = True,
                      progress: Optional[Callable[[str], None]] = None) -> list[PairResult]:
    """모든 인접 쌍의 호모그래피를 추정한다 (프레임 i → i+1).

    실패한 쌍은 예외를 던지지 않고 H=None, ok=False 로 남긴다.
    Set 2(E9)에서 '어디서 깨지는가'를 숫자로 보여주려면 이렇게 해야 한다.
    """
    say = progress or (lambda _m: None)
    feats: list[tuple[Keypoints, np.ndarray]] = []
    for f in frames:
        t0 = time.perf_counter()
        feats.append(extract_features(f, cfg, use_cache))
        say(f"    {f.name}: 키포인트 {len(feats[-1][0])}개 ({time.perf_counter()-t0:.1f}s)")

    pairs: list[PairResult] = []
    for i in range(len(frames) - 1):
        t0 = time.perf_counter()
        (kp_a, da), (kp_b, db) = feats[i], feats[i + 1]
        matches, src, dst = match_pair(kp_a, da, kp_b, db, cfg)

        if len(matches) < 4:
            res = RansacResult(None, np.zeros(len(matches), bool), len(matches),
                               ok=False, reason="대응 4개 미만")
            H = None
        else:
            res = ransac_homography(src, dst, cfg.ransac)
            H = res.H if res.ok else None

        pairs.append(PairResult(i, f"{frames[i].name}-{frames[i+1].name}",
                                len(kp_a), len(kp_b), len(matches), res, H,
                                time.perf_counter() - t0))
        say(f"    {pairs[-1].name}: 매칭 {len(matches)} → 인라이어 "
            f"{res.n_inliers} ({res.inlier_ratio:.0%})"
            + ("" if res.ok else f"  ✗ {res.reason}"))
    return pairs


def compose(frames: list[Frame], H_to_ref: list[Optional[np.ndarray]],
            plan: CanvasPlan, cfg: PipelineConfig,
            reference: int = 0,
            progress: Optional[Callable[[str], None]] = None):
    """프레임을 캔버스에 워핑해 차례로 블렌딩한다.

    누적 순서는 **기준 프레임에서 바깥으로** 간다 (ref, ref−1, ref+1, ref−2, …).
    순서가 바뀌면 겹침 처리 결과가 미세하게 달라지므로 고정해 둔다.

    반환 (panorama, mask, warp_rows, ghosting)
    """
    say = progress or (lambda _m: None)

    order = [reference]
    for d in range(1, len(frames)):
        for j in (reference - d, reference + d):
            if 0 <= j < len(frames):
                order.append(j)

    acc = None
    acc_mask = None
    rows: list[dict] = []
    ghosts: list[float] = []

    for j in order:
        H = H_to_ref[j]
        if H is None:
            continue
        full = plan.T @ H                        # 기준 좌표계 → 캔버스 픽셀
        res = warp_image(frames[j].bgr.astype(np.float32) / 255.0, full, plan.size, cfg.warp)
        row = res.as_row()
        row["frame"] = frames[j].name
        rows.append(row)
        say(f"    {frames[j].name} 워핑: 구멍 {res.n_holes}개 ({res.seconds:.1f}s)")

        if acc is None:
            acc, acc_mask = res.image, res.mask
            continue
        overlap = acc_mask & res.mask
        if overlap.any():
            ghosts.append(ghosting_rms(acc, res.image, overlap))
        acc, acc_mask = alpha_blend(acc, res.image, acc_mask, res.mask, cfg.blend)

    return acc, acc_mask, rows, ghosts


def build_panorama(frames: list[Frame], cfg: PipelineConfig,
                   use_cache: bool = True, verbose: bool = True,
                   compose_image: bool = True) -> PanoramaResult:
    """끝에서 끝까지. 실험들은 cfg 의 필드 하나만 바꿔 이 함수를 다시 부른다.

    compose_image=False 면 워핑·블렌딩을 건너뛴다 (E2·E4 처럼 매칭 통계만 필요할 때
    훨씬 빠르다).
    """
    say = (lambda m: print(m)) if verbose else (lambda _m: None)
    t_start = time.perf_counter()

    if cfg.frame_interval:
        frames = frames[:: cfg.frame_interval]
    if len(frames) < 2:
        raise ValueError(f"프레임이 {len(frames)}장뿐입니다. 최소 2장이 필요합니다.")

    say(f"  프레임 {len(frames)}장, 기준={cfg.reference}, 검출={cfg.detector.kind}")
    pairs = estimate_pairwise(frames, cfg, use_cache, say)

    reference = choose_reference(len(frames), cfg.reference)
    H_to_ref = chain_homographies([p.H for p in pairs], reference)

    sizes = [f.shape for f in frames]
    stretch = [None if H is None else area_stretch(H, w, h)
               for H, (h, w) in zip(H_to_ref, sizes)]

    panorama = mask = plan = None
    warp_rows: list[dict] = []
    ghosts: list[float] = []
    if any(h is not None for h in H_to_ref):
        plan = canvas_transform(canvas_bounds(H_to_ref, sizes), cfg.max_canvas_pixels)
        say(f"  캔버스 {plan.width}×{plan.height}"
            + ("  (max_canvas_pixels 때문에 축소됨)" if plan.clipped else ""))
        if compose_image:
            panorama, mask, warp_rows, ghosts = compose(frames, H_to_ref, plan, cfg,
                                                        reference, say)

    return PanoramaResult(panorama, mask, plan, reference, pairs, H_to_ref,
                          stretch, warp_rows, ghosts, time.perf_counter() - t_start)
