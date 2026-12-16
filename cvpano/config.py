"""모든 실험 변수를 한곳에 모은 설정 묶음.

설계 의도
---------
실험 하나 = PipelineConfig 의 **필드 하나(또는 조합)만 바꿔** 파이프라인을 재실행하는 것.
그래야 "각 실험이 커맨드라인 플래그 하나로 재현"(명세 3절)되고,
stats.json 에 설정을 통째로 기록하면 "보고서의 모든 숫자가 재현 가능"해진다.

frozen=True 인 이유: 해시 가능해야 cache.py 가 캐시 키로 쓸 수 있다.
변형을 만들 때는 dataclasses.replace() 또는 아래 with_() 헬퍼를 쓴다.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Optional


# ─────────────────────────────── 검출 ───────────────────────────────
@dataclass(frozen=True)
class DetectorConfig:
    """E1a: kind 를 harris / sift 로 바꿔 비교한다."""

    kind: str = "sift"                      # "harris" | "sift"

    # -- Harris (고정 스케일) --
    harris_k: float = 0.04                  # R = det(M) - k·trace(M)²
    harris_grad_sigma: float = 1.0          # 그래디언트 전 평활화 σ
    harris_window_sigma: float = 2.0        # 구조 텐서 M 을 모을 가우시안 창 σ
    harris_rel_threshold: float = 0.01      # R > rel·R.max()
    harris_nms_size: int = 5                # 비최대 억제 창 (홀수)

    # -- SIFT 검출기 --
    n_octaves: int = 3                      # 명세: 최소 2
    scales_per_octave: int = 3              # s. 옥타브당 블러 s+3장 → DoG s+2장 → 극값 탐색 s층
    sigma0: float = 1.6                     # 옥타브 첫 레이어의 σ (Lowe 2004)
    assumed_blur: float = 0.5               # 입력 영상이 이미 가지고 있다고 보는 블러
    contrast_threshold: float = 0.03        # |DoG| 임계값 (영상 [0,1] 기준)
    edge_ratio: Optional[float] = 10.0      # 헤시안 주곡률 비 임계. None 이면 엣지 제거 끔
    subpixel_refine: bool = False           # 테일러 전개로 부화소 위치 보정

    # -- 공통 --
    max_keypoints: int = 2000               # 런타임 방어. response 상위 N개만 남김


# ─────────────────────────────── 기술 ───────────────────────────────
@dataclass(frozen=True)
class DescriptorConfig:
    """E1b 의 핵심.

    기준선 = 강의 그대로 = 아래 개선 토글이 **전부 False**.
    E1b 는 (1) 토글을 하나씩 누적해 켜고, (2) 최종본에서 하나씩 끈다.
    """

    # 강의에서 정한 구조 (바꾸지 않음)
    n_orient_bins: int = 36                 # 주방향 히스토그램 bin 수
    window: int = 16                        # 16×16 창
    cells: int = 4                          # 4×4 셀
    bins: int = 8                           # 셀당 8-bin
    # → 디스크립터 길이 = cells² × bins = 128

    # 개선 토글
    scale_adaptive_window: bool = False     # 셀 폭을 3σ 로 (기준선은 window/cells 픽셀 고정)
    gaussian_weighting: bool = False        # 창 중심에 σ=window/2 가우시안 가중 (Lowe 2004 §6.1)
    trilinear_interp: bool = False          # 셀·방향 bin 사이 삼선형 분배 (경계 불연속 제거)
    clip_renormalize: bool = False          # 정규화 → 0.2 클리핑 → 재정규화 (Lowe 2004 §6.1)
    orientation_parabola: bool = False      # 방향 히스토그램 피크 포물선 보간
    multi_orientation: bool = False         # 최대값 80% 이상 피크마다 키포인트 복제 (Lowe 2004 §5)
    root_sift: bool = False                 # L1 정규화 후 sqrt (Arandjelović & Zisserman 2012)


# ─────────────────────────────── 매칭 ───────────────────────────────
@dataclass(frozen=True)
class MatchConfig:
    """E2: ratio 를 None/0.6/0.75/0.9 로 바꾼다."""

    ratio: Optional[float] = 0.75           # None = 비율 검정 끔 (최근접만)
    cross_check: bool = False               # 양방향 일치 매칭만 남김


# ───────────────────────────── 호모그래피 ─────────────────────────────
@dataclass(frozen=True)
class RansacConfig:
    """E3: normalize × refit_on_inliers.   E4: iterations × tau, seed 0~9."""

    iterations: int = 500                   # E4: 20 / 100 / 500
    tau: float = 3.0                        # 인라이어 판정 거리(px). E4: 1 / 3 / 10
    normalize: bool = True                  # Hartley 좌표 정규화 (E3)
    refit_on_inliers: bool = True           # 4점 모델이 아니라 인라이어 전체로 재적합 (E3)
    seed: int = 0                           # 재현성. E4 는 0~9 로 10회 반복
    min_inliers: int = 10                   # 이보다 적으면 실패로 기록 (E9 에서 중요)


# ─────────────────────────────── 워핑 ───────────────────────────────
@dataclass(frozen=True)
class WarpConfig:
    """E5: direction × interp (4조합)."""

    direction: str = "inverse"              # "inverse" | "forward"
    interp: str = "bilinear"                # "bilinear" | "nearest"


# ─────────────────────────────── 블렌딩 ──────────────────────────────
@dataclass(frozen=True)
class BlendConfig:
    """E6: band_px 를 0 / 10 / 50 / 200 / None 으로 바꾼다."""

    band_px: Optional[float] = 50.0         # 0 = 하드 심, None = 겹침 전체에 걸쳐 선형


# ─────────────────────────── 파이프라인 전체 ──────────────────────────
@dataclass(frozen=True)
class PipelineConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    descriptor: DescriptorConfig = field(default_factory=DescriptorConfig)
    matcher: MatchConfig = field(default_factory=MatchConfig)
    ransac: RansacConfig = field(default_factory=RansacConfig)
    warp: WarpConfig = field(default_factory=WarpConfig)
    blend: BlendConfig = field(default_factory=BlendConfig)

    reference: str = "middle"               # "first" | "middle"   (E8)
    frame_interval: Optional[int] = None    # 로드한 프레임을 N장마다 솎아낸다.
    #   E7 은 이 필드를 쓰지 않는다 — 같은 폴더를 솎으면 간격 5 와 15 가 같은
    #   프레임 집합이 돼 가짜 표가 나왔다(§5 12-14). extract_frames.py --every N 으로
    #   뽑은 전용 폴더 4개를 쓴다.
    max_canvas_pixels: int = 60_000_000     # 캔버스 폭주 방어

    # ── 편의 ──
    def to_dict(self) -> dict[str, Any]:
        """stats.json 에 그대로 실릴 형태."""
        return asdict(self)

    def hash(self) -> str:
        """캐시 키·실행 식별자용 짧은 해시."""
        blob = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]

    def with_(self, **sections: dict[str, Any]) -> "PipelineConfig":
        """하위 설정의 일부 필드만 바꾼 새 설정을 만든다.

            cfg.with_(ransac=dict(tau=1.0), warp=dict(interp="nearest"))
            cfg.with_(reference="first")          # 최상위 필드도 가능
        """
        top: dict[str, Any] = {}
        for key, value in sections.items():
            current = getattr(self, key)
            if is_section(current) and isinstance(value, dict):
                top[key] = replace(current, **value)
            else:
                top[key] = value
        return replace(self, **top)


_SECTIONS = (DetectorConfig, DescriptorConfig, MatchConfig,
             RansacConfig, WarpConfig, BlendConfig)


def is_section(obj: Any) -> bool:
    return isinstance(obj, _SECTIONS)


def lecture_baseline() -> PipelineConfig:
    """E1b 의 출발점: '강의에서 배운 그대로'의 SIFT.

    개선 토글 전부 off, 엣지 제거 off, 부화소 보정 off, 교차검증 off.
    """
    return PipelineConfig(
        detector=DetectorConfig(kind="sift", edge_ratio=None, subpixel_refine=False),
        descriptor=DescriptorConfig(),
        matcher=MatchConfig(ratio=0.75, cross_check=False),
    )
