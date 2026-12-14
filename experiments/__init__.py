"""실험 레지스트리와 공통 뼈대.

명세 2.3절
    실험마다 (1) 실행 전 예측을 쓰고, (2) 그림 1개 + 표 1개로 결과를 보고하고,
    (3) 둘의 차이를 해석한다. 예측이 틀린 것은 감점이 아니고, 잘 설명한 쪽이 점수를 받는다.

그래서 각 실험 모듈은 PREDICTION 상수를 가진다. **실행 전에 직접 채워 넣을 것** —
Recorder 가 stats.json 에 그대로 기록하므로 나중에 "그때 뭐라고 예측했더라"가 남는다.
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from cvpano import REPO_ROOT
from cvpano.config import PipelineConfig
from cvpano.describe import describe_keypoints
from cvpano.detect import detect_keypoints
from cvpano.imageio import Frame, load_frames
from cvpano.match import match_descriptors
from cvpano.stats import Recorder

__all__ = ["Context", "EXPERIMENT_IDS", "get_experiment", "features_of",
           "match_and_score", "import_test_pairs"]

# 실행 순서. run.py --exp all 이 이 순서대로 돈다.
EXPERIMENT_IDS = ["e1a", "e1b", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9"]

_MODULES = {
    "e1a": "e1a_detector", "e1b": "e1b_descriptor", "e2": "e2_ratio",
    "e3": "e3_homography", "e4": "e4_ransac", "e5": "e5_warp",
    "e6": "e6_blend", "e7": "e7_interval", "e8": "e8_reference",
    "e9": "e9_parallax",
}


def get_experiment(exp_id: str) -> Callable[["Context"], Recorder]:
    if exp_id not in _MODULES:
        raise KeyError(f"알 수 없는 실험: {exp_id!r}. 가능: {', '.join(EXPERIMENT_IDS)}")
    return importlib.import_module(f"experiments.{_MODULES[exp_id]}").run


def import_test_pairs():
    """교수님이 제공한 test_pairs.py 를 상위 폴더에서 불러온다 (수정·복사하지 않는다)."""
    path = str(REPO_ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)
    try:
        return importlib.import_module("test_pairs")
    except ImportError as exc:
        raise ImportError(
            f"test_pairs.py 를 찾을 수 없습니다 ({REPO_ROOT} 에 있어야 합니다).\n"
            f"  E1a·E1b 는 이 파일의 downscaled_copy / rotated_copy / correct_matches 로 채점합니다."
        ) from exc


# ──────────────────────────────── 실행 맥락 ────────────────────────────────
@dataclass
class Context:
    """run.py 가 만들어 각 실험에 넘기는 공통 입력."""

    base_cfg: PipelineConfig
    frames_dir: Path
    frames2_dir: Path
    checkpoints_path: Path
    out_root: Path
    checkpoints2_path: Optional[Path] = None
    seed: int = 0
    limit: Optional[int] = None
    use_cache: bool = True
    verbose: bool = True
    synthetic: bool = False
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    # ── 프레임 ──
    def frames(self, which: str = "set1") -> list[Frame]:
        """which = "set1" | "set2". 결과를 메모리에 들고 있어 실험마다 다시 안 읽는다."""
        if which in self._cache:
            return self._cache[which]
        if self.synthetic:
            from tools.synthetic import synthetic_frames
            n = self.limit or 5
            fr, truth = synthetic_frames(n=n, size=(640, 360),
                                         sweep_deg=24.0 if which == "set2" else 55.0,
                                         seed=0 if which == "set1" else 7)
            self._cache["truth"] = truth
            self._cache[which] = fr
            return fr
        directory = self.frames_dir if which == "set1" else self.frames2_dir
        fr = load_frames(directory, limit=self.limit)
        self._cache[which] = fr
        return fr

    def truth(self) -> Optional[list[np.ndarray]]:
        """합성 모드에서만 존재하는 정답 쌍별 호모그래피."""
        return self._cache.get("truth")

    def reference_frame(self, which: str = "set1") -> Frame:
        """E1a·E1b·E5 처럼 '한 장'만 필요한 실험이 쓰는 기준 프레임 (가운데)."""
        fr = self.frames(which)
        return fr[len(fr) // 2]

    # ── 체크포인트 ──
    def checkpoints(self, which: str = "set1") -> dict[str, np.ndarray]:
        """{"0-1": (N,4) 배열, ...}. 없으면 안내와 함께 예외.

        ★ Set 2 를 따로 받는 이유 (E9 의 전제)
            E9 는 자동 매칭 대응점만으로는 **실패를 측정할 수 없다**. 자동 대응점은
            화면 대부분을 차지하는 먼 배경에 쏠려 있고, RANSAC 이 찾는 해도 바로 그
            배경 평면이기 때문이다. 그래서 배경 위에서 재면 Set 2 의 오차가 Set 1 보다
            오히려 **작게** 나온다(실제로 그랬다: 0.71 px vs 1.53 px). 가까운 물체 위에
            손으로 찍은 점이 있어야만 시차가 수치로 드러난다.
        """
        import json
        path = self.checkpoints_path if which == "set1" else self.checkpoints2_path
        directory = self.frames_dir if which == "set1" else self.frames2_dir
        if path is None or not path.exists():
            raise FileNotFoundError(
                f"{which} 체크포인트 파일이 없습니다: {path}\n"
                f"  명세 2.3절대로 인접 쌍마다 같은 지점 5곳을 손으로 골라야 합니다.\n"
                f"  입력 도구:  python tools/pick_points.py "
                f"--frames {directory} --out {path}"
            )
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {k: np.asarray(v, np.float64).reshape(-1, 4) for k, v in raw.items()}

    # ── 기록기 ──
    def recorder(self, exp_id: str, description: str = "", prediction: str = "",
                 config: Any = None) -> Recorder:
        return Recorder(exp_id, out_root=self.out_root, seed=self.seed,
                        config=config if config is not None else self.base_cfg,
                        description=description, prediction=prediction)

    # ── 쌍 추정 건전성 ──
    def check_pairs(self, pairs: list, rec=None, need: float = 0.5) -> None:
        """쌍별 호모그래피가 충분히 성공했는지 확인한다. 실패하면 **시끄럽게** 막는다.

        왜 필요한가 — 실제로 밟은 사고:
            추정이 전부 실패하면 H 가 전부 None 이 되고, 체이닝은 기준 프레임만
            항등 행렬로 남긴다. 그러면 캔버스가 **프레임 한 장 크기**로 나오고
            면적 확대율이 1.00배라 E5 가 '구멍 0개' 라는 **그럴듯하지만 무의미한 표**를
            조용히 뱉는다. 그 숫자가 보고서에 들어가면 치명적이다.

        need : 성공해야 할 쌍의 최소 비율 (기본 절반)
        """
        n = len(pairs)
        ok = [i for i, p in enumerate(pairs) if getattr(p, "H", None) is not None]
        bad = [i for i in range(n) if i not in set(ok)]
        if rec is not None:
            rec.set("쌍_추정_성공", f"{len(ok)}/{n}")
            if bad:
                rec.set("쌍_추정_실패_인덱스", bad)
        if n and bad:
            self.say(f"  ⚠ 쌍 추정 실패 {len(bad)}/{n}개: {bad}")
        if n == 0 or len(ok) < max(1, int(np.ceil(need * n))):
            raise RuntimeError(
                f"쌍별 호모그래피 추정이 대부분 실패했습니다 ({len(ok)}/{n} 성공).\n"
                f"  이 상태로 체이닝하면 캔버스가 프레임 한 장 크기로 나와\n"
                f"  '구멍 0개' 같은 그럴듯하지만 무의미한 숫자가 생깁니다. 중단합니다.\n"
                f"  확인할 것:\n"
                f"    1) 인접 프레임 겹침이 충분한가 (extract_frames.py 의 summary.json)\n"
                f"    2) 디스크립터 설정 — 강의 기준선(16×16 고정 창)은 스케일 변화에\n"
                f"       취약합니다. --exp e1b 로 확인하고, 다른 실험에는\n"
                f"       descriptor=dict(scale_adaptive_window=True) 를 기준으로 쓰세요.\n"
                f"    3) python run.py --selftest 로 배관이 정상인지"
            )

    def say(self, msg: str) -> None:
        if self.verbose:
            print(msg)


# ──────────────────────────────── 공통 헬퍼 ────────────────────────────────
def features_of(gray: np.ndarray, cfg: PipelineConfig):
    """임의의 그레이 영상에서 (키포인트, 디스크립터). 캐시를 쓰지 않는다.

    E1a·E1b 는 축소/회전 사본을 즉석에서 만들므로 캐시 키가 의미 없다.
    """
    kp = detect_keypoints(gray, cfg.detector)
    return describe_keypoints(gray, kp, cfg.descriptor)


def match_and_score(gray_a: np.ndarray, gray_b: np.ndarray, T: np.ndarray,
                    cfg: PipelineConfig, tol: float = 2.0) -> dict:
    """정답 변환 T 를 아는 두 영상에서 매칭 품질을 잰다 (E1a·E1b 의 공통 측정).

    test_pairs.correct_matches 로 채점한다 — 교수님이 주신 채점기를 그대로 쓴다.

    반환: n_kp_a, n_kp_b, n_matches, n_correct, precision
    """
    tp = import_test_pairs()
    kp_a, da = features_of(gray_a, cfg)
    kp_b, db = features_of(gray_b, cfg)
    if len(kp_a) == 0 or len(kp_b) == 0:
        return {"n_kp_a": len(kp_a), "n_kp_b": len(kp_b), "n_matches": 0,
                "n_correct": 0, "precision": 0.0}

    matches, _ = match_descriptors(da, db, cfg.matcher)
    matches = np.asarray(matches, int).reshape(-1, 2)
    if len(matches) == 0:
        return {"n_kp_a": len(kp_a), "n_kp_b": len(kp_b), "n_matches": 0,
                "n_correct": 0, "precision": 0.0}

    ok = tp.correct_matches(kp_a.xy, kp_b.xy, matches, T, tol=tol)
    return {"n_kp_a": len(kp_a), "n_kp_b": len(kp_b), "n_matches": int(len(matches)),
            "n_correct": int(ok.sum()), "precision": round(float(ok.mean()), 4)}


def pair_correspondences(frames: list[Frame], cfg: PipelineConfig,
                         use_cache: bool = True) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """인접 쌍마다 매칭된 대응 좌표 (src, dst) 를 뽑는다.

    E3·E4 처럼 **RANSAC 설정만 여러 번 바꾸는** 실험을 위한 것이다.
    검출·기술·매칭은 설정이 같으므로 한 번만 하고 RANSAC 만 반복하면
    실험 시간이 수십 배 줄어든다.

    반환: [("0-1", src (N,2), dst (N,2)), ...]  — 체크포인트 JSON 의 키와 같은 형식
    """
    from cvpano.pipeline import extract_features, match_pair

    feats = [extract_features(f, cfg, use_cache) for f in frames]
    out = []
    for i in range(len(frames) - 1):
        (kp_a, da), (kp_b, db) = feats[i], feats[i + 1]
        _m, src, dst = match_pair(kp_a, da, kp_b, db, cfg)
        out.append((f"{i}-{i+1}", src, dst))
    return out
