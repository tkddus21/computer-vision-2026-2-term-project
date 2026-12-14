"""특징점·디스크립터 npz 캐시.

왜 필요한가: E2·E3·E4·E5·E6·E7·E8 은 **검출과 기술 결과가 똑같고** 그 뒤 단계만 바꾼다.
매번 SIFT 를 다시 돌리면 실험 한 바퀴에 수십 분이 더 걸린다. 캐시 키에
(프레임 식별자, DetectorConfig, DescriptorConfig)만 넣으면 안전하게 재사용할 수 있다.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import PROJECT_DIR
from .config import DescriptorConfig, DetectorConfig
from .detect import Keypoints

__all__ = ["cache_dir", "cache_key", "load", "store", "clear"]

_DEFAULT_DIR = PROJECT_DIR / "cache"
_enabled = True


def cache_dir() -> Path:
    _DEFAULT_DIR.mkdir(parents=True, exist_ok=True)
    return _DEFAULT_DIR


def set_enabled(flag: bool) -> None:
    """--no-cache 로 끌 수 있게."""
    global _enabled
    _enabled = bool(flag)


def cache_key(frame_id: str, det: DetectorConfig, desc: DescriptorConfig) -> str:
    blob = json.dumps({"frame": frame_id, "det": asdict(det), "desc": asdict(desc)},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:20]


def load(key: str) -> tuple[Keypoints, np.ndarray] | None:
    if not _enabled:
        return None
    path = cache_dir() / f"{key}.npz"
    if not path.exists():
        return None
    try:
        z = np.load(path)
        kp = Keypoints(z["xy"], z["scale"], z["response"], z["angle"], z["octave"])
        return kp, z["desc"]
    except Exception:
        path.unlink(missing_ok=True)        # 깨진 캐시는 조용히 버린다
        return None


def store(key: str, kp: Keypoints, desc: np.ndarray) -> None:
    if not _enabled:
        return
    np.savez_compressed(cache_dir() / f"{key}.npz", xy=kp.xy, scale=kp.scale,
                        response=kp.response, angle=kp.angle, octave=kp.octave,
                        desc=desc)


def clear() -> int:
    n = 0
    for p in cache_dir().glob("*.npz"):
        p.unlink()
        n += 1
    return n
