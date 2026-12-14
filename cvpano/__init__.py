"""cvpano — 직접 구현한 파노라마 스티칭 파이프라인.

단계마다 함수 하나 (명세 3절):
    검출   cvpano.detect     harris / sift_detect
    기술   cvpano.describe   sift_descriptor
    매칭   cvpano.match      match_descriptors
    호모그래피 cvpano.homography  dlt / ransac_homography
    체이닝 cvpano.chain      chain_homographies
    워핑   cvpano.warp       inverse_warp / forward_warp
    블렌딩 cvpano.blend      alpha_blend
"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import NoReturn

PKG_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PKG_DIR.parent              # term_project/
REPO_ROOT = PROJECT_DIR.parent            # 실습/  (extract_frames.py, test_pairs.py 가 있는 곳)

__all__ = ["todo", "NotYetImplemented", "PKG_DIR", "PROJECT_DIR", "REPO_ROOT"]


class NotYetImplemented(NotImplementedError):
    """아직 채우지 않은 스텁을 호출했을 때."""

    def __init__(self, where: str, hint: str = ""):
        self.where = where
        self.hint = hint
        msg = f"{where} 이(가) 아직 비어 있습니다."
        if hint:
            msg += f"\n  → {hint}"
        super().__init__(msg)


def todo(hint: str = "") -> NoReturn:
    """스텁 본문에서 호출한다. 호출한 함수의 이름을 담아 NotYetImplemented를 던진다.

    run.py 가 이 예외를 잡아 '어느 함수를 채워야 하는지'를 안내한다.
    """
    frame = inspect.stack()[1]
    module = inspect.getmodule(frame.frame)
    mod_name = module.__name__ if module else "?"
    raise NotYetImplemented(f"{mod_name}.{frame.function}()", hint)
