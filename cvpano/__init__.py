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

from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PKG_DIR.parent              # term_project/
REPO_ROOT = PROJECT_DIR.parent            # 실습/  (extract_frames.py, test_pairs.py 가 있는 곳)

__all__ = ["PKG_DIR", "PROJECT_DIR", "REPO_ROOT"]
