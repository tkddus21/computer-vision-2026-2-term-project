"""E6 — 블렌딩: α 띠 폭 0 / 10 / 50 / 200 px / 겹침 전체.

명세: "겹침을 α·I₁ + (1−α)·I₂ 로 섞되, α 는 겹침의 **중앙**을 중심으로 하는 띠를
      가로지르며 1에서 0으로 선형 감소. 띠 폭 0(하드 심) / 10 / 50 / 200 과
      수업에서 한 겹침 전체를 비교 — 심 가시성과 고스팅."

지표
    seam_visibility : 겹침 영역의 그래디언트가 주변 대비 몇 배인가 (1에 가까울수록 안 보임)
    ghosting_rms    : 두 워핑 결과가 겹침에서 얼마나 다른가 — 정렬 오차 자체 (띠 폭과 무관)
    두 숫자를 함께 보면 "좁으면 심, 넓으면 고스팅"의 트레이드오프가 수치로 드러난다.
"""
from __future__ import annotations

import numpy as np

from cvpano import figures
from cvpano.blend import alpha_blend, ghosting_rms, seam_visibility
from cvpano.canvas import canvas_bounds, canvas_transform
from cvpano.chain import chain_homographies, choose_reference
from cvpano.imageio import save_image
from cvpano.pipeline import estimate_pairwise
from cvpano.stats import Recorder
from cvpano.warp import warp_image
from experiments import Context

DESCRIPTION = "α 띠 폭에 따른 심 가시성과 고스팅"

# ★ 실행 전에 채울 것. 예: "띠 폭 0 은 심 가시성이 가장 높고, 200px 와 겹침 전체는
#   심은 사라지지만 고스팅이 보일 것이다. 내 정렬 오차(E3 결과)가 1px 수준이면
#   50px 부근이 가장 보기 좋을 것."
PREDICTION = (
    "심 가시성은 띠 폭에 대해 **단조 감소**할 것이다 (0px 에서 최대, 겹침 전체에서 최소). "
    "반면 고스팅 RMS 는 띠 폭과 **무관하게 일정**할 것이다 — 이 지표는 겹침 영역에서 두 "
    "워핑 결과가 얼마나 다른지, 즉 **정렬 오차 자체**를 재는 값이라 섞는 방식과 무관하기 "
    "때문이다. 따라서 '띠를 넓히면 고스팅이 생긴다' 는 통념은 고스팅의 **원인**이 아니라 "
    "**가시화 정도**에 관한 것이고, 원인은 E3 가 재는 정렬 오차다. "
    "그러므로 최적 띠 폭은 내 정렬 오차에 달려 있다: E3 의 재투영 오차가 1px 수준이면 "
    "넓을수록 좋아 200px~겹침 전체가 최선이고, 3px 이상이면 넓은 띠에서 이중상이 눈에 보여 "
    "50px 부근이 균형점일 것이다. 7강 p.36 의 αI₁ + (1-α)I₂ 가 '언제 좋은가' 는 "
    "정렬 품질에 조건부라는 것이 E6 의 주장이다. "
    "[근거: 합성 스윕 사전 실행 기준 — 심 가시성 1.827(0px) → 1.734(200px), "
    "고스팅 0.02329 로 전 구간 동일]"
)

BANDS = [0.0, 10.0, 50.0, 200.0, None]      # None = 겹침 전체 (수업에서 한 방식)


def run(ctx: Context) -> Recorder:
    rec = ctx.recorder("e6", DESCRIPTION, PREDICTION)
    frames = ctx.frames()

    pairs = estimate_pairwise(frames, ctx.base_cfg, ctx.use_cache, lambda m: None)
    ctx.check_pairs(pairs, rec)
    ref = choose_reference(len(frames), ctx.base_cfg.reference)
    H_to_ref = chain_homographies([p.H for p in pairs], ref)
    sizes = [f.shape for f in frames]
    plan = canvas_transform(canvas_bounds(H_to_ref, sizes), ctx.base_cfg.max_canvas_pixels)

    # 겹침이 가장 큰 인접 쌍을 고른다
    warped: dict[int, object] = {}
    for j, H in enumerate(H_to_ref):
        if H is None:
            continue
        warped[j] = warp_image(frames[j].bgr.astype(np.float32) / 255.0,
                               plan.T @ H, plan.size, ctx.base_cfg.warp)

    best, best_overlap = None, -1
    for j in sorted(warped):
        if j + 1 in warped:
            n = int((warped[j].mask & warped[j + 1].mask).sum())
            if n > best_overlap:
                best, best_overlap = (j, j + 1), n
    if best is None or best_overlap <= 0:
        raise RuntimeError("겹치는 인접 쌍을 찾지 못했습니다 (호모그래피 추정 실패?).")

    ia, ib = best
    wa, wb = warped[ia], warped[ib]
    overlap = wa.mask & wb.mask
    ghost = ghosting_rms(wa.image, wb.image, overlap)
    rec.set("대상_쌍", f"{frames[ia].name}-{frames[ib].name}")
    rec.set("겹침_화소", best_overlap)
    rec.set("정렬_오차_RMS", round(ghost, 5))
    ctx.say(f"  대상 쌍 {frames[ia].name}-{frames[ib].name}, 겹침 {best_overlap:,}화소, "
            f"정렬 오차 RMS {ghost:.4f}")

    for band in BANDS:
        label = "겹침 전체" if band is None else f"{band:.0f} px"
        cfg = ctx.base_cfg.with_(blend=dict(band_px=band))
        blended, mask = alpha_blend(wa.image, wb.image, wa.mask, wb.mask, cfg.blend)
        vis = seam_visibility(blended, overlap)
        rec.add_row(band=label, band_px=band, seam_visibility=round(vis, 4),
                    ghosting_rms=round(ghost, 5), overlap_px=best_overlap)
        ctx.say(f"    띠 {label:>9s}: 심 가시성 {vis:.3f}")

        # 겹침 영역만 잘라 저장 — 보고서 그림으로 바로 쓸 수 있다
        ys, xs = np.nonzero(overlap)
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        name = "full" if band is None else f"{band:.0f}px"
        save_image(rec.image_path(f"overlap_{name}"), blended[y0:y1, x0:x1])

    labels = [r["band"] for r in rec.rows]
    figures.bar(labels, [r["seam_visibility"] for r in rec.rows],
                rec.figure_path("seam"), title="E6 띠 폭에 따른 심 가시성",
                xlabel="α 띠 폭", ylabel="겹침/주변 그래디언트 비 (1 = 안 보임)")
    rec.print_table(["band", "seam_visibility", "ghosting_rms", "overlap_px"])
    return rec
