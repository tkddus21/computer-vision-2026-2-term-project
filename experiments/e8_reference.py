"""E8 — 기준 프레임: 첫 번째 vs 가운데.

지표: 끝 프레임의 면적 확대율, 캔버스 크기 (명세 2.3절).

평면 파노라마에서 기준에서 θ 만큼 떨어진 프레임은 대략 1/cos²θ 배로 늘어난다.
기준을 가운데로 옮기면 최대 각거리가 절반이 되므로 최대 확대율이 크게 줄고
캔버스도 작아진다 — 그것이 가설이다.
"""
from __future__ import annotations

import numpy as np

from cvpano import figures
from cvpano.canvas import area_stretch, canvas_bounds, canvas_transform
from cvpano.chain import chain_homographies, choose_reference
from cvpano.imageio import save_image
from cvpano.pipeline import compose, estimate_pairwise
from cvpano.stats import Recorder
from experiments import Context, pair_correspondences
from experiments._chainerr import chain_consistency

DESCRIPTION = "기준 프레임을 첫 번째 / 가운데로 둘 때의 면적 왜곡과 캔버스 크기"

# ★ 실행 전에 채울 것. 예: "75° 스윕에서 기준을 첫 프레임으로 두면 마지막 프레임이
#   1/cos²(75°) ≈ 15배로 늘어나고, 가운데로 두면 양 끝이 1/cos²(37.5°) ≈ 1.6배에
#   그쳐 캔버스 면적이 몇 배 줄 것이다."
PREDICTION = (
    "기준을 처음(first) 프레임으로 두면 마지막 프레임의 면적 확대율이 **수십~수천 배**로 "
    "폭주하고 캔버스가 수십 Mpx 가 될 것이다. 가운데(middle)로 옮기면 양쪽 끝이 스윕의 "
    "절반씩만 떨어지므로 최대 확대율이 **대략 제곱근 수준**으로 줄어들 것이다. "
    "★ 더 강한 주장을 하나 한다: 스윕이 90° 에 가까워지면 first 기준은 **수학적으로 "
    "불가능**해진다. 평면 투영에서 시선이 기준 광축과 90° 를 이루면 그 점은 무한원으로 "
    "날아가는데, 끝 프레임의 **바깥 모서리**는 프레임 중심보다 HFOV 의 절반만큼 더 나가 "
    "있기 때문이다. 내 촬영은 스윕 55°, HFOV 약 70° 이므로 바깥 모서리가 "
    "55 + 35 = 90° 에 **아슬아슬하게 닿는다** → first 기준에서 캔버스가 비정상적으로 "
    "커지거나 max_canvas_pixels 상한에 걸릴 것이다. middle 기준에서는 "
    "27.5 + 35 = 62.5° 로 충분히 여유가 있다. 7강 p.25 'Virtual camera rotations'. "
    "[근거: 합성 스윕 사전 실행 기준(55° 스윕) — first 는 최대 확대 15,421배 / 60.0 Mpx, "
    "middle 은 3.53배 / 1.8 Mpx]"
)


def run(ctx: Context) -> Recorder:
    rec = ctx.recorder("e8", DESCRIPTION, PREDICTION)
    frames = ctx.frames()
    sizes = [f.shape for f in frames]

    # 검출·매칭·RANSAC 은 기준 선택과 무관하다 → 한 번만 하고 재사용
    pairs = estimate_pairwise(frames, ctx.base_cfg, ctx.use_cache, lambda m: None)
    ctx.check_pairs(pairs, rec)
    corr = pair_correspondences(frames, ctx.base_cfg, ctx.use_cache)

    for mode in ("first", "middle"):
        ref = choose_reference(len(frames), mode)
        H_to_ref = chain_homographies([p.H for p in pairs], ref)
        stretch = [None if H is None else area_stretch(H, w, h)
                   for H, (h, w) in zip(H_to_ref, sizes)]
        finite = [s for s in stretch if s is not None and np.isfinite(s)]
        plan = canvas_transform(canvas_bounds(H_to_ref, sizes), ctx.base_cfg.max_canvas_pixels)
        errs = [e for e in chain_consistency(pairs, H_to_ref, corr) if np.isfinite(e)]

        rec.add_row(reference=mode, reference_index=ref,
                    first_frame_stretch=round(stretch[0], 3) if stretch[0] else None,
                    last_frame_stretch=round(stretch[-1], 3) if stretch[-1] else None,
                    max_stretch=round(max(finite), 3) if finite else None,
                    mean_stretch=round(float(np.mean(finite)), 3) if finite else None,
                    max_chain_error_px=round(max(errs), 3) if errs else None,
                    **plan.as_row())
        ctx.say(f"  [{mode}] 기준={ref}, 최대 면적 확대 "
                f"{max(finite) if finite else float('nan'):.2f}배, "
                f"캔버스 {plan.width}×{plan.height} ({plan.width*plan.height/1e6:.1f} Mpx)")

        # 프레임별 면적 확대율 곡선 — 보고서에 바로 쓸 그림
        figures.lines(list(range(len(frames))),
                      {f"기준={mode}": [s if s is not None else np.nan for s in stretch]},
                      rec.figure_path(f"stretch_{mode}"),
                      title=f"E8 프레임별 면적 확대율 (기준 {mode})",
                      xlabel="프레임 번호", ylabel="면적 확대율 (배)")

        if ctx.base_cfg.max_canvas_pixels and plan.width * plan.height < 40_000_000:
            pano, _mask, _rows, _g = compose(frames, H_to_ref, plan, ctx.base_cfg, ref,
                                             lambda m: None)
            if pano is not None:
                save_image(rec.image_path(f"panorama_{mode}"), pano)

    rows = rec.rows
    figures.grouped_bar([r["reference"] for r in rows],
                        {"최대 면적 확대율": [r["max_stretch"] or 0 for r in rows],
                         "캔버스 Mpx": [r["canvas_mpx"] for r in rows]},
                        rec.figure_path("compare"),
                        title="E8 기준 프레임 선택의 영향", xlabel="기준 프레임")
    rec.print_table(["reference", "reference_index", "first_frame_stretch",
                     "last_frame_stretch", "max_stretch", "canvas_w", "canvas_h", "canvas_mpx"])
    return rec
