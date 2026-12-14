"""E7 — 프레임 간격: 5 / 15 / 30 / 60 프레임마다.

지표: 쌍당 인라이어 수, 마지막 프레임에서의 누적 오차 (명세 2.3절).

두 힘이 반대로 작용한다
    간격이 좁다 → 쌍당 겹침이 커서 인라이어가 많지만, 프레임이 많아 **체인이 길어져**
                  누적 드리프트가 쌓인다
    간격이 넓다 → 체인은 짧지만 쌍당 겹침이 줄어 인라이어가 감소하고 각 H 가 부정확해진다

프레임 소스
    extract_frames.py --every N 으로 따로 뽑은 폴더(data/set1_every5 등)가 있으면 그것을 쓴다.
    없으면 기본 폴더를 다시 솎아 쓰는데, 기본 폴더는 이미 겹침 기준으로 선별된 것이라
    "원본 영상에서 N프레임마다"와 같지 않다. 그 경우 경고를 남기고 통계에도 기록한다.
"""
from __future__ import annotations

import numpy as np

from cvpano import figures
from cvpano.canvas import canvas_bounds, canvas_transform
from cvpano.chain import chain_homographies, choose_reference
from cvpano.imageio import load_frames
from cvpano.pipeline import estimate_pairwise
from cvpano.stats import Recorder
from experiments import Context, pair_correspondences
from experiments._chainerr import chain_consistency

DESCRIPTION = "프레임 간격에 따른 쌍당 인라이어 수와 마지막 프레임의 누적 오차"

# ★ 실행 전에 채울 것. 예: "간격 5는 체인이 길어 누적 오차가 가장 클 것이고,
#   간격 60은 쌍당 인라이어가 가장 적을 것이다. 내 스윕(75°/13초)에서는 간격 60에서도
#   겹침이 80% 넘게 남아 인라이어가 크게 떨어지지 않을 수 있다."
PREDICTION = (
    "프레임 간격이 커질수록 인접 쌍의 겹침이 줄어 쌍별 인라이어 수는 단조 감소하고, "
    "간격 60 부근에서는 겹침 부족으로 일부 쌍의 추정이 실패할 것이다. "
    "★ 마지막 프레임의 누적 오차는 **단조가 아니라 U자 모양**일 것으로 예측한다. "
    "간격이 작으면 쌍 하나하나는 정확하지만 기준 프레임까지 곱해야 할 호모그래피가 많아져 "
    "작은 오차가 여러 번 누적되고, 간격이 크면 쌍 수는 적지만 쌍 하나하나가 부정확해진다. "
    "두 효과가 반대 방향이므로 누적 오차를 최소로 만드는 **중간 간격이 존재**할 것이다. "
    "515 프레임 / 30fps 짜리 내 Set 1 에서는 간격 15~30 부근이 최소일 것으로 본다. "
    "[근거: 순수 이론 예측 — 체인 길이와 쌍별 정확도의 상충. 실제 간격별 폴더는 "
    "extract_frames.py --every N 으로 따로 뽑아야 하므로 아직 실행 전이다]"
)

INTERVALS = [5, 15, 30, 60]


def _frames_for(ctx: Context, every: int):
    """전용 폴더가 있으면 그것을, 없으면 기본 폴더를 솎아서."""
    candidate = ctx.frames_dir.parent / f"{ctx.frames_dir.name}_every{every}"
    if candidate.is_dir():
        return load_frames(candidate, limit=ctx.limit), str(candidate), True
    base = ctx.frames()
    step = max(1, every // 15)              # 기본 폴더가 이미 성긴 것을 감안한 근사
    return base[::step], f"{ctx.frames_dir} (step {step} 근사)", False


def run(ctx: Context) -> Recorder:
    rec = ctx.recorder("e7", DESCRIPTION, PREDICTION)
    approximated = []

    for every in INTERVALS:
        frames, source, exact = _frames_for(ctx, every)
        if not exact:
            approximated.append(every)
        if len(frames) < 3:
            ctx.say(f"  [간격 {every}] 프레임 {len(frames)}장뿐 — 건너뜀")
            rec.add_row(interval=every, source=source, exact=exact,
                        n_frames=len(frames), note="프레임 부족")
            continue

        ctx.say(f"  [간격 {every}] 프레임 {len(frames)}장  ({source})")
        pairs = estimate_pairwise(frames, ctx.base_cfg, ctx.use_cache, lambda m: None)
        ctx.check_pairs(pairs, rec)
        ref = choose_reference(len(frames), ctx.base_cfg.reference)
        H_to_ref = chain_homographies([p.H for p in pairs], ref)
        corr = pair_correspondences(frames, ctx.base_cfg, ctx.use_cache)
        errs = chain_consistency(pairs, H_to_ref, corr)

        ok = [p for p in pairs if p.ok]
        finite = [e for e in errs if np.isfinite(e)]
        last = next((e for e in reversed(errs) if np.isfinite(e)), float("nan"))

        canvas = None
        if any(h is not None for h in H_to_ref):
            plan = canvas_transform(canvas_bounds(H_to_ref, [f.shape for f in frames]),
                                    ctx.base_cfg.max_canvas_pixels)
            canvas = plan.as_row()

        rec.add_row(interval=every, source=source, exact=exact, n_frames=len(frames),
                    n_pairs=len(pairs), n_pairs_ok=len(ok),
                    mean_inliers=round(float(np.mean([p.ransac.n_inliers for p in ok])), 1) if ok else 0,
                    min_inliers=int(min(p.ransac.n_inliers for p in ok)) if ok else 0,
                    mean_inlier_ratio=round(float(np.mean([p.ransac.inlier_ratio for p in ok])), 4) if ok else 0.0,
                    last_frame_error_px=round(last, 3) if np.isfinite(last) else last,
                    max_chain_error_px=round(max(finite), 3) if finite else float("nan"),
                    **(canvas or {}))
        ctx.say(f"    쌍 {len(ok)}/{len(pairs)} 성공, 평균 인라이어 "
                f"{np.mean([p.ransac.n_inliers for p in ok]) if ok else 0:.0f}, "
                f"마지막 링크 누적 오차 {last:.2f} px")

    if approximated:
        msg = (f"간격 {approximated} 은 전용 폴더가 없어 기본 폴더를 솎아 근사했습니다. "
               f"정확히 하려면: python extract_frames.py set1.mp4 --every N "
               f"-o data/set1_frames_everyN")
        rec.set("경고", msg)
        ctx.say(f"  ⚠ {msg}")

    rows = [r for r in rec.rows if "mean_inliers" in r]
    if rows:
        x = [r["interval"] for r in rows]
        figures.lines(x, {"평균 인라이어": [r["mean_inliers"] for r in rows]},
                      rec.figure_path("inliers"), title="E7 프레임 간격별 쌍당 인라이어 수",
                      xlabel="프레임 간격", ylabel="인라이어 수")
        figures.lines(x, {"마지막 프레임 누적 오차": [r["last_frame_error_px"] for r in rows]},
                      rec.figure_path("drift"), title="E7 프레임 간격별 누적 오차",
                      xlabel="프레임 간격", ylabel="기준 좌표계 오차 (px)")
    rec.print_table(["interval", "n_frames", "n_pairs_ok", "mean_inliers",
                     "last_frame_error_px", "canvas_w", "canvas_h"])
    return rec
