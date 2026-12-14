"""E9 — 시차: Set 2 에 같은 파이프라인을 돌려 **어디서 어떻게 깨지는지** 본다.

명세: "Set 2 가 스티칭에 실패하는 것은 예상된 결과다. 숨기지 말고 어떻게 실패하는지 분석하라."

왜 깨지는가 (2.4절에서 답해야 하는 질문)
    호모그래피는 두 영상이 (a) 순수 회전으로 찍혔거나 (b) 장면이 **한 평면**일 때만
    정확하다. Set 2 는 카메라 중심이 2~3 m 평행이동하므로 깊이가 다른 물체가
    서로 다르게 움직인다(시차). 한 장의 호모그래피로는 1 m 앞 물체와 먼 배경을
    **동시에** 맞출 수 없다.

관찰해야 할 증상
    1. 인라이어 비율 하락 — 근경과 원경 중 한쪽만 인라이어가 된다
    2. 재투영 오차 급증 (체크포인트를 찍었다면)
    3. 체인 누적 오차 폭증
    4. 블렌딩 결과에서 근경 물체의 이중상(고스팅)
    Set 1 과 같은 표로 나란히 놓으면 대비가 가장 선명하다.
"""
from __future__ import annotations

import numpy as np

from cvpano import figures
from cvpano.canvas import canvas_bounds, canvas_transform
from cvpano.chain import chain_homographies, choose_reference
from cvpano.imageio import save_image
from cvpano.homography import transfer_error
from cvpano.pipeline import build_panorama, estimate_pairwise
from cvpano.stats import Recorder
from experiments import Context, pair_correspondences
from experiments._chainerr import chain_consistency

DESCRIPTION = "Set 2(평행이동)에 같은 파이프라인 적용 — 어디서 어떻게 깨지는가"

# ★ 실행 전에 채울 것. 예: "근경 물체가 프레임을 많이 차지하는 쌍에서 인라이어 비율이
#   Set 1 의 절반 이하로 떨어지고, RANSAC 이 배경 평면만 맞춰 근경이 이중상으로 남을 것이다."
PREDICTION = (
    "Set 2(옆으로 걸으며 촬영)에서 **쌍별 인라이어 비율 자체는 Set 1 과 비슷하게 높게 "
    "유지될 것**으로 예측한다. 화면의 대부분을 차지하는 먼 배경이 하나의 평면처럼 "
    "행동해서 RANSAC 이 그 평면에 맞는 호모그래피를 찾아내기 때문이다. "
    "실패는 다른 곳에서 드러난다: 체크포인트 재투영 오차가 **가까운 물체 위에서만** "
    "크게 벌어질 것이다. 호모그래피는 단일 평면(또는 순수 회전) 가정이라 깊이가 다른 "
    "두 면을 동시에 맞출 자유도가 없고(7강 p.23: 8자유도), 카메라가 평행 이동하면 "
    "가까운 물체와 먼 배경의 화면상 이동량이 달라지기 때문이다. "
    "★ 따라서 E9 의 핵심 주장은 **'인라이어 수만 보면 실패를 놓친다'** 이다. "
    "배경 평면에 맞춘 해가 인라이어는 많이 모으지만 가까운 물체는 이중상으로 남는다. "
    "이것이 Set 1 에서 삼각대로 **순수 회전**을 지킨 이유이기도 하다 — 회전만 하면 "
    "깊이와 무관하게 모든 점이 같은 호모그래피를 따른다(7강 p.25). "
    "[근거: 순수 이론 예측 — Set 2 촬영이 아직 없어 실행 전이다. 체크포인트를 찍을 때 "
    "가까운 물체 위에 2~3곳을 반드시 포함해야 이 예측이 수치로 검증된다]"
)


def _run_set(ctx: Context, which: str, rec: Recorder) -> dict:
    frames = ctx.frames(which)
    pairs = estimate_pairwise(frames, ctx.base_cfg, ctx.use_cache, lambda m: None)
    ctx.check_pairs(pairs, rec)
    ref = choose_reference(len(frames), ctx.base_cfg.reference)
    H_to_ref = chain_homographies([p.H for p in pairs], ref)
    corr = pair_correspondences(frames, ctx.base_cfg, ctx.use_cache)
    errs = chain_consistency(pairs, H_to_ref, corr)

    for p, e in zip(pairs, errs):
        row = p.as_row()
        row["set"] = which
        row["chain_error_px"] = round(e, 3) if np.isfinite(e) else e
        rec.add_row(**row)

    ok = [p for p in pairs if p.ok]
    finite = [e for e in errs if np.isfinite(e)]
    stats = {
        "set": which, "n_frames": len(frames), "n_pairs": len(pairs),
        "n_pairs_ok": len(ok),
        "mean_inliers": round(float(np.mean([p.ransac.n_inliers for p in ok])), 1) if ok else 0,
        "mean_inlier_ratio": round(float(np.mean([p.ransac.inlier_ratio for p in ok])), 4) if ok else 0.0,
        "min_inlier_ratio": round(float(min(p.ransac.inlier_ratio for p in ok)), 4) if ok else 0.0,
        "mean_chain_error_px": round(float(np.mean(finite)), 3) if finite else None,
        "max_chain_error_px": round(max(finite), 3) if finite else None,
        "n_frames_unreachable": sum(h is None for h in H_to_ref),
    }
    ctx.say(f"  [{which}] 쌍 {len(ok)}/{len(pairs)} 성공, 평균 인라이어 비율 "
            f"{stats['mean_inlier_ratio']:.1%}, 체인 오차 평균 "
            f"{stats['mean_chain_error_px']} px")
    stats["_pairs"] = pairs
    return stats



def _checkpoint_errors(ctx: Context, which: str, pairs, rec: Recorder) -> dict | None:
    """손으로 찍은 체크포인트 5점의 쌍별 재투영 오차를 잰다.

    ★ 이 함수가 E9 의 핵심이다. 왜 자동 대응점으로는 안 되는가:
        RANSAC 이 찾아낸 H 는 화면을 지배하는 **먼 배경 평면**의 해다. 자동 매칭
        대응점도 같은 배경에 쏠려 있으므로, 그 위에서 오차를 재면 "배경을 배경의
        해로 평가" 하는 셈이라 Set 2 가 오히려 더 좋아 보인다. 실제로 그랬다.
        가까운 물체 위에 손으로 찍은 점만이 시차를 드러낸다.

    라벨이 없어도 되는 이유:
        어느 점이 의자인지 표시하지 않아도 된다. 배경 평면에 맞은 해 아래에서
        배경 점은 오차가 작고 근경 점은 크므로, 5점의 오차가 **이봉분포**로
        갈라진다. 그 갈라짐(최대/중앙값 비) 자체가 시차의 증거다. H 는 자동
        매칭으로 구했으니 체크포인트와 독립이고, 따라서 순환논증이 아니다.
    """
    try:
        cps = ctx.checkpoints(which)
    except FileNotFoundError as exc:
        rec.set(f"{which}_체크포인트_없음", str(exc))
        ctx.say(f"  ({which} 체크포인트 없음 — 근경 오차 측정을 건너뜁니다)")
        return None

    per_pair, all_err = [], []
    for i, p in enumerate(pairs):
        key = f"{i}-{i+1}"
        if key not in cps or p.H is None:
            continue
        pts = cps[key]
        err = transfer_error(p.H, pts[:, :2], pts[:, 2:])
        err = np.sort(np.asarray(err, float))
        all_err.extend(err.tolist())
        per_pair.append({
            "set": which, "pair": key,
            "n_points": int(err.size),
            "median_px": round(float(np.median(err)), 3),
            "max_px": round(float(err.max()), 3),
            "spread": round(float(err.max() / max(float(np.median(err)), 1e-9)), 1),
            "errors_px": [round(float(e), 2) for e in err],
        })

    if not per_pair:
        return None
    a = np.asarray(all_err, float)
    # 작은 절반 = 배경 위 점, 큰 절반 = 근경 위 점으로 본다 (라벨 없이 분리)
    lo = a[a <= np.median(a)]
    hi = a[a > np.median(a)]
    summary = {
        "set": which, "n_pairs": len(per_pair), "n_points": int(a.size),
        "median_px": round(float(np.median(a)), 3),
        "p90_px": round(float(np.percentile(a, 90)), 3),
        "max_px": round(float(a.max()), 3),
        "lower_half_median_px": round(float(np.median(lo)), 3),
        "upper_half_median_px": round(float(np.median(hi)), 3) if hi.size else None,
        "bimodality": round(float(np.median(hi) / max(float(np.median(lo)), 1e-9)), 1)
        if hi.size else None,
    }
    for row in per_pair:
        rec.add_row(**{**row, "kind": "checkpoint"})
    ctx.say(f"  [{which}] 체크포인트 재투영 오차 "
            f"중앙값 {summary['median_px']} px, 최대 {summary['max_px']} px, "
            f"하위절반 {summary['lower_half_median_px']} / 상위절반 "
            f"{summary['upper_half_median_px']} px "
            f"(= {summary['bimodality']}배)")
    return summary


def run(ctx: Context) -> Recorder:
    rec = ctx.recorder("e9", DESCRIPTION, PREDICTION)

    set1 = _run_set(ctx, "set1", rec)
    try:
        set2 = _run_set(ctx, "set2", rec)
    except FileNotFoundError as exc:
        rec.set("오류", str(exc))
        ctx.say(f"  ✗ Set 2 프레임을 찾을 수 없습니다:\n{exc}")
        rec.print_table(["set", "pair", "n_matches", "n_inliers", "inlier_ratio", "ok"])
        return rec

    # ★ 체크포인트 위 재투영 오차 — 자동 대응점이 놓치는 실패를 여기서 잡는다
    cp1 = _checkpoint_errors(ctx, "set1", set1.pop("_pairs"), rec)
    cp2 = _checkpoint_errors(ctx, "set2", set2.pop("_pairs"), rec)
    if cp1 and cp2:
        rec.set("체크포인트_재투영", {"set1": cp1, "set2": cp2})
        contrast = cp2["median_px"] / max(cp1["median_px"], 1e-9)
        rec.set("근경_오차_배율_set2_대_set1", round(float(contrast), 1))
        ctx.say(f"  → 체크포인트 오차 중앙값은 Set 2 가 Set 1 의 {contrast:.1f}배")
        figures.grouped_bar(
            ["오차 중앙값 (px)", "하위 절반 (배경)", "상위 절반 (근경)"],
            {"Set 1": [cp1["median_px"], cp1["lower_half_median_px"],
                       cp1["upper_half_median_px"] or 0],
             "Set 2": [cp2["median_px"], cp2["lower_half_median_px"],
                       cp2["upper_half_median_px"] or 0]},
            rec.figure_path("checkpoint_error"),
            title="E9 체크포인트 재투영 오차 — 배경은 맞고 근경만 틀린다",
            ylabel="재투영 오차 (px)")

    rec.set("비교", {"set1": set1, "set2": set2})
    drop = (1.0 - set2["mean_inlier_ratio"] / set1["mean_inlier_ratio"]) \
        if set1["mean_inlier_ratio"] else float("nan")
    rec.set("인라이어_비율_하락", round(float(drop), 4))
    ctx.say(f"  → Set 2 의 인라이어 비율은 Set 1 대비 {drop:.0%} 하락")

    # Set 2 파노라마를 저장한다 — '어떻게' 깨지는지는 그림이 가장 잘 보여준다
    try:
        res = build_panorama(ctx.frames("set2"), ctx.base_cfg, ctx.use_cache,
                             verbose=False, compose_image=True)
        if res.panorama is not None:
            save_image(rec.image_path("set2_panorama"), res.panorama)
            rec.set("set2_파노라마_요약", res.summary())
    except Exception as exc:                      # 깨지는 것이 예상된 결과다
        rec.set("set2_합성_실패", f"{type(exc).__name__}: {exc}")
        ctx.say(f"  (Set 2 합성 실패 — 예상된 결과이며 기록에 남깁니다: {exc})")

    figures.grouped_bar(
        ["평균 인라이어 비율", "평균 체인 오차 (px)"],
        {"Set 1": [set1["mean_inlier_ratio"], set1["mean_chain_error_px"] or 0],
         "Set 2": [set2["mean_inlier_ratio"], set2["mean_chain_error_px"] or 0]},
        rec.figure_path("set1_vs_set2"), title="E9 Set 1 vs Set 2")

    # 체크포인트 행(kind="checkpoint")도 set="set2" 라서 함께 걸린다. 그 행에는
    # inlier_ratio 가 없으므로 쌍별 행만 골라야 한다 (실제로 KeyError 를 냈다).
    s2 = [r for r in rec.rows
          if r.get("set") == "set2" and r.get("kind") != "checkpoint"]
    if s2:
        figures.lines(list(range(len(s2))),
                      {"인라이어 비율": [r["inlier_ratio"] for r in s2]},
                      rec.figure_path("set2_per_pair"),
                      title="E9 Set 2 쌍별 인라이어 비율 (어디서 깨지는가)",
                      xlabel="쌍 번호", ylabel="인라이어 비율")

    rec.print_table(["set", "pair", "n_matches", "n_inliers", "inlier_ratio",
                     "chain_error_px", "ok"])
    return rec
