"""E2 — 비율 검정: off / 0.6 / 0.75 / 0.9.

지표: 매칭 수, 인라이어 비율, 필요한 RANSAC 반복 수.

"필요한 반복 수"는 실제로 돌린 횟수가 아니라 이론값이다:
    N = log(1−p) / log(1 − w⁴),  p = 0.99
비율 검정을 조이면 매칭 수는 줄지만 인라이어 비율 w 가 올라가고,
w 는 4제곱으로 들어가므로 N 이 급격히 작아진다 — 이게 E2 의 핵심이다.
"""
from __future__ import annotations

import numpy as np

from cvpano import figures
from cvpano.homography import iterations_needed
from cvpano.pipeline import estimate_pairwise
from cvpano.stats import Recorder
from experiments import Context

DESCRIPTION = "비율 검정 임계값에 따른 매칭 수 · 인라이어 비율 · 필요한 RANSAC 반복 수"

# ★ 실행 전에 채울 것. 예: "0.9 는 오매칭이 많아 인라이어 비율이 낮고 필요한 반복 수가
#   수백이 될 것이다. 0.6 은 매칭 수가 너무 줄어 일부 쌍에서 4개 미만이 될 수 있다.
#   0.75 가 균형점일 것."
PREDICTION = (
    "비율 임계를 0.6 → 0.75 → 0.9 로 완화할수록 매칭 수는 단조 증가하고 인라이어 비율 w 는 "
    "단조 감소할 것이다. 핵심은 **필요한 RANSAC 반복 수 N 이 비선형으로 폭증**한다는 점이다: "
    "N = log(1-p) / log(1 - w^4) 에서 w 가 4제곱으로 들어가므로, w 가 0.75 에서 0.4 로 "
    "절반 가까이 떨어지면 N 은 수십에서 수백으로 한 자릿수가 뛴다. "
    "0.6 은 매칭 수가 과하게 줄어 일부 쌍에서 4개 미만이 되어 호모그래피 추정 자체가 "
    "실패할 위험이 있고, 0.75 가 균형점일 것이다. "
    "7강 p.64 가 RANSAC 의 단점으로 든 'Parameters to tune' 이 여기서 매칭 단계의 "
    "파라미터와 연쇄된다는 것이 E2 의 요점이다. "
    "[근거: 합성 스윕 사전 실행 기준 — 0.6 에서 13회, 0.75 에서 20~33회, 0.9 에서 96~200회]"
)

RATIOS = [None, 0.6, 0.75, 0.9]


def run(ctx: Context) -> Recorder:
    rec = ctx.recorder("e2", DESCRIPTION, PREDICTION)
    frames = ctx.frames()

    summary = []
    for ratio in RATIOS:
        label = "off" if ratio is None else f"{ratio}"
        cfg = ctx.base_cfg.with_(matcher=dict(ratio=ratio))
        ctx.say(f"  [비율 {label}]")
        pairs = estimate_pairwise(frames, cfg, ctx.use_cache, lambda m: None)
        ctx.check_pairs(pairs, rec)

        for p in pairs:
            r = p.as_row()
            rec.add_row(ratio=label, **r)

        ok = [p for p in pairs if p.ok]
        n_matches = float(np.mean([p.n_matches for p in pairs]))
        w = float(np.mean([p.ransac.inlier_ratio for p in ok])) if ok else 0.0
        need = iterations_needed(w)
        summary.append({"ratio": label, "mean_matches": n_matches,
                        "mean_inlier_ratio": w, "iterations_needed": need,
                        "pairs_ok": len(ok), "pairs_total": len(pairs)})
        ctx.say(f"    평균 매칭 {n_matches:.0f},  평균 인라이어 비율 {w:.1%},  "
                f"필요 반복 {need:.0f},  성공 쌍 {len(ok)}/{len(pairs)}")

    rec.set("요약", summary)
    labels = [s["ratio"] for s in summary]
    figures.grouped_bar(labels,
                        {"평균 매칭 수": [s["mean_matches"] for s in summary]},
                        rec.figure_path("matches"),
                        title="E2 비율 검정에 따른 매칭 수", xlabel="비율 임계값",
                        ylabel="쌍당 평균 매칭 수")
    figures.lines(labels,
                  {"인라이어 비율": [s["mean_inlier_ratio"] for s in summary]},
                  rec.figure_path("inlier_ratio"),
                  title="E2 비율 검정에 따른 인라이어 비율", xlabel="비율 임계값",
                  ylabel="평균 인라이어 비율")
    finite = [min(s["iterations_needed"], 1e6) for s in summary]
    figures.lines(labels, {"필요 반복 수 (p=0.99)": finite},
                  rec.figure_path("iterations"),
                  title="E2 99% 확신에 필요한 RANSAC 반복 수",
                  xlabel="비율 임계값", ylabel="반복 수", logy=True)

    rec.print_table(["ratio", "pair", "n_matches", "n_inliers", "inlier_ratio",
                     "iterations_needed", "ok"])
    return rec
