"""E4 — RANSAC: 반복 20/100/500 × τ = 1/3/10 px, 각 조합을 10회 반복.

지표: 인라이어 수와 **10회 실행의 분산** (명세 2.3절).

분산이 핵심이다. 반복 수가 적으면 운에 따라 결과가 흔들리고, 반복 수를 늘리면
분산이 0 으로 수렴한다. τ 는 서로 다른 축이다 — 크게 잡으면 인라이어가 늘지만
그중 일부는 사실 아웃라이어라 재투영 오차(E3)가 나빠진다.

시드 0~9 를 고정해 쓰므로 다시 돌려도 **같은 숫자**가 나온다.
"""
from __future__ import annotations

import numpy as np

from cvpano import figures
from cvpano.homography import ransac_homography
from cvpano.stats import Recorder
from experiments import Context, pair_correspondences

DESCRIPTION = "RANSAC 반복 수 × 인라이어 임계 τ — 인라이어 수와 10회 반복 분산"

# ★ 실행 전에 채울 것. 예: "20회에서는 표준편차가 인라이어 수의 10% 이상일 것이고
#   500회에서는 거의 0이 될 것이다. τ=10 은 인라이어가 가장 많지만 E3 의 재투영
#   오차는 오히려 나빠질 것."
PREDICTION = (
    "반복 수 20 에서는 시드 0~9 의 인라이어 수 표준편차가 평균의 10% 이상이 되고, "
    "500 에서는 거의 0 으로 수렴할 것이다 (충분히 많이 뽑으면 어느 시드든 같은 최선 모델에 "
    "도달하므로). 즉 반복 수의 효과는 '더 좋은 답' 이 아니라 **'답의 재현성'** 으로 나타난다. "
    "τ 는 1 → 3 → 10 으로 키울수록 인라이어 수가 단조 증가하지만, τ=10 에서는 "
    "실제로는 틀린 대응까지 인라이어로 받아들이므로 **E3 가 쓰는 체크포인트 재투영 오차는 "
    "오히려 나빠질 것이다**. 인라이어 수와 정확도가 반대로 움직이는 구간이 있다는 것이 "
    "E4 의 핵심이고, 이것이 7강 p.64 의 'Parameters to tune' 이 왜 단점인지를 보여준다. "
    "τ=1 은 반대로 인라이어가 너무 적어 min_inliers=10 미만으로 추정 실패가 날 수 있다. "
    "[근거: 순수 이론 예측 — 체크포인트가 아직 없어 E4 는 실행 전이다]"
)

ITERATIONS = [20, 100, 500]
TAUS = [1.0, 3.0, 10.0]
N_RUNS = 10                 # 명세: "variance over 10 runs"


def run(ctx: Context) -> Recorder:
    rec = ctx.recorder("e4", DESCRIPTION, PREDICTION)
    frames = ctx.frames()
    corr = pair_correspondences(frames, ctx.base_cfg, ctx.use_cache)

    # 대표 쌍 하나로 10×9 = 90회를 돌린다. 모든 쌍으로 하면 시간이 9배가 되는데
    # 분산을 보는 목적에는 대표 쌍 하나로 충분하다 (어느 쌍을 썼는지 기록해 둔다).
    mid = len(corr) // 2
    key, src, dst = corr[mid]
    rec.set("대표_쌍", key)
    rec.set("대표_쌍_매칭_수", int(len(src)))
    rec.set("반복_실행_횟수", N_RUNS)
    ctx.say(f"  대표 쌍 {key}: 매칭 {len(src)}개, 조합마다 {N_RUNS}회 반복")

    if len(src) < 4:
        raise RuntimeError(f"대표 쌍 {key} 의 대응이 {len(src)}개뿐입니다. "
                           f"비율 검정을 완화하거나 다른 프레임을 쓰세요.")

    grid: dict[tuple[int, float], dict] = {}
    for iters in ITERATIONS:
        for tau in TAUS:
            counts, errors = [], []
            for seed in range(N_RUNS):
                cfg = ctx.base_cfg.with_(ransac=dict(iterations=iters, tau=tau, seed=seed))
                res = ransac_homography(src, dst, cfg.ransac)
                counts.append(res.n_inliers)
                errors.append(res.mean_inlier_error)
                rec.add_row(iterations=iters, tau=tau, seed=seed, pair=key,
                            n_matches=len(src), n_inliers=res.n_inliers,
                            inlier_ratio=round(res.inlier_ratio, 4),
                            mean_inlier_error=round(res.mean_inlier_error, 4),
                            ok=res.ok)
            c = np.asarray(counts, float)
            stat = {"mean": float(c.mean()), "std": float(c.std(ddof=1)),
                    "var": float(c.var(ddof=1)), "min": int(c.min()), "max": int(c.max()),
                    "cv": float(c.std(ddof=1) / c.mean()) if c.mean() else float("nan"),
                    "mean_inlier_error": float(np.nanmean(errors))}
            grid[(iters, tau)] = stat
            ctx.say(f"    반복 {iters:3d}, τ={tau:4.1f} → 인라이어 {c.mean():7.1f} "
                    f"± {c.std(ddof=1):5.2f}  (범위 {c.min():.0f}–{c.max():.0f})")

    rec.set("조합별_통계", {f"iters={i},tau={t}": v for (i, t), v in grid.items()})

    figures.lines(ITERATIONS,
                  {f"τ={t}": [grid[(i, t)]["mean"] for i in ITERATIONS] for t in TAUS},
                  rec.figure_path("inliers"), title="E4 반복 수에 따른 평균 인라이어 수",
                  xlabel="RANSAC 반복 수", ylabel="인라이어 수 (10회 평균)", logx=True,
                  errorbars={f"τ={t}": [grid[(i, t)]["std"] for i in ITERATIONS] for t in TAUS})
    figures.lines(ITERATIONS,
                  {f"τ={t}": [grid[(i, t)]["std"] for i in ITERATIONS] for t in TAUS},
                  rec.figure_path("variance"),
                  title="E4 반복 수에 따른 인라이어 수 표준편차 (10회)",
                  xlabel="RANSAC 반복 수", ylabel="표준편차", logx=True)

    rec.print_table(["iterations", "tau", "seed", "n_inliers", "mean_inlier_error"], max_rows=18)
    return rec
