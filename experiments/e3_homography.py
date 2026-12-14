"""E3 — 호모그래피: 4점 RANSAC 모델 vs 인라이어 전체 재적합, 좌표 정규화 유무.

지표: 손으로 찍은 체크포인트 5개의 **재투영 오차** (명세 2.3절).
      매칭에서 뽑은 점이 아니라 사람이 고른 점이라, 평가 대상 알고리즘과 독립이다.

네 조합
    normalize=False, refit=False   ← 가장 소박한 구현
    normalize=True,  refit=False
    normalize=False, refit=True
    normalize=True,  refit=True    ← 명세의 두 힌트를 모두 반영한 것
"""
from __future__ import annotations

import numpy as np

from cvpano import figures
from cvpano.homography import ransac_homography, reprojection_error
from cvpano.stats import Recorder
from experiments import Context, pair_correspondences

DESCRIPTION = "좌표 정규화 × 인라이어 재적합 — 체크포인트 재투영 오차 비교"

# ★ 실행 전에 채울 것. 예: "정규화를 끄면 A 의 열 스케일 차가 10⁶ 배라 SVD 해가
#   불안정해져 오차가 눈에 띄게 커질 것이다. 재적합은 4점이 아니라 수백 점의
#   최소제곱이므로 항상 이득일 것. 둘 다 켠 조합이 최저 오차."
PREDICTION = (
    "★ refit=False 인 두 칸(normalize 끔/켬)은 재투영 오차가 **서로 거의 같을 것이다**. "
    "RANSAC 이 고른 점이 정확히 4개면 DLT 의 A 가 8×9 라 영공간이 1차원이고, "
    "Hartley 정규화는 닮음변환이므로 정규화 좌표계에서 푼 해를 되돌리면 "
    "**수학적으로 동일한 H** 가 나온다. 즉 정규화는 과결정계(over-determined)일 때만 "
    "의미가 있으므로, 그 효과는 refit=True 인 두 칸에서만 나타날 것이다. "
    "그리고 정규화의 이득 크기는 좌표의 절대 크기가 아니라 **잔차 크기**에 비례할 것이다 — "
    "대응이 매우 정확하면 정규화를 켜든 끄든 차이가 없고, 대응이 부정확할수록 차이가 커진다. "
    "재적합은 4점이 아니라 수백 점의 최소제곱이므로 항상 이득이며, "
    "normalize=True & refit=True 조합이 최저 오차일 것이다. "
    "[근거: 순수 이론 예측 — 체크포인트가 아직 없어 E3 는 실행 전이다. "
    "다만 통제 실험으로 잔차 의존성은 확인했다: 1280px 분포에서 잔차 0.5px 이면 정규화 "
    "효과 1.0배(없음), 잔차 5.0px 이면 15.7배. 명세 힌트 1·2]"
)

COMBOS = [(False, False), (True, False), (False, True), (True, True)]


def run(ctx: Context) -> Recorder:
    rec = ctx.recorder("e3", DESCRIPTION, PREDICTION)
    frames = ctx.frames()
    checks = ctx.checkpoints()
    corr = pair_correspondences(frames, ctx.base_cfg, ctx.use_cache)
    rec.set("체크포인트_쌍", sorted(checks.keys()))
    rec.set("쌍당_점_개수", {k: len(v) for k, v in checks.items()})

    per_combo: dict[str, list[float]] = {}
    for normalize, refit in COMBOS:
        label = f"정규화={'O' if normalize else 'X'} 재적합={'O' if refit else 'X'}"
        cfg = ctx.base_cfg.with_(ransac=dict(normalize=normalize, refit_on_inliers=refit,
                                             seed=ctx.seed))
        ctx.say(f"  [{label}]")
        errors: list[float] = []

        for key, src, dst in corr:
            if key not in checks:
                continue                        # 체크포인트를 안 찍은 쌍은 건너뛴다
            pts = checks[key]
            if len(src) < 4:
                rec.add_row(combo=label, normalize=normalize, refit=refit, pair=key,
                            n_matches=len(src), n_inliers=0,
                            reproj_error_px=float("nan"), ok=False, reason="대응 4개 미만")
                continue
            res = ransac_homography(src, dst, cfg.ransac)
            err = reprojection_error(res.H, pts) if res.ok else float("nan")
            if res.ok and np.isfinite(err):
                errors.append(err)
            rec.add_row(combo=label, normalize=normalize, refit=refit, pair=key,
                        n_matches=len(src), n_inliers=res.n_inliers,
                        inlier_ratio=round(res.inlier_ratio, 4),
                        n_checkpoints=len(pts),
                        reproj_error_px=round(err, 3) if np.isfinite(err) else err,
                        ok=res.ok, reason=res.reason)
            ctx.say(f"    {key}: 인라이어 {res.n_inliers}, 재투영 오차 {err:.2f} px")

        per_combo[label] = errors
        if errors:
            ctx.say(f"    → 평균 {np.mean(errors):.3f} px  (중앙값 {np.median(errors):.3f})")

    rec.set("조합별_평균_재투영오차_px",
            {k: (round(float(np.mean(v)), 3) if v else None) for k, v in per_combo.items()})

    labels = list(per_combo)
    figures.bar(labels, [float(np.mean(per_combo[l])) if per_combo[l] else 0.0 for l in labels],
                rec.figure_path("reprojection"),
                title="E3 조합별 평균 재투영 오차 (체크포인트 기준)",
                ylabel="재투영 오차 (px)", rotate=18)

    pair_keys = sorted({r["pair"] for r in rec.rows})
    figures.grouped_bar(
        pair_keys,
        {l: [next((r["reproj_error_px"] for r in rec.rows
                   if r["combo"] == l and r["pair"] == k
                   and isinstance(r["reproj_error_px"], (int, float))), 0.0)
             for k in pair_keys] for l in labels},
        rec.figure_path("per_pair"),
        title="E3 쌍별 재투영 오차", xlabel="프레임 쌍", ylabel="재투영 오차 (px)", rotate=0)

    rec.print_table(["combo", "pair", "n_matches", "n_inliers", "reproj_error_px"])
    return rec
