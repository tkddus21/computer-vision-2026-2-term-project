"""E1a — 검출기 비교: 내 Harris(고정 스케일) vs 내 SIFT 검출기.

명세: "both with your descriptor" — 디스크립터는 **같은 것**을 써야 공정하다.
      그래서 창 방식을 고정한 채 detector.kind 만 바꾼다.

★ 창 방식 두 가지를 모두 돈다 (2×2). 하나만 돌면 결론이 틀린다.
    강의 기준선의 디스크립터 창은 **16×16 픽셀 고정**이라 검출기가 추정한 σ 를
    **아예 쓰지 않는다**. 그 설정에서는 Harris 든 SIFT 든 축소 쌍에서 똑같이
    무너져서 "검출기가 무관하다"는 잘못된 결론이 나온다.
    창을 3σ 로 비례시켜야 SIFT 의 스케일 추정이 비로소 값을 한다.
    → 6강 p.60 의 "스케일 불변 검출" 주장이 **검출기만으로는 성립하지 않고
      디스크립터가 그 σ 를 써야 완성된다**는 것이 E1a 의 진짜 결론이다.

측정
  (1) 축소 사본 1.5× / 2× / 3× — 정답 변환을 알고 있으므로 test_pairs 로 정확히 채점
  (2) 인접 프레임 쌍 — 정답이 없으므로 RANSAC 인라이어를 대리 지표로 쓴다
      (보고서에 "대리 지표"임을 밝힐 것. 체크포인트 기반 재투영 오차는 E3 가 다룬다.)
"""
from __future__ import annotations

import numpy as np

from cvpano.homography import ransac_homography
from cvpano.match import match_descriptors
from cvpano.stats import Recorder
from experiments import Context, features_of, import_test_pairs, match_and_score

DESCRIPTION = "Harris(고정 스케일) vs SIFT 검출기 — 같은 디스크립터로 정확 매칭 수 비교"

# ★ 실행 전에 채울 것 (명세 2.3절). 예: "SIFT 검출기가 축소 쌍에서 크게 앞설 것이다.
#   Harris 는 고정 스케일이라 3× 축소에서 같은 코너가 다른 크기로 보여 디스크립터가
#   달라지기 때문. 인접 프레임(스케일 변화 거의 없음)에서는 차이가 작을 것이다."
PREDICTION = (
    "고정 16×16 **픽셀** 창에서는 Harris 와 SIFT 가 둘 다 축소 쌍에서 무너져 정확 매칭이 "
    "한 자릿수에 머물고, 두 검출기의 차이도 거의 없을 것이다. 창 폭을 3σ 로 비례시키면 "
    "SIFT 만 회복해 1.5× 에서 100개 이상이 되고 Harris 는 여전히 한 자릿수에 머물 것이다. "
    "Harris 는 σ 를 추정하지 않아 모든 키포인트에 σ = harris_window_sigma = 2.0 이 박혀 "
    "있으므로, 창을 비례시켜도 쓸 σ 자체가 없기 때문이다. "
    "즉 6강 p.60 의 '스케일 불변 검출' 은 검출기만으로 성립하지 않고 **디스크립터가 그 σ 를 "
    "실제로 써야** 완성된다 — 이것이 E1a 에서 하고 싶은 주장이다. "
    "인접 프레임 쌍은 스케일 변화가 작으므로 두 검출기의 차이가 축소 쌍보다 뚜렷하게 "
    "작을 것이다. "
    "[근거: 합성 스윕 사전 실행 기준 — 1.5× 축소에서 고정창 SIFT 3 / Harris 0, "
    "비례창 SIFT 148 / Harris 1]"
)

# 디스크립터 창 방식 — 이것까지 바꿔야 검출기 비교가 의미를 가진다
WINDOWS = [("16x16고정", dict(scale_adaptive_window=False)),
           ("3σ비례", dict(scale_adaptive_window=True))]


def _adjacent_pair_inliers(frames, cfg, idx: int) -> dict:
    """인접 쌍의 매칭/인라이어. 정답이 없을 때의 대리 지표."""
    kp_a, da = features_of(frames[idx].gray, cfg)
    kp_b, db = features_of(frames[idx + 1].gray, cfg)
    if len(kp_a) == 0 or len(kp_b) == 0:
        return {"n_kp_a": len(kp_a), "n_kp_b": len(kp_b), "n_matches": 0,
                "n_correct": 0, "precision": 0.0}
    matches, _ = match_descriptors(da, db, cfg.matcher)
    matches = np.asarray(matches, int).reshape(-1, 2)
    if len(matches) < 4:
        return {"n_kp_a": len(kp_a), "n_kp_b": len(kp_b), "n_matches": len(matches),
                "n_correct": 0, "precision": 0.0}
    res = ransac_homography(kp_a.xy[matches[:, 0]], kp_b.xy[matches[:, 1]], cfg.ransac)
    return {"n_kp_a": len(kp_a), "n_kp_b": len(kp_b), "n_matches": int(len(matches)),
            "n_correct": res.n_inliers, "precision": round(res.inlier_ratio, 4)}


def run(ctx: Context) -> Recorder:
    tp = import_test_pairs()
    rec = ctx.recorder("e1a", DESCRIPTION, PREDICTION)
    frames = ctx.frames()
    gray = ctx.reference_frame().gray
    rec.set("reference_frame", ctx.reference_frame().name)

    for win_name, win_kw in WINDOWS:
        for kind in ("harris", "sift"):
            cfg = ctx.base_cfg.with_(detector=dict(kind=kind), descriptor=win_kw)
            ctx.say(f"  [{kind} / 창 {win_name}]")

            for factor in tp.FACTORS:                  # (1.5, 2.0, 3.0)
                small, T = tp.downscaled_copy(gray, factor)
                row = match_and_score(gray, small, T, cfg)
                rec.add_row(detector=kind, window=win_name, pair=f"축소 {factor}×",
                            ground_truth=True, **row)
                ctx.say(f"    축소 {factor}×: 정확 {row['n_correct']}/{row['n_matches']} "
                        f"(정밀도 {row['precision']:.0%})")

            for i in range(min(3, len(frames) - 1)):   # 인접 쌍은 앞 3개만 (시간 절약)
                row = _adjacent_pair_inliers(frames, cfg, i)
                rec.add_row(detector=kind, window=win_name,
                            pair=f"인접 {frames[i].name}-{frames[i+1].name}",
                            ground_truth=False, **row)
                ctx.say(f"    인접 {i}-{i+1}: 인라이어 {row['n_correct']}/{row['n_matches']}")

    # ── 그림 ──
    labels = sorted({r["pair"] for r in rec.rows}, key=lambda s: (s[0] != "축", s))
    combos = [(k, w) for w, _ in WINDOWS for k in ("harris", "sift")]

    def pick(field, kind, win, lab, default):
        return next((r[field] for r in rec.rows if r["detector"] == kind
                     and r["window"] == win and r["pair"] == lab), default)

    from cvpano import figures
    figures.grouped_bar(labels,
                        {f"{k}/{w}": [pick("n_correct", k, w, lab, 0) for lab in labels]
                         for k, w in combos},
                        rec.figure_path("correct_matches"),
                        title="E1a 검출기 × 디스크립터 창: 정확 매칭 수",
                        ylabel="정확 매칭 수", rotate=30)
    figures.grouped_bar(labels,
                        {f"{k}/{w}": [pick("precision", k, w, lab, 0.0) for lab in labels]
                         for k, w in combos},
                        rec.figure_path("precision"),
                        title="E1a 검출기 × 디스크립터 창: 정밀도",
                        ylabel="정밀도", rotate=30)

    for kind, win in combos:
        gt = [r for r in rec.rows if r["detector"] == kind
              and r["window"] == win and r["ground_truth"]]
        if not gt:
            continue
        rec.set(f"{kind}_{win}_축소쌍_정확매칭_합", sum(r["n_correct"] for r in gt))
        rec.set(f"{kind}_{win}_축소쌍_평균정밀도",
                round(float(np.mean([r["precision"] for r in gt])), 4))

    # 창을 비례시켰을 때 검출기 차이가 비로소 드러나는가 — E1a 의 핵심 한 줄
    def total(kind, win):
        return sum(r["n_correct"] for r in rec.rows if r["detector"] == kind
                   and r["window"] == win and r["ground_truth"])
    rec.set("축소쌍_정확매칭_SIFT빼기Harris_고정창", total("sift", "16x16고정") - total("harris", "16x16고정"))
    rec.set("축소쌍_정확매칭_SIFT빼기Harris_비례창", total("sift", "3σ비례") - total("harris", "3σ비례"))

    rec.print_table(["detector", "window", "pair", "n_kp_a", "n_kp_b",
                     "n_matches", "n_correct", "precision"])
    return rec
