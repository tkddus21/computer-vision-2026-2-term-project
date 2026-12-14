"""E5 — 워핑: 순방향 vs 역방향, 최근접 vs 쌍선형.

지표: **구멍 개수** (명세 2.3절). 소요 시간도 함께 기록한다.

역방향은 출력 화소를 전부 방문하므로 구멍이 0 이다. 순방향은 확대되는 영역에서
원본 화소 사이가 벌어져 구멍이 생긴다. 그래서 **가장 많이 늘어나는 프레임**
(기준에서 가장 먼 끝 프레임)으로 재야 차이가 선명하게 보인다.
"""
from __future__ import annotations

import numpy as np

from cvpano import figures
from cvpano.canvas import canvas_bounds, canvas_transform
from cvpano.chain import chain_homographies, choose_reference
from cvpano.imageio import save_image
from cvpano.pipeline import estimate_pairwise
from cvpano.stats import Recorder
from cvpano.warp import warp_image
from experiments import Context

DESCRIPTION = "순방향/역방향 × 최근접/쌍선형 — 구멍 개수와 소요 시간"

# ★ 실행 전에 채울 것. 예: "역방향은 두 보간 모두 구멍 0. 순방향은 면적이 k배로
#   늘어나는 영역에서 약 (1 − 1/k) 비율의 화소가 비어 구멍이 수만 개 나올 것이다."
PREDICTION = (
    "역방향 워핑은 두 보간 방식 모두 **구멍 0개**일 것이다. 출력 화소를 하나도 빠짐없이 "
    "방문하면서 '이 화소는 원본 어디서 가져올까' 를 묻는 방식이라 빠진 화소가 생기는 것이 "
    "원리상 불가능하기 때문이다. "
    "순방향-최근접은 면적이 k배로 늘어난 영역에서 약 (1 - 1/k) 비율의 출력 화소가 비어 "
    "**수만~수십만 개**의 구멍이 날 것이다. 순방향-산란(splatting)은 각 원본 화소를 주변 "
    "네 화소에 나눠 쌓으므로 그 대부분을 메울 것이다. "
    "★ 단 하나의 예외를 예측한다: **정확한 정수 배율에서는 산란이 최근접과 완전히 같다**. "
    "원본 화소가 목적지 화소 중심에 정확히 떨어져 fx = fy = 0 이 되고 네 가중치가 "
    "(1, 0, 0, 0) 으로 무너지기 때문이다. 실제 파노라마의 호모그래피에는 늘 회전과 원근이 "
    "섞여 소수 좌표가 생기므로 여기에는 해당하지 않을 것이다. "
    "소요 시간은 산란이 가장 느리고(채널마다 bincount 4회), 역방향-최근접이 가장 빠를 것. "
    "[근거: 합성 스윕 사전 실행 기준 — 0 / 0 / 224,109(사각형 내부의 51%) / 41,754(9.5%). "
    "정수 배율 예외는 통제 실험으로 확인: 2.0배 0% 감소, 2.3배 61%, 2.0배+7° 98%, 원근 100%]"
)

COMBOS = [("inverse", "bilinear"), ("inverse", "nearest"),
          ("forward", "nearest"), ("forward", "bilinear")]


def run(ctx: Context) -> Recorder:
    rec = ctx.recorder("e5", DESCRIPTION, PREDICTION)
    frames = ctx.frames()

    pairs = estimate_pairwise(frames, ctx.base_cfg, ctx.use_cache, lambda m: None)
    ctx.check_pairs(pairs, rec)
    ref = choose_reference(len(frames), ctx.base_cfg.reference)
    H_to_ref = chain_homographies([p.H for p in pairs], ref)
    sizes = [f.shape for f in frames]
    plan = canvas_transform(canvas_bounds(H_to_ref, sizes), ctx.base_cfg.max_canvas_pixels)

    # 면적이 가장 많이 늘어나는 프레임을 고른다 — 구멍이 가장 잘 드러난다
    from cvpano.canvas import area_stretch
    stretches = [(-1.0 if H is None else area_stretch(plan.T @ H, w, h))
                 for H, (h, w) in zip(H_to_ref, sizes)]
    target = int(np.argmax(stretches))
    rec.set("대상_프레임", frames[target].name)
    rec.set("대상_프레임_면적_확대율", round(float(stretches[target]), 3))
    rec.set("캔버스", plan.as_row())
    ctx.say(f"  대상 프레임 {frames[target].name} (면적 {stretches[target]:.2f}배), "
            f"캔버스 {plan.width}×{plan.height}")

    img = frames[target].bgr.astype(np.float32) / 255.0
    full = plan.T @ H_to_ref[target]

    for direction, interp in COMBOS:
        cfg = ctx.base_cfg.with_(warp=dict(direction=direction, interp=interp))
        try:
            res = warp_image(img, full, plan.size, cfg.warp)
        except NotImplementedError as exc:
            # forward+bilinear(splatting)을 구현하지 않기로 했다면 여기서 걸린다.
            # 그 사실 자체를 기록으로 남긴다 — 명세는 "구현하지 않은 것"도 설명을 요구한다.
            rec.add_row(direction=direction, interp=interp, n_holes=None,
                        seconds=None, implemented=False, note=str(exc).split("\n")[0])
            ctx.say(f"    {direction}/{interp}: 미구현 — 기록만 남김")
            continue
        row = res.as_row()
        rec.add_row(implemented=True, **row)
        ctx.say(f"    {direction}/{interp}: 구멍 {res.n_holes}개, {res.seconds:.2f}s")
        save_image(rec.image_path(f"{direction}_{interp}"), res.image)

    done = [r for r in rec.rows if r.get("implemented")]
    if done:
        labels = [f"{r['direction']}\n{r['interp']}" for r in done]
        figures.bar(labels, [r["n_holes"] for r in done], rec.figure_path("holes"),
                    title="E5 워핑 방식별 구멍 개수", ylabel="구멍 (화소)")
        figures.bar(labels, [r["seconds"] for r in done], rec.figure_path("time"),
                    title="E5 워핑 방식별 소요 시간", ylabel="초")

    rec.print_table(["direction", "interp", "n_holes", "covered_px", "hole_ratio", "seconds"])
    return rec
