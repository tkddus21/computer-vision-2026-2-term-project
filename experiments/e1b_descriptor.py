"""E1b — 내 SIFT 개선하기.

명세
    강의 그대로의 디스크립터에서 출발한다. 축소 쌍(1.5/2/3×)과 회전 쌍(15/30/90°)에서
    무엇이 한계인지 찾아 개선을 **하나씩** 더한다 (출처 인용). 각 개선마다 그것을
    유발한 실패와 전/후의 정확 매칭 수·정밀도를 보고한다. 그다음 최종본에서
    각 개선을 **하나씩 제거**하고 변화를 보고한다. 도움이 안 된 개선도 보고한다.

구조
    1단계 누적 추가 : baseline → +A → +A+B → …
    2단계 개별 제거 : final → final−A, final−B, …
    두 단계의 차이가 곧 "개선이 서로 얼마나 겹치는가"를 보여준다.
    (누적으로는 효과가 커 보였는데 제거해도 거의 안 변하면, 다른 개선이 같은 문제를
     이미 해결하고 있다는 뜻이다 — 보고서에서 할 얘기가 여기서 나온다.)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cvpano import figures
from cvpano.config import PipelineConfig, lecture_baseline
from cvpano.stats import Recorder
from experiments import Context, import_test_pairs, match_and_score

DESCRIPTION = "강의 그대로의 SIFT 디스크립터에 개선을 하나씩 더하고, 최종본에서 하나씩 빼기"

# ★ 실행 전에 채울 것. 예: "삼선형 보간이 축소 쌍에서, 다중 방향이 회전 쌍에서 가장
#   크게 기여할 것이다. 0.2 클리핑은 합성 조명 변화가 없는 내 데이터에서는 효과가 작을 것."
PREDICTION = (
    "기여도 순위는 scale_window >> multi_ori > trilinear >> 나머지가 될 것이다. "
    "clip02 와 rootsift 는 조명 변화가 거의 없는 내 데이터에서 정확 매칭 **수**는 "
    "거의 바꾸지 않되 **정밀도**는 올릴 것이다 (둘 다 디스크립터 분포를 고르게 만드는 "
    "것이지 새 대응을 만들어내지는 않기 때문). "
    "edge_reject 와 subpixel 은 정확 매칭 **총량을 감소**시킬 것이다 — 둘 다 키포인트를 "
    "걸러내는 장치라 분모가 줄기 때문이고, 대신 정밀도는 올라갈 것이다. "
    "따라서 '개선'을 정확 매칭 수로만 재면 이 둘은 손해로 보이지만 정밀도로 재면 이득으로 "
    "보인다. 어느 지표를 쓰느냐가 결론을 뒤집는다는 점을 보고서에 쓸 것. "
    "최종본에서 하나씩 제거하는 단계에서는 scale_window 제거가 가장 큰 하락을 낳고, "
    "subpixel 제거는 오히려 **상승**할 것이다. "
    "[근거: 합성 스윕 사전 실행 기준 — 누적 추가 시 scale_window +468, multi_ori +482, "
    "trilinear +228, clip02 ~0, rootsift +4, edge_reject -288, subpixel -347]"
)


@dataclass
class Improvement:
    """개선 하나. 어떤 설정을 바꾸는지와 **출처**를 함께 들고 다닌다 (명세: 인용 필수)."""

    key: str
    title: str
    source: str
    motivation: str                      # 이 개선을 유발한 실패 (명세가 요구)
    desc: dict = field(default_factory=dict)
    det: dict = field(default_factory=dict)
    match: dict = field(default_factory=dict)

    def apply(self, cfg: PipelineConfig) -> PipelineConfig:
        kw = {}
        if self.desc:
            kw["descriptor"] = self.desc
        if self.det:
            kw["detector"] = self.det
        if self.match:
            kw["matcher"] = self.match
        return cfg.with_(**kw)


# 순서가 곧 "누적 추가" 순서다. 효과가 클 것 같은 것부터 넣지 말고,
# 가장 기본적인 것부터 쌓아야 각 단계의 기여를 읽기 쉽다.
IMPROVEMENTS: list[Improvement] = [
    Improvement("scale_window", "셀 폭을 3σ 로 — 스케일 비례 창", "Lowe (2004) §6.1",
                "강의 버전(명세 2.2절)은 16×16 **픽셀 고정** 창이라 σ=12.8 인 키포인트도 "
                "σ=2.0 인 키포인트와 같은 크기 창을 쓴다. 축소 쌍에서 같은 물리적 구조가 "
                "다른 픽셀 크기로 보이는데 창은 그대로라 디스크립터가 달라진다",
                desc=dict(scale_adaptive_window=True)),
    Improvement("gauss_window", "16×16 창 가우시안 가중", "Lowe (2004) §6.1",
                "창 가장자리 그래디언트가 중심과 같은 비중이라, 키포인트가 1~2px 흔들리면 "
                "디스크립터가 크게 바뀐다", desc=dict(gaussian_weighting=True)),
    Improvement("trilinear", "셀·방향 bin 삼선형 보간", "Lowe (2004) §6.1",
                "표본이 셀 경계를 넘을 때 히스토그램이 계단처럼 점프한다 — 축소 쌍에서 특히 심함",
                desc=dict(trilinear_interp=True)),
    Improvement("clip02", "정규화 → 0.2 클리핑 → 재정규화", "Lowe (2004) §6.1",
                "강한 그래디언트 몇 개가 디스크립터를 지배해 조명/대비 변화에 약하다",
                desc=dict(clip_renormalize=True)),
    Improvement("ori_parabola", "방향 히스토그램 포물선 보간", "Lowe (2004) §5",
                "36-bin 은 10° 해상도라 주방향이 양자화된다 — 15°/30° 회전에서 오차가 누적",
                desc=dict(orientation_parabola=True)),
    Improvement("multi_ori", "80% 이상 피크마다 키포인트 복제", "Lowe (2004) §5",
                "주방향이 애매한 키포인트(피크가 둘)에서 방향이 쌍마다 다르게 뽑혀 매칭 실패",
                desc=dict(multi_orientation=True)),
    Improvement("rootsift", "RootSIFT (L1 정규화 후 sqrt)",
                "Arandjelović & Zisserman (CVPR 2012)",
                "유클리드 거리가 큰 성분에 과하게 좌우된다",
                desc=dict(root_sift=True)),
    Improvement("edge_reject", "헤시안 주곡률비로 엣지 응답 제거", "Lowe (2004) §4.1",
                "직선 모서리 위에 키포인트가 줄줄이 잡히는데 선 방향 위치가 불안정하다",
                det=dict(edge_ratio=10.0)),
    Improvement("subpixel", "테일러 전개 부화소 위치 보정", "Lowe (2004) §4",
                "정수 격자 위치라 축소 쌍에서 2px 허용오차를 그냥 넘겨버린다",
                det=dict(subpixel_refine=True)),
]


def _evaluate(cfg: PipelineConfig, gray, tp) -> dict:
    """축소 3쌍 + 회전 3쌍 전체의 합계 지표."""
    rows = []
    for f in tp.FACTORS:
        small, T = tp.downscaled_copy(gray, f)
        rows.append(("축소 %g×" % f, match_and_score(gray, small, T, cfg)))
    for a in tp.ANGLES:
        rot, T = tp.rotated_copy(gray, a)
        rows.append((f"회전 {a}°", match_and_score(gray, rot, T, cfg)))

    total_correct = sum(r["n_correct"] for _, r in rows)
    total_matches = sum(r["n_matches"] for _, r in rows)
    return {
        "n_correct": total_correct,
        "n_matches": total_matches,
        "precision": round(total_correct / total_matches, 4) if total_matches else 0.0,
        "per_pair": {name: r for name, r in rows},
        "축소_정확": sum(r["n_correct"] for n, r in rows if n.startswith("축소")),
        "회전_정확": sum(r["n_correct"] for n, r in rows if n.startswith("회전")),
    }


def run(ctx: Context) -> Recorder:
    tp = import_test_pairs()
    rec = ctx.recorder("e1b", DESCRIPTION, PREDICTION, config=lecture_baseline())
    gray = ctx.reference_frame().gray
    rec.set("reference_frame", ctx.reference_frame().name)
    rec.set("개선_목록", [{"key": i.key, "제목": i.title, "출처": i.source,
                          "동기": i.motivation} for i in IMPROVEMENTS])

    base = lecture_baseline()

    # ── 0. 기준선 ──
    ctx.say("  [기준선] 강의 그대로")
    base_eval = _evaluate(base, gray, tp)
    rec.add_row(stage="기준선", key="-", title="강의 그대로", source="-",
                n_matches=base_eval["n_matches"], n_correct=base_eval["n_correct"],
                precision=base_eval["precision"], 축소_정확=base_eval["축소_정확"],
                회전_정확=base_eval["회전_정확"], delta_correct=0, delta_precision=0.0)
    ctx.say(f"    정확 {base_eval['n_correct']}/{base_eval['n_matches']} "
            f"(정밀도 {base_eval['precision']:.0%})")

    # ── 1. 누적 추가 ──
    cfg = base
    prev = base_eval
    for imp in IMPROVEMENTS:
        cfg = imp.apply(cfg)
        ev = _evaluate(cfg, gray, tp)
        rec.add_row(stage="누적 추가", key=imp.key, title=imp.title, source=imp.source,
                    motivation=imp.motivation,
                    n_matches=ev["n_matches"], n_correct=ev["n_correct"],
                    precision=ev["precision"], 축소_정확=ev["축소_정확"],
                    회전_정확=ev["회전_정확"],
                    delta_correct=ev["n_correct"] - prev["n_correct"],
                    delta_precision=round(ev["precision"] - prev["precision"], 4))
        ctx.say(f"  + {imp.key:14s} 정확 {ev['n_correct']:5d} "
                f"({ev['n_correct']-prev['n_correct']:+d}), 정밀도 {ev['precision']:.1%}")
        prev = ev

    final_cfg, final_eval = cfg, prev
    rec.set("최종_설정", final_cfg.to_dict())
    rec.set("최종_정확매칭", final_eval["n_correct"])
    rec.set("최종_정밀도", final_eval["precision"])
    rec.set("기준선_대비_정확매칭_증가", final_eval["n_correct"] - base_eval["n_correct"])

    # ── 2. 최종본에서 하나씩 제거 (ablation) ──
    ctx.say("  [제거] 최종본에서 하나씩 빼기")
    for imp in IMPROVEMENTS:
        reduced = base
        for other in IMPROVEMENTS:
            if other.key != imp.key:
                reduced = other.apply(reduced)
        ev = _evaluate(reduced, gray, tp)
        rec.add_row(stage="개별 제거", key=imp.key, title=imp.title, source=imp.source,
                    n_matches=ev["n_matches"], n_correct=ev["n_correct"],
                    precision=ev["precision"], 축소_정확=ev["축소_정확"],
                    회전_정확=ev["회전_정확"],
                    delta_correct=ev["n_correct"] - final_eval["n_correct"],
                    delta_precision=round(ev["precision"] - final_eval["precision"], 4))
        ctx.say(f"  − {imp.key:14s} 정확 {ev['n_correct']:5d} "
                f"({ev['n_correct']-final_eval['n_correct']:+d})")

    # ── 그림 ──
    add = [r for r in rec.rows if r["stage"] == "누적 추가"]
    figures.lines(list(range(len(add) + 1)),
                  {"정확 매칭": [base_eval["n_correct"]] + [r["n_correct"] for r in add]},
                  rec.figure_path("cumulative"),
                  title="E1b 개선을 하나씩 누적했을 때", xlabel="추가한 개선 수",
                  ylabel="정확 매칭 수")
    rem = [r for r in rec.rows if r["stage"] == "개별 제거"]
    figures.bar([r["key"] for r in rem], [r["delta_correct"] for r in rem],
                rec.figure_path("ablation"),
                title="E1b 최종본에서 각 개선을 제거했을 때의 변화",
                ylabel="정확 매칭 수 변화 (음수 = 그 개선이 기여함)", rotate=30)

    useless = [r["key"] for r in rem if r["delta_correct"] >= 0]
    rec.set("도움이_안_된_개선", useless)     # 명세: 도움이 안 된 것도 보고해야 한다
    rec.print_table(["stage", "key", "n_matches", "n_correct", "precision",
                     "delta_correct", "축소_정확", "회전_정확"])
    return rec
