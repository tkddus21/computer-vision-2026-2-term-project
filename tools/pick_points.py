"""체크포인트 입력 보조 도구 (명세 2.3절 "Check points").

명세는 인접 프레임 쌍마다 **같은 물리적 지점 5곳을 손으로** 고르고 그 픽셀 좌표를
읽으라고 한다. 이미지 뷰어로 좌표를 하나씩 베끼는 대신 클릭으로 입력한다.

점을 고르는 주체는 여전히 사용자다. 이 도구는 좌표를 읽어 적는 일만 대신한다
(명세가 금지한 것은 "매칭 결과에서 점을 가져오는 것"이다).

사용법
    python tools/pick_points.py --frames data/set1_frames --out data/checkpoints.json

조작
    왼쪽 영상에서 한 점 클릭 → 오른쪽 영상에서 같은 지점 클릭.  5쌍을 채우면 다음 쌍으로.
    u : 마지막 입력 취소        n : 이 쌍 건너뛰기        q : 저장하고 종료
    확대는 matplotlib 창의 돋보기 버튼을 쓰면 된다 (클릭 입력은 돋보기를 끈 상태에서).

출력 형식 (명세 그대로)
    {"0-1": [[x, y, x', y'], ...], "1-2": [...]}
    (x, y) 는 frame_000, (x', y') 는 frame_001 의 좌표.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from cvpano.imageio import load_frames


def pick_pair(img_a, img_b, name_a: str, name_b: str, n_points: int = 5):
    """한 쌍에서 n_points 개의 대응점을 클릭으로 받는다. 반환 (n,4) 리스트."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, img, nm in zip(axes, (img_a, img_b), (name_a, name_b)):
        ax.imshow(img[:, :, ::-1])                 # BGR → RGB
        ax.set_title(nm, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    state = {"pts": [], "pending": None, "done": False, "skip": False}
    colors = plt.cm.tab10.colors

    def refresh():
        k = len(state["pts"])
        side = "왼쪽" if state["pending"] is None else "오른쪽"
        fig.suptitle(f"{name_a} ↔ {name_b}   —   {k}/{n_points} 쌍 완료   "
                     f"다음: {side} 영상 클릭    [u]취소 [n]건너뛰기 [q]종료",
                     fontsize=11)
        fig.canvas.draw_idle()

    def on_click(ev):
        if ev.inaxes not in axes or ev.xdata is None:
            return
        if fig.canvas.toolbar and fig.canvas.toolbar.mode:
            return                                  # 확대/이동 모드에서는 입력 안 받음
        left = ev.inaxes is axes[0]
        c = colors[len(state["pts"]) % 10]
        if state["pending"] is None:
            if not left:
                return
            state["pending"] = (ev.xdata, ev.ydata)
            axes[0].plot(ev.xdata, ev.ydata, "+", ms=13, mew=2, color=c)
            axes[0].annotate(str(len(state["pts"]) + 1), (ev.xdata, ev.ydata),
                             color=c, fontsize=9, xytext=(5, 5), textcoords="offset points")
        else:
            if left:
                return
            x, y = state["pending"]
            state["pts"].append([x, y, ev.xdata, ev.ydata])
            state["pending"] = None
            axes[1].plot(ev.xdata, ev.ydata, "+", ms=13, mew=2, color=c)
            axes[1].annotate(str(len(state["pts"])), (ev.xdata, ev.ydata),
                             color=c, fontsize=9, xytext=(5, 5), textcoords="offset points")
            if len(state["pts"]) >= n_points:
                state["done"] = True
                plt.close(fig)
                return
        refresh()

    def on_key(ev):
        if ev.key == "u":
            if state["pending"] is not None:
                state["pending"] = None
                if axes[0].lines:
                    axes[0].lines[-1].remove()
                    if axes[0].texts:
                        axes[0].texts[-1].remove()
            elif state["pts"]:
                state["pts"].pop()
                for ax in axes:
                    if ax.lines:
                        ax.lines[-1].remove()
                    if ax.texts:
                        ax.texts[-1].remove()
            refresh()
        elif ev.key == "n":
            state["skip"] = True
            plt.close(fig)
        elif ev.key == "q":
            state["done"] = True
            state["skip"] = True
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    refresh()
    plt.show()
    return state["pts"], state["skip"]


def main() -> int:
    ap = argparse.ArgumentParser(description="인접 프레임 쌍의 체크포인트를 클릭으로 입력")
    ap.add_argument("--frames", default="data/set1_frames")
    ap.add_argument("--out", default="data/checkpoints.json")
    ap.add_argument("--points", type=int, default=5, help="쌍당 점 개수 (명세: 5)")
    ap.add_argument("--start", type=int, default=0, help="이 쌍 인덱스부터 시작")
    a = ap.parse_args()

    frames = load_frames(a.frames)
    out_path = Path(a.out)
    data = {}
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"기존 파일을 이어서 작성합니다: {out_path}  (이미 {len(data)}쌍)")

    print(f"프레임 {len(frames)}장 → 쌍 {len(frames)-1}개. 쌍당 {a.points}점.\n")
    for i in range(a.start, len(frames) - 1):
        key = f"{i}-{i+1}"
        if key in data and len(data[key]) >= a.points:
            print(f"[{key}] 이미 {len(data[key])}점 있음 — 건너뜀")
            continue
        pts, quit_now = pick_pair(frames[i].bgr, frames[i + 1].bgr,
                                  frames[i].name, frames[i + 1].name, a.points)
        if pts:
            data[key] = [[round(v, 2) for v in p] for p in pts]
            print(f"[{key}] {len(pts)}점 저장")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        if quit_now and not pts:
            print("종료합니다.")
            break

    print(f"\n저장 완료: {out_path}  (쌍 {len(data)}개)")
    short = [k for k, v in data.items() if len(v) < a.points]
    if short:
        print(f"⚠ 점이 모자란 쌍: {', '.join(short)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
