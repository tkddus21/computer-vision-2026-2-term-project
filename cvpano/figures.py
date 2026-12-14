"""그림 헬퍼. 명세 2.3절: 실험마다 그림 최소 1개 + 표 1개.

matplotlib 는 "그리기" 범주라 2.2절이 허용한다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")                    # 화면 없는 환경에서도 저장되게
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ── 한글 폰트 ────────────────────────────────────────────────────────────────
# matplotlib 기본 폰트(DejaVu Sans)에는 한글 글리프가 없어 축 이름과 범례가
# 전부 두부(□)로 나온다. 실험 그림을 그대로 보고서에 넣어야 하므로 반드시
# 한글 폰트를 등록해야 한다. 플랫폼마다 있는 폰트가 다르므로 후보를 순서대로
# 훑어 처음 발견된 것을 쓴다 (채점 환경이 macOS 가 아닐 수도 있다).
_FONT_CANDIDATES = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",        # macOS
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/malgun.ttf",                        # Windows
]


def _install_korean_font() -> str | None:
    """찾은 한글 폰트의 패밀리 이름을 돌려준다. 없으면 None."""
    for path in _FONT_CANDIDATES:
        if not Path(path).exists():
            continue
        try:
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
        except Exception:
            continue
    return None


_KOREAN_FONT = _install_korean_font()

__all__ = ["new_axes", "finish", "bar", "grouped_bar", "lines", "scatter"]

_COLORS = ["#1f3a5f", "#b4451f", "#3f7d6e", "#8a6a3f", "#6b5b8a", "#9199a3"]

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.prop_cycle": matplotlib.cycler(color=_COLORS),
    # 한글 폰트는 대부분 U+2212(진짜 빼기표)가 없다. True 로 두면 음수 눈금이
    # 다시 두부가 되므로 ASCII 하이픈을 쓰게 한다.
    "axes.unicode_minus": False,
})
if _KOREAN_FONT:
    plt.rcParams["font.family"] = [_KOREAN_FONT, "DejaVu Sans"]


def new_axes(title: str = "", xlabel: str = "", ylabel: str = "",
             figsize: tuple[float, float] = (6.4, 3.6)):
    fig, ax = plt.subplots(figsize=figsize)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return fig, ax


def finish(fig, path: Path) -> Path:
    fig.savefig(path)
    plt.close(fig)
    return path


def bar(labels: Sequence, values: Sequence, path: Path, title="", xlabel="", ylabel="",
        annotate: bool = True, rotate: int = 0):
    fig, ax = new_axes(title, xlabel, ylabel)
    pos = range(len(labels))
    bars = ax.bar(pos, values, width=0.62, color=_COLORS[0])
    ax.set_xticks(list(pos))
    ax.set_xticklabels([str(l) for l in labels], rotation=rotate,
                       ha="right" if rotate else "center")
    if annotate:
        for b, v in zip(bars, values):
            if v is None or v != v:
                continue
            ax.annotate(f"{v:.4g}", (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=7.5,
                        xytext=(0, 2), textcoords="offset points")
    return finish(fig, path)


def grouped_bar(labels: Sequence, series: dict[str, Sequence], path: Path,
                title="", xlabel="", ylabel="", rotate: int = 0):
    """series = {"계열 이름": [값...]} — 라벨 수와 길이가 같아야 한다."""
    fig, ax = new_axes(title, xlabel, ylabel)
    n = max(1, len(series))
    width = 0.8 / n
    for i, (name, vals) in enumerate(series.items()):
        pos = [j - 0.4 + width * (i + 0.5) for j in range(len(labels))]
        ax.bar(pos, vals, width=width * 0.92, label=name, color=_COLORS[i % len(_COLORS)])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([str(l) for l in labels], rotation=rotate,
                       ha="right" if rotate else "center")
    ax.legend(frameon=False, fontsize=8)
    return finish(fig, path)


def lines(x: Sequence, series: dict[str, Sequence], path: Path,
          title="", xlabel="", ylabel="", logx=False, logy=False, errorbars=None):
    fig, ax = new_axes(title, xlabel, ylabel)
    for i, (name, vals) in enumerate(series.items()):
        err = (errorbars or {}).get(name)
        if err is not None:
            ax.errorbar(x, vals, yerr=err, label=name, marker="o", markersize=3.5,
                        capsize=3, linewidth=1.4, color=_COLORS[i % len(_COLORS)])
        else:
            ax.plot(x, vals, label=name, marker="o", markersize=3.5,
                    linewidth=1.4, color=_COLORS[i % len(_COLORS)])
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8)
    return finish(fig, path)


def scatter(x: Sequence, y: Sequence, path: Path, title="", xlabel="", ylabel="",
            annotations: Sequence[str] | None = None):
    fig, ax = new_axes(title, xlabel, ylabel)
    ax.scatter(x, y, s=22, color=_COLORS[0], alpha=0.8, edgecolor="none")
    if annotations:
        for xi, yi, t in zip(x, y, annotations):
            ax.annotate(t, (xi, yi), fontsize=7, xytext=(3, 3), textcoords="offset points")
    return finish(fig, path)
