"""실험 통계 기록기.

명세 4절: "보고서의 모든 숫자는 제출된 코드와 통계 파일로 재현 가능해야 한다."
그래서 모든 실험 결과에 **설정 전체·시드·환경·시각**을 함께 저장한다.
나중에 보고서의 어떤 수치든 stats.json 하나로 역추적할 수 있어야 한다.

출력: results/<exp>/stats.json  와 같은 내용의 results/<exp>/table.csv
"""
from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from . import PROJECT_DIR

__all__ = ["Recorder", "environment"]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=PROJECT_DIR, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def environment() -> dict[str, Any]:
    """재현에 필요한 환경 정보."""
    versions: dict[str, str] = {}
    for name in ("numpy", "cv2", "matplotlib"):
        try:
            versions[name] = __import__(name).__version__
        except Exception:
            versions[name] = "n/a"
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "packages": versions, "git_commit": _git_commit()}


class Recorder:
    """실험 하나의 결과를 모아 저장한다.

        rec = Recorder("e4", config=cfg)
        rec.add_row(iterations=100, tau=3.0, n_inliers=241)
        rec.set("best_tau", 3.0)
        fig.savefig(rec.figure_path("inliers"))
        rec.save()
    """

    def __init__(self, exp_id: str, out_root: str | Path = "results",
                 config: Any = None, seed: int | None = None,
                 description: str = "", prediction: str = ""):
        self.exp_id = exp_id
        self.dir = Path(out_root) / exp_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}
        self.figures: list[str] = []
        self.images: list[str] = []
        self.config = config
        self.seed = seed
        self.description = description
        # 명세 2.3절: "실험마다 실행 전 예측을 먼저 쓸 것". 코드에 남겨두면 잊지 않는다.
        self.prediction = prediction
        self.started = datetime.now().astimezone().isoformat(timespec="seconds")

    # ── 수집 ──
    def add_row(self, **kw: Any) -> dict[str, Any]:
        row = {k: _jsonable(v) for k, v in kw.items()}
        self.rows.append(row)
        return row

    def set(self, key: str, value: Any) -> None:
        self.summary[key] = _jsonable(value)

    def figure_path(self, name: str, ext: str = "png") -> Path:
        p = self.dir / f"fig_{name}.{ext}"
        self.figures.append(p.name)
        return p

    def image_path(self, name: str, ext: str = "jpg") -> Path:
        p = self.dir / f"img_{name}.{ext}"
        self.images.append(p.name)
        return p

    # ── 저장 ──
    def save(self, verbose: bool = True) -> Path:
        payload = {
            "experiment": self.exp_id,
            "description": self.description,
            "prediction": self.prediction,
            "started": self.started,
            "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
            "seed": self.seed,
            "config": self.config.to_dict() if hasattr(self.config, "to_dict") else self.config,
            "environment": environment(),
            "summary": self.summary,
            "n_rows": len(self.rows),
            "rows": self.rows,
            "figures": sorted(set(self.figures)),
            "images": sorted(set(self.images)),
        }
        json_path = self.dir / "stats.json"
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        if self.rows:
            fields: list[str] = []
            for row in self.rows:                      # 등장 순서를 지키며 합집합
                for k in row:
                    if k not in fields:
                        fields.append(k)
                        
            with (self.dir / "table.csv").open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for row in self.rows:
                    w.writerow(row)

        if verbose:
            print(f"  → {json_path}  ({len(self.rows)} rows"
                  + (f", {len(set(self.figures))} figures" if self.figures else "") + ")")
        return json_path

    # ── 콘솔 표 출력 (보면서 확인용) ──
    def print_table(self, columns: list[str] | None = None, max_rows: int = 30) -> None:
        if not self.rows:
            return
        if columns is None:
            columns = []
            for row in self.rows:
                for k in row:
                    if k not in columns:
                        columns.append(k)
        cols = columns
        widths = {c: max(len(str(c)), *(len(_fmt(r.get(c, ""))) for r in self.rows)) for c in cols}
        line = "  ".join(str(c).ljust(widths[c]) for c in cols)
        print("    " + line)
        print("    " + "-" * len(line))
        for r in self.rows[:max_rows]:
            print("    " + "  ".join(_fmt(r.get(c, "")).ljust(widths[c]) for c in cols))
        if len(self.rows) > max_rows:
            print(f"    … 외 {len(self.rows) - max_rows}행")


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _jsonable(v: Any) -> Any:
    """numpy 스칼라/배열을 JSON 이 받을 수 있는 형태로."""
    import numpy as np
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return f if f == f and abs(f) != float("inf") else str(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, float) and (v != v or abs(v) == float("inf")):
        return str(v)            # NaN/Inf 는 문자열로 (JSON 표준에 없다)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    return v
