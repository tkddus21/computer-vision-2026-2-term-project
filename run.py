#!/usr/bin/env python3
"""파노라마 프로젝트 단일 진입점.

명세 3절: "각 실험이 커맨드라인 플래그 하나로 재현 가능할 것."

    python run.py --selftest                 # 촬영 전에도 배관 검증 (합성 데이터)
    python run.py --exp e3                   # 실험 하나
    python run.py --exp all                  # 전체 실험 + 통계 덤프
    python run.py --panorama                 # 최종 파노라마
    python run.py --panorama --reference first --out results/pano_first

결과는 results/<실험>/ 에 stats.json · table.csv · fig_*.png 로 쌓인다.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from cvpano import NotYetImplemented, PROJECT_DIR, cache
from cvpano.config import PipelineConfig
from cvpano.imageio import save_image
from experiments import Context, EXPERIMENT_IDS, get_experiment


# ──────────────────────────────── 자기검증 ────────────────────────────────
def _probe(name, fn, check=None):
    """스텁 하나를 호출해 보고 (상태, 메시지) 를 돌려준다."""
    try:
        out = fn()
    except NotYetImplemented:
        return "todo", "아직 비어 있음"
    except NotImplementedError as exc:
        return "todo", str(exc).split("\n")[0]
    except Exception as exc:
        return "fail", f"{type(exc).__name__}: {exc}"
    if check:
        try:
            problem = check(out)
        except Exception as exc:
            return "fail", f"검사 중 오류 {type(exc).__name__}: {exc}"
        if problem:
            return "fail", problem
    return "ok", ""


def selftest(verbose: bool = True) -> int:
    """촬영 전에도 돌아가는 단계별 점검.

    각 스텁을 작은 입력으로 호출해 ✓ / 미구현 / 실패 를 표로 보여주고,
    **다음에 채워야 할 함수**를 알려준다.
    """
    from cvpano import blend, describe, detect, filters, homography, match, warp
    from cvpano.config import DetectorConfig, DescriptorConfig, MatchConfig, RansacConfig
    from tools.synthetic import homography_error, synthetic_frames

    rng = np.random.default_rng(0)
    img = rng.random((64, 80)).astype(np.float32)
    det_cfg, desc_cfg = DetectorConfig(), DescriptorConfig()

    def same_shape(a):
        return None if getattr(a, "shape", None) == img.shape else f"shape {getattr(a,'shape',None)} != {img.shape}"

    probes = [
        ("filters.gaussian_kernel1d", lambda: filters.gaussian_kernel1d(1.2),
         lambda k: None if (np.ndim(k) == 1 and len(k) % 2 == 1 and abs(float(np.sum(k)) - 1) < 1e-5)
         else f"1D 홀수 길이에 합 1 이어야 함 (len={np.shape(k)}, sum={float(np.sum(k)):.4f})"),
        ("filters.convolve_separable",
         lambda: filters.convolve_separable(img, filters.gaussian_kernel1d(1.2)), same_shape),
        ("filters.gaussian_blur", lambda: filters.gaussian_blur(img, 1.6), same_shape),
        ("filters.sobel_xy", lambda: filters.sobel_xy(img),
         lambda g: None if (isinstance(g, tuple) and len(g) == 2 and g[0].shape == img.shape)
         else "(Ix, Iy) 튜플이어야 함"),
        ("filters.max_filter", lambda: filters.max_filter(img, 3), same_shape),
        ("filters.downsample2", lambda: filters.downsample2(img),
         lambda a: None if a.shape[0] <= img.shape[0] // 2 + 1 else f"크기가 안 줄었음 {a.shape}"),
        ("detect.harris", lambda: detect.harris(img, det_cfg),
         lambda k: None if hasattr(k, "xy") else "Keypoints 를 반환해야 함"),
        ("detect.build_scale_space", lambda: detect.build_scale_space(img, det_cfg),
         lambda s: None if len(s) == det_cfg.n_octaves else f"옥타브 {len(s)} != {det_cfg.n_octaves}"),
        ("detect.sift_detect", lambda: detect.sift_detect(img, det_cfg),
         lambda k: None if hasattr(k, "xy") else "Keypoints 를 반환해야 함"),
        ("describe.dominant_orientation",
         lambda: describe.dominant_orientation(img, detect.harris(img, det_cfg), desc_cfg)),
        ("describe.sift_descriptor",
         lambda: describe.describe_keypoints(img, detect.harris(img, det_cfg), desc_cfg),
         lambda r: None if (isinstance(r, tuple) and r[1].shape[1] == 128
                            and len(r[0]) == len(r[1]))
         else "(kp, desc) 이고 desc 는 (M,128), len(kp)==len(desc) 여야 함"),
        ("match.pairwise_sq_distances",
         lambda: match.pairwise_sq_distances(rng.random((7, 128)).astype(np.float32),
                                             rng.random((9, 128)).astype(np.float32)),
         lambda d: None if d.shape == (7, 9) else f"shape {d.shape} != (7, 9)"),
        ("match.match_descriptors",
         lambda: match.match_descriptors(rng.random((20, 128)).astype(np.float32),
                                         rng.random((22, 128)).astype(np.float32),
                                         MatchConfig())),
        ("homography.normalize_points", lambda: homography.normalize_points(rng.random((12, 2)) * 900),
         lambda r: None if (isinstance(r, tuple) and np.shape(r[1]) == (3, 3))
         else "(xy_n, T) 이고 T 는 3×3 이어야 함"),
        ("homography.dlt", _dlt_probe, _dlt_check),
        ("homography.ransac_homography", _ransac_probe,
         lambda r: None if getattr(r, "n_inliers", 0) >= 18
         else f"깨끗한 20점 중 인라이어가 {getattr(r,'n_inliers','?')}개뿐"),
        ("warp.bilinear_sample",
         lambda: warp.bilinear_sample(img, np.array([1.5, 2.5]), np.array([1.5, 2.5]))),
        ("warp.inverse_warp",
         lambda: warp.inverse_warp(img, np.eye(3), (80, 64), "bilinear"),
         lambda r: None if (r.mask.sum() > 0.9 * img.size and r.n_holes == 0)
         else f"항등 워핑인데 덮인 화소 {int(r.mask.sum())}, 구멍 {r.n_holes}"),
        ("warp.forward_warp",
         lambda: warp.forward_warp(img, np.eye(3), (80, 64), "nearest")),
        ("blend.distance_transform_edt",
         lambda: blend.distance_transform_edt(np.pad(np.ones((20, 30), bool), 4)),
         lambda d: None if abs(float(d.max()) - 10.0) < 1.5
         else f"28×38 안쪽 20×30 블록의 최대 거리가 10 근처여야 하는데 {float(d.max()):.2f}"),
        ("blend.alpha_map", _alpha_probe,
         lambda a: None if (0.0 <= float(np.min(a)) and float(np.max(a)) <= 1.0)
         else f"α 가 [0,1] 밖: {float(np.min(a)):.2f}~{float(np.max(a)):.2f}"),
    ]

    print("\n자기검증 — 단계별 점검 (합성 데이터, 촬영 불필요)")
    print("=" * 74)
    todo_first = None
    counts = {"ok": 0, "todo": 0, "fail": 0}
    for name, fn, *rest in probes:
        status, msg = _probe(name, fn, rest[0] if rest else None)
        counts[status] += 1
        mark = {"ok": "✓", "todo": "·", "fail": "✗"}[status]
        print(f"  {mark} {name:34s} {msg}")
        if status == "todo" and todo_first is None:
            todo_first = name
        if status == "fail" and todo_first is None:
            todo_first = name

    print("-" * 74)
    print(f"  통과 {counts['ok']}   미구현 {counts['todo']}   실패 {counts['fail']}")

    if counts["todo"] or counts["fail"]:
        print(f"\n다음에 채울 함수:  {todo_first}")
        print("  해당 함수의 docstring 에 수식·배열 shape·함정이 적혀 있습니다.")
        print("  채운 뒤 다시:  python run.py --selftest")
        return 1

    # 전부 구현됐으면 끝에서 끝까지 — 정답 호모그래피와 비교
    print("\n모든 단계 구현됨 → 합성 스윕으로 끝에서 끝까지 검증")
    print("  (배관 점검이므로 **알려진 양호 설정**으로 돈다: 창 = 3σ + 삼선형 + 가우시안 가중.")
    print("   강의 그대로의 기준선은 합성 스윕에서 무너지는데, 그 비교가 바로 E1b 다.)")
    from cvpano.pipeline import build_panorama
    frames, truth = synthetic_frames(n=4, size=(480, 270), sweep_deg=40, seed=0)
    good = PipelineConfig().with_(descriptor=dict(scale_adaptive_window=True,
                                                  trilinear_interp=True,
                                                  gaussian_weighting=True))
    res = build_panorama(frames, good, use_cache=False, verbose=verbose)
    errs = []
    for i, p in enumerate(res.pairs):
        if p.H is None:
            print(f"  ✗ 쌍 {i}: 호모그래피 추정 실패")
            continue
        e = homography_error(p.H, truth[i], (480, 270))
        errs.append(e)
        print(f"  쌍 {i}: 정답 대비 모서리 오차 {e:.2f} px  (인라이어 {p.ransac.n_inliers})")
    if res.panorama is not None:
        out = PROJECT_DIR / "results" / "selftest" / "panorama.jpg"
        save_image(out, res.panorama)
        print(f"  파노라마 저장: {out}")
    if errs and max(errs) < 3.0:
        print(f"\n✓ 전 단계 정상. 최대 모서리 오차 {max(errs):.2f} px (3 px 미만)")
        return 0
    print(f"\n⚠ 모서리 오차가 큽니다 (최대 {max(errs) if errs else float('nan'):.2f} px). "
          f"체이닝 순서나 DLT 부호를 의심하세요.")
    return 1


def _dlt_probe():
    from cvpano.homography import dlt
    rng = np.random.default_rng(3)
    H_true = np.array([[1.03, 0.02, 14.0], [-0.015, 0.98, -7.0], [2e-5, 1e-5, 1.0]])
    src = rng.random((9, 2)) * 400 + 50
    q = np.c_[src, np.ones(9)] @ H_true.T
    return dlt(src, q[:, :2] / q[:, 2:3], normalize=True), H_true, src


def _dlt_check(out):
    from cvpano.homography import apply_homography
    H, H_true, src = out
    if H is None:
        return "None 을 반환함"
    d = np.linalg.norm(apply_homography(H, src) - apply_homography(H_true, src), axis=1).max()
    return None if d < 1e-3 else f"정확한 9점 대응인데 오차가 {d:.3g} px"


def _ransac_probe():
    from cvpano.config import RansacConfig
    from cvpano.homography import ransac_homography
    rng = np.random.default_rng(5)
    H_true = np.array([[1.02, 0.01, 11.0], [-0.01, 1.01, -5.0], [1e-5, 0.0, 1.0]])
    src = rng.random((20, 2)) * 400 + 50
    q = np.c_[src, np.ones(20)] @ H_true.T
    dst = q[:, :2] / q[:, 2:3]
    return ransac_homography(src, dst, RansacConfig(iterations=200, tau=2.0, seed=0))


def _alpha_probe():
    from cvpano.blend import alpha_map
    a = np.zeros((40, 60), bool); a[:, :40] = True
    b = np.zeros((40, 60), bool); b[:, 20:] = True
    return alpha_map(a, b, 10.0)


# ──────────────────────────────── 파노라마 ────────────────────────────────
def run_panorama(ctx: Context, which: str = "set1") -> int:
    from cvpano.pipeline import build_panorama
    frames = ctx.frames(which)
    res = build_panorama(frames, ctx.base_cfg, ctx.use_cache, verbose=ctx.verbose)

    out_dir = ctx.out_root / f"panorama_{which}_{ctx.base_cfg.reference}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if res.panorama is not None:
        p = save_image(out_dir / "panorama.jpg", res.panorama)
        print(f"\n파노라마 저장: {p}")
    else:
        print("\n파노라마를 만들지 못했습니다 (호모그래피 추정 실패).")

    import json
    payload = {"summary": res.summary(), "config": ctx.base_cfg.to_dict(),
               "pairs": [p.as_row() for p in res.pairs], "warps": res.warp_rows}
    (out_dir / "stats.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                                   default=str), encoding="utf-8")
    print(f"통계 저장: {out_dir / 'stats.json'}")
    for k, v in res.summary().items():
        print(f"  {k:26s} {v}")
    return 0 if res.panorama is not None else 1


# ──────────────────────────────── 메인 ────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="파노라마 파이프라인 — 실험 실행기",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="예)  python run.py --selftest\n"
               "     python run.py --exp e4\n"
               "     python run.py --exp all\n"
               "     python run.py --panorama --reference middle")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--exp", metavar="ID",
                      help="실험 하나 또는 all. " + " / ".join(EXPERIMENT_IDS))
    mode.add_argument("--panorama", action="store_true", help="최종 파노라마를 만든다")
    mode.add_argument("--selftest", action="store_true",
                      help="합성 데이터로 단계별 점검 (촬영 전에도 가능)")

    p.add_argument("--frames", default="data/set1_frames", help="Set 1 프레임 폴더")
    p.add_argument("--frames2", default="data/set2_frames", help="Set 2 프레임 폴더")
    p.add_argument("--checkpoints", default="data/checkpoints.json", help="Set 1 체크포인트 JSON")
    p.add_argument("--checkpoints2", default="data/checkpoints_set2.json",
                   help="Set 2 체크포인트 JSON — E9 가 가까운 물체 위 재투영 오차를 재는 데 쓴다")
    p.add_argument("--out", default="results", help="결과 폴더")
    p.add_argument("--set", choices=["set1", "set2"], default="set1",
                   help="--panorama 가 쓸 세트")

    p.add_argument("--reference", choices=["first", "middle", "last"], default="middle")
    p.add_argument("--detector", choices=["harris", "sift"], default="sift")
    p.add_argument("--descriptor", choices=["improved", "baseline"], default="improved",
                   help="improved(기본) = 창 3σ 비례 + 삼선형 + 가우시안 가중. "
                        "baseline = 강의 그대로(16×16 고정). E1a·E1b 는 이 값과 무관하게 "
                        "두 설정을 모두 직접 돈다")
    p.add_argument("--ratio", type=float, default=0.75, help="비율 검정 임계 (0 이면 끔)")
    p.add_argument("--iterations", type=int, default=500, help="RANSAC 반복 수")
    p.add_argument("--tau", type=float, default=3.0, help="RANSAC 인라이어 임계 (px)")
    p.add_argument("--band", type=float, default=50.0, help="블렌딩 띠 폭 (음수면 겹침 전체)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="프레임 수 제한 (빠른 점검용)")

    p.add_argument("--synthetic", action="store_true",
                   help="실제 프레임 대신 합성 스윕을 쓴다 (촬영 전 실험 점검)")
    p.add_argument("--no-cache", action="store_true", help="특징점 캐시를 쓰지 않는다")
    p.add_argument("--clear-cache", action="store_true", help="캐시를 비우고 시작")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)

    if a.clear_cache:
        print(f"캐시 {cache.clear()}개 삭제")
    if a.no_cache:
        cache.set_enabled(False)

    if a.selftest:
        return selftest(verbose=not a.quiet)

    # E2~E9 는 '동작하는 파이프라인' 위에서 각자의 변수만 바꿔야 한다.
    # 강의 기준선 디스크립터(16×16 고정 창)는 스케일 변화에서 무너지는 것이
    # E1a·E1b 로 측정되므로, 나머지 실험의 기본값은 개선본으로 둔다.
    # (이 선택 자체를 보고서 2.4절 '강의 밖에서 필요했던 것'에 적을 것.)
    desc_kw = dict(scale_adaptive_window=True, trilinear_interp=True,
                   gaussian_weighting=True) if a.descriptor == "improved" else {}
    cfg = PipelineConfig().with_(
        detector=dict(kind=a.detector),
        descriptor=desc_kw,
        matcher=dict(ratio=None if a.ratio <= 0 else a.ratio),
        ransac=dict(iterations=a.iterations, tau=a.tau, seed=a.seed),
        blend=dict(band_px=None if a.band < 0 else a.band),
        reference=a.reference,
    )
    ctx = Context(base_cfg=cfg, frames_dir=Path(a.frames), frames2_dir=Path(a.frames2),
                  checkpoints_path=Path(a.checkpoints),
                  checkpoints2_path=Path(a.checkpoints2), out_root=Path(a.out),
                  seed=a.seed, limit=a.limit, use_cache=not a.no_cache,
                  verbose=not a.quiet, synthetic=a.synthetic)

    if a.panorama:
        try:
            return run_panorama(ctx, a.set)
        except NotYetImplemented as exc:
            print(f"\n중단 — {exc}")
            print("  python run.py --selftest  로 남은 스텁을 확인하세요.")
            return 1
        except FileNotFoundError as exc:
            print(f"\n중단 — 입력 파일 없음:\n{exc}")
            return 1

    ids = EXPERIMENT_IDS if a.exp == "all" else [a.exp]
    for exp_id in ids:
        if exp_id not in EXPERIMENT_IDS:
            print(f"알 수 없는 실험: {exp_id!r}. 가능: {', '.join(EXPERIMENT_IDS)}")
            return 2

    failed = []
    for exp_id in ids:
        print(f"\n{'='*74}\n[{exp_id}] 시작\n{'='*74}")
        t0 = time.perf_counter()
        try:
            rec = get_experiment(exp_id)(ctx)
            rec.save()
            print(f"[{exp_id}] 완료 ({time.perf_counter()-t0:.1f}s)")
        except NotYetImplemented as exc:
            print(f"\n[{exp_id}] 중단 — {exc}")
            print("  python run.py --selftest  로 남은 스텁을 확인하세요.")
            failed.append(exp_id)
            if a.exp != "all":
                return 1
        except FileNotFoundError as exc:
            print(f"\n[{exp_id}] 중단 — 입력 파일 없음:\n{exc}")
            failed.append(exp_id)
        except Exception:
            print(f"\n[{exp_id}] 오류:")
            traceback.print_exc()
            failed.append(exp_id)

    if failed:
        print(f"\n실패/중단: {', '.join(failed)}")
        return 1
    print(f"\n전체 완료. 결과는 {ctx.out_root}/ 아래에 있습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
