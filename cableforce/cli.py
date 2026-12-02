# -*- coding: utf-8 -*-
"""命令行入口。

用法::

    python -m cableforce.cli info
    python -m cableforce.cli optimize --delta 30 --objective floor
    python -m cableforce.cli sweep --deltas 10 20 25 30 32

安装后用 ``cableforce`` 命令等价调用。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

from .config import (
    CABLE_SAFETY_FACTOR,
    DEFAULT_ARCH_TARGET,
    DEFAULT_CABLE_MIN,
    DEFAULT_KOUTA,
    DEFAULT_STRESS,
    DEFAULT_SWEEP,
    DEFAULT_TOWER,
    MATRIX_NPZ,
    MODEL_XLSX,
    SECTION_DIR,
    SECTION_TXT,
)


# ---------------------------------------------------------------------------
# 公共
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cableforce",
        description="斜拉扣挂拱桥索力优化：阶段③（求解）+ 阶段④（索力表）。",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--npz", default=str(MATRIX_NPZ), help="阶段②导出的影响矩阵")
    common.add_argument("--xlsx", default=str(MODEL_XLSX), help="建模参数表（算索力上限用）")
    common.add_argument("--tower", default=DEFAULT_TOWER, choices=["左塔", "右塔"])
    common.add_argument("--no-loader", action="store_true", help="不装载参数表，即不设索力上限")
    common.add_argument("--K", type=float, default=CABLE_SAFETY_FACTOR, help="索力安全系数")
    common.add_argument("--cable-min", type=float, default=DEFAULT_CABLE_MIN, help="索力下限 (t)")
    common.add_argument("--stress", type=float, default=DEFAULT_STRESS, help="应力上限 (MPa)")

    o = sub.add_parser("optimize", parents=[common], help="求无应力索力 Z_T")
    o.add_argument("--objective", choices=["floor", "balance"], default="floor")
    o.add_argument("--delta", type=float, default=DEFAULT_KOUTA, help="扣塔偏位限值 (mm)")
    o.add_argument("--arch", type=float, default=DEFAULT_ARCH_TARGET, help="线形目标 (mm)，仅 balance")
    o.add_argument("--json", action="store_true", help="以 JSON 输出")

    s = sub.add_parser("sweep", parents=[common], help="塔偏限值扫描")
    s.add_argument("--deltas", type=float, nargs="+", default=list(DEFAULT_SWEEP))

    sub.add_parser("info", parents=[common], help="打印矩阵规模与秩")
    return p


def _load_ctx(args):
    from .model.loader import ModelDataLoader
    from .optimize.process import ProcessContext

    loader = None
    if not args.no_loader:
        xlsx = Path(args.xlsx)
        if xlsx.exists():
            loader = ModelDataLoader(
                excel_path=str(xlsx),
                sec_stress_folder=str(SECTION_DIR),
                sec_stress_filename=SECTION_TXT,
                verbose=False,
            )
        else:
            print(f"[warn] 找不到 {xlsx}，本次不设索力上限", file=sys.stderr)
    return ProcessContext.from_npz(args.npz, loader=loader)


def _print_Z(T):
    flat = np.asarray(T, dtype=float).ravel()
    print(f"\nZ_T（无应力索力，{flat.size} 根，单位 t）：")
    for i in range(0, flat.size, 6):
        print("  " + "  ".join(f"{v:9.3f}" for v in flat[i:i + 6]))


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------

def _cmd_info(args):
    ctx = _load_ctx(args)
    print(f"矩阵文件 : {args.npz}")
    for k in ctx.MATRIX_KEYS:
        v = getattr(ctx, k)
        shape = getattr(v, "shape", None)
        print(f"  {k:26s} {str(shape):>18s}")
    print(f"\nrank(C1) = {np.linalg.matrix_rank(ctx.C1)}")
    print(f"k = {ctx.C1.shape[0]}（控制点数）, m = {ctx.C2.shape[1]}（索数）")
    return 0


def _cmd_optimize(args):
    from .optimize.process import CalcAllProcess, CalcFloorProcess

    ctx = _load_ctx(args)
    K = args.K if args.K and args.K > 0 else None

    redirect = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with redirect:
        if args.objective == "floor":
            T, info = CalcFloorProcess(ctx, args.tower, args.delta, args.cable_min,
                                       args.stress, cable_safety_factor=K)
            fl = info.get("floor") or {}
        else:
            T, _c1, _c2, _dxg, _im, _dxv, info = CalcAllProcess(
                ctx, args.tower, args.arch, args.delta, args.cable_min, args.stress,
                flag=[1, 1, 1, 1], cable_safety_factor=K)
            fl = {}

    if args.json:
        floor_json = {k: float(v) for k, v in fl.items() if isinstance(v, (int, float))}
        if "gap" in floor_json:      # solver 里 gap 是比例，这里统一改成百分比输出
            floor_json["gap_pct"] = floor_json.pop("gap") * 100.0
        payload = {
            "objective": args.objective,
            "tower": args.tower,
            "delta_mm": args.delta,
            "Z_T": np.asarray(T, dtype=float).ravel().tolist(),
            "floor": floor_json,
            "feasible": bool(info.get("feasible")),
            "norm_T": float(info.get("norm", float("nan"))),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if fl:
        if "eps" in fl:
            print(f"[floor] eps={fl['eps']:.6f} mm | 实算 max|dz|={fl['achieved']:.6f} mm "
                  f"| gap={fl['gap'] * 100:+.4f}% | 最省索力={fl['max_force']:.3f} t")
        else:
            print(f"[floor] status={fl.get('status', 'infeasible')} | "
                  f"feasible={info.get('feasible')} —— demo 仅演示流程，"
                  f"缩减模型不可行属预期")
    print(f"[solve] method={info.get('method')} | feasible={info.get('feasible')} "
          f"| ||T||={float(info.get('norm', float('nan'))):.4f}")
    _print_Z(T)
    return 0


def _cmd_sweep(args):
    from .optimize.floor import sweep_tower_limit
    from .optimize.process import ProcessContext
    from .optimize.safety import CableForceSafetyLimit

    ctx = _load_ctx(args)
    spec = {k: getattr(ctx, k) for k in ProcessContext.MATRIX_KEYS}
    spec["target_cableForce"] = args.cable_min
    spec["target_stress"] = args.stress
    if ctx.loader is not None and args.K:
        lim = CableForceSafetyLimit(ctx.loader, args.tower,
                                    safety_factor=args.K, verbose=False)
        spec["target_cableForce_upper"] = lim["T_upper"]

    df = sweep_tower_limit(spec, list(args.deltas))
    with np.printoptions(suppress=True, precision=4):
        print(df.to_string(index=False))
    return 0


def main(argv=None):
    args = _build_parser().parse_args(argv)
    return {"info": _cmd_info, "optimize": _cmd_optimize, "sweep": _cmd_sweep}[args.cmd](args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
