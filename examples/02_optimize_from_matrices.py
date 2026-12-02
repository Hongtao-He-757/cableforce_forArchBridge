# -*- coding: utf-8 -*-
"""阶段③：只用影响矩阵求无应力索力 —— **不需要 OpenSees**。

这是最快的一条复现路径：读阶段②存下的 ``.npz`` + 建模参数表，
几秒钟就能得到 ``Z_T``，适合做回归测试或快速试参数。

用法::

    python examples/02_optimize_from_matrices.py
    python examples/02_optimize_from_matrices.py --delta 50 --objective balance
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cableforce.config import (  # noqa: E402
    CABLE_SAFETY_FACTOR, DEFAULT_CABLE_MIN, DEFAULT_KOUTA, DEFAULT_STRESS,
    DEFAULT_TOWER, MATRIX_NPZ, MODEL_XLSX, SECTION_DIR, SECTION_TXT,
)
from cableforce.model.loader import ModelDataLoader  # noqa: E402
from cableforce.optimize.process import (  # noqa: E402
    CalcAllProcess, CalcFloorProcess, ProcessContext,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="阶段③：由影响矩阵求解无应力索力")
    ap.add_argument("--npz", default=str(MATRIX_NPZ))
    ap.add_argument("--xlsx", default=str(MODEL_XLSX))
    ap.add_argument("--tower", default=DEFAULT_TOWER, choices=["左塔", "右塔"])
    ap.add_argument("--objective", choices=["floor", "balance"], default="floor")
    ap.add_argument("--delta", type=float, default=DEFAULT_KOUTA, help="扣塔偏位限值 (mm)")
    ap.add_argument("--arch", type=float, default=5.0, help="线形目标 (mm)，仅 balance 用")
    ap.add_argument("--cable-min", type=float, default=DEFAULT_CABLE_MIN, help="索力下限 (t)")
    ap.add_argument("--stress", type=float, default=DEFAULT_STRESS, help="应力上限 (MPa)")
    ap.add_argument("--K", type=float, default=CABLE_SAFETY_FACTOR, help="索力安全系数")
    ap.add_argument("--save", default="", help="把 Z_T 存成 .npy，供阶段④使用")
    args = ap.parse_args()

    loader = ModelDataLoader(
        excel_path=args.xlsx,
        sec_stress_folder=str(SECTION_DIR),
        sec_stress_filename=SECTION_TXT,
        verbose=False,
    )
    ctx = ProcessContext.from_npz(args.npz, loader=loader)
    print(f"影响矩阵 : {Path(args.npz).name}")
    print(f"规模     : C1{ctx.C1.shape}  C2{ctx.C2.shape}  "
          f"Cable_matrix{ctx.Cable_matrix.shape}")

    if args.objective == "floor":
        T, info = CalcFloorProcess(ctx, args.tower, args.delta,
                                   args.cable_min, args.stress,
                                   cable_safety_factor=args.K)
        fl = info.get("floor") or {}
        if "eps" in fl:
            print(f"\n精度地板 : eps={fl['eps']:.6f} mm | 实算={fl['achieved']:.6f} mm "
                  f"| gap={fl['gap'] * 100:+.4f}%")
            print(f"最省索力 : max 阶段索力={fl['max_force']:.3f} t | "
                  f"max Z_T={fl['max_T']:.3f} | min Z_T={fl['min_T']:.3f}")
        else:
            print(f"\n精度地板 : 未求得（status={fl.get('status', 'infeasible')}）；"
                  f"demo 仅演示流程，缩减模型不可行属预期")
    else:
        T, _c1, _c2, _dxg, _im, _dxv, info = CalcAllProcess(
            ctx, args.tower, args.arch, args.delta, args.cable_min, args.stress,
            flag=[1, 1, 1, 1], cable_safety_factor=args.K)

    flat = np.asarray(T, dtype=float).ravel()
    print(f"\nZ_T（{flat.size} 根，t）：")
    for i in range(0, flat.size, 6):
        print("  " + "  ".join(f"{v:9.3f}" for v in flat[i:i + 6]))

    if args.save:
        np.save(args.save, np.asarray(T, dtype=float))
        print(f"\n已保存 Z_T: {args.save}")

    print("\n[摘要] " + json.dumps({
        "tower": args.tower, "objective": args.objective, "delta_mm": args.delta,
        "feasible": bool(info.get("feasible")),
        "method": info.get("method"),
        "max_Z_T": float(flat.max()), "min_Z_T": float(flat.min()),
    }, ensure_ascii=False))
    if not info.get("feasible"):
        print("[注] demo 仅演示流程；feasible=False 不代表代码错误，也不作为控制效果依据。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
