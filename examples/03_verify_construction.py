# -*- coding: utf-8 -*-
"""阶段④：按无应力索力正装施工，并做闭环检验。

需要 OpenSeesPy。流程：

1. 读阶段③得到的 ``Z_T``（或现场给定的一组张拉力）；
2. ``TowerShapeCalc.Formal_construction`` 正装到合龙；
3. 取 18 个主拱控制点的竖向位移 → ``forward_check`` 与线性式 ``A·T + b`` 对比。

``forward_check`` 的输出里，``max_abs_err`` 才是真正的闭环误差；
``identity`` 只是 ``W·dz`` 的模型恒等式残差（应接近 0，但那是恒等式，不算验证）。

用法::

    python examples/03_verify_construction.py --z Z_T.npy
    # 默认正装到数据中该塔的最后一个阶段；也可显式 --stage 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cableforce.config import (  # noqa: E402
    DEFAULT_TOWER, MATRIX_NPZ, MODEL_XLSX, SECTION_DIR, SECTION_TXT,
)
from cableforce.influence.tower import TowerShapeControl  # noqa: E402
from cableforce.model.bridge import CableStayedArchBridge  # noqa: E402
from cableforce.model.builder import BridgeBuilder  # noqa: E402
from cableforce.model.loader import ModelDataLoader  # noqa: E402
from cableforce.verify.forward import forward_check  # noqa: E402

# 控制点从建模参数表读取，顺序与 C1 的行顺序一致（不再写死节点号）
def _control_nodes(loader, tower: str):
    df = loader.ArchControlPoint_data
    sub = df[df["位置1"] == tower].sort_values("位置编号")
    nodes = [int(v) for v in sub["控点1"].tolist()]
    if not nodes:
        raise ValueError(f"建模参数表中找不到 {tower} 的控制点")
    return nodes


def main() -> int:
    ap = argparse.ArgumentParser(description="阶段④：正装施工与闭环验证")
    ap.add_argument("--z", required=True, help="阶段③输出的 Z_T (.npy)")
    ap.add_argument("--npz", default=str(MATRIX_NPZ), help="用来取 C1/C2/dxg 做闭环检验")
    ap.add_argument("--xlsx", default=str(MODEL_XLSX))
    ap.add_argument("--tower", default=DEFAULT_TOWER, choices=["左塔", "右塔"])
    ap.add_argument("--stage", type=int, default=None,
                    help="正装到的施工阶段号；缺省用数据中该塔的最后一个阶段")
    args = ap.parse_args()

    Z_T = np.load(args.z).reshape(-1, 1)

    loader = ModelDataLoader(
        excel_path=args.xlsx,
        sec_stress_folder=str(SECTION_DIR),
        sec_stress_filename=SECTION_TXT,
        verbose=False,
    )
    control_nodes = _control_nodes(loader, args.tower)
    print(f"{args.tower} 控制点 {len(control_nodes)} 个：{control_nodes}")

    if args.stage is None:
        sub = loader.DetachData[loader.DetachData["位置"] == args.tower]
        stage = int(sub["拆除阶段"].max())
    else:
        stage = args.stage
    Bridge = CableStayedArchBridge(**loader.bridge_kwargs(),
                                   g_factor=1.00, EigenValueAnalysis=True)
    builder = BridgeBuilder(Bridge, verbose=False,
                            demolition_stage=False, elePatternLoad=False)
    TowerShapeCalc = TowerShapeControl(
        Bridge, builder,
        loader.addMat, loader.addSec, loader.fiberSecData,
        loader.ControlCableEle_data, loader.TowerShape_data,
        loader.DetachData, loader.Arch_stress_data,
        SimplifyAnalysis=True, stress_calc=True,
        file_secStress_path=loader.file_secStress_path)

    print(f"正装施工到阶段 {stage} …")
    z_info, y_info, node_info = TowerShapeCalc.Formal_construction(
        Z_T, Z_T, stage, stage)

    from cableforce._opensees import ops
    dz = np.array([ops.nodeDisp(n)[2] for n in control_nodes], dtype=float)
    print(f"{len(dz)} 个控制点竖向位移 (mm): {np.array2string(dz, precision=4)}")

    with np.load(args.npz) as data:
        spec = {k: data[k] for k in ("C1", "C2", "dxg_dead") if k in data.files}
    res = forward_check(dz, Z_T, spec)
    print("\n闭环检验：")
    print(f"  max|dz - (A·T+b)| = {res['max_abs_err']:.6e} mm   ← 真正要看的误差")
    print(f"  ‖W·dz‖ (恒等式)   = {res['identity']:.3e}          ← 模型恒等式，非验证")
    print(f"  eta               = {res['eta']:.3e}")
    print(f"  k={res['k']}, rank(C1)={res['rank_C1']}")
    print("  （demo 仅验证链路可跑通；该误差数值不作为控制效果指标）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
