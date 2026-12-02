# -*- coding: utf-8 -*-
"""阶段① + ②：建模 → 提取影响矩阵 → 保存 ``.npz``。

需要 OpenSeesPy。计算量较大（要建整座桥并逐索做影响矩阵），
单次运行通常数分钟到十几分钟，取决于机器。

用法::

    python examples/01_build_model_and_matrices.py
    python examples/01_build_model_and_matrices.py --tower 右塔 --out matrix_right.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# 未安装时也能从仓库根目录直接运行示例
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cableforce.config import (  # noqa: E402
    DEFAULT_TOWER, MODEL_XLSX, SECTION_DIR, SECTION_TXT,
)
from cableforce.influence.arch import ArchTheoryDataExtraction  # noqa: E402
from cableforce.influence.tower import TowerShapeControl  # noqa: E402
from cableforce.model.bridge import CableStayedArchBridge  # noqa: E402
from cableforce.model.builder import BridgeBuilder  # noqa: E402
from cableforce.model.loader import ModelDataLoader  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="阶段①②：建模与影响矩阵提取")
    ap.add_argument("--xlsx", default=str(MODEL_XLSX))
    ap.add_argument("--tower", default=DEFAULT_TOWER, choices=["左塔", "右塔"])
    ap.add_argument("--out", default="matrix_from_example.npz",
                    help="输出 .npz（默认写到当前目录，避免覆盖随包 demo 数据）")
    args = ap.parse_args()

    # ---- ① 建模 ----
    print("[1/3] 读取建模参数表 …")
    loader = ModelDataLoader(
        excel_path=args.xlsx,
        sec_stress_folder=str(SECTION_DIR),
        sec_stress_filename=SECTION_TXT,
    )
    print(f"      索数 {len(loader.ControlCableEle_data)}，"
          f"控制点 {len(loader.ArchControlPoint_data)}")

    print("[2/3] 建立模型与阶段驱动器 …")
    Bridge = CableStayedArchBridge(**loader.bridge_kwargs(),
                                   g_factor=1.00,
                                   EigenValueAnalysis=True)
    builder = BridgeBuilder(Bridge, verbose=False,
                            demolition_stage=False, elePatternLoad=False)

    ArchControl = ArchTheoryDataExtraction(
        Bridge, builder, 1,
        loader.ArchControlPoint_data, loader.ControlCableEle_data,
        loader.EmbeddedSegment_data, loader.ControlCableEle_KouBeiSuo_data,
        loader.Arch_stress_data,
        stress_calc=True, file_secStress_path=loader.file_secStress_path)

    TowerShapeCalc = TowerShapeControl(
        Bridge, builder,
        loader.addMat, loader.addSec, loader.fiberSecData,
        loader.ControlCableEle_data, loader.TowerShape_data,
        loader.DetachData, loader.Arch_stress_data,
        SimplifyAnalysis=True, stress_calc=True,
        file_secStress_path=loader.file_secStress_path)

    # ---- ② 影响矩阵 ----
    print("[3/3] 提取影响矩阵 …")
    tower = args.tower
    C1, C1_stress_ImpactMatrix = ArchControl.C1Calc("仅裸拱", "嵌补段", tower)
    dzg_dead, dzg_stress_ImpactMatrix = ArchControl.dxgCalc("仅裸拱", "嵌补段", tower)
    C2, C2_stress_ImpactMatrix = ArchControl.C2Calc(tower)
    dxg_dead, dzg_stress_Matrix = ArchControl.dzgCalc(tower)
    (ImpactMatrix, dxg_vector, Cable_matrix, cableForce_dxg_vector,
     cable_dxg_stress_matrix, cable_stress_matrix) = TowerShapeCalc.DetachCalc(tower)

    np.savez(
        args.out,
        C1=C1, C1_stress_ImpactMatrix=C1_stress_ImpactMatrix,
        C2=C2, C2_stress_ImpactMatrix=C2_stress_ImpactMatrix,
        dzg_dead=dzg_dead, dzg_stress_ImpactMatrix=dzg_stress_ImpactMatrix,
        dxg_dead=dxg_dead, dzg_stress_Matrix=dzg_stress_Matrix,
        ImpactMatrix=ImpactMatrix, dxg_vector=dxg_vector,
        Cable_matrix=Cable_matrix, cableForce_dxg_vector=cableForce_dxg_vector,
        cable_dxg_stress_matrix=cable_dxg_stress_matrix,
        cable_stress_matrix=cable_stress_matrix,
    )
    print(f"\n已保存: {args.out}")
    print(f"  C1 {C1.shape}  C2 {C2.shape}  Cable_matrix {Cable_matrix.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
