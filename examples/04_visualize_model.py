# -*- coding: utf-8 -*-
"""阶段① 的可视化示例：建模 → 分析 → 显示。

需要 ``openseespy``、``pyvista``、``vtk``：

    pip install -e .[opensees,viz]

用法::

    python examples/04_visualize_model.py
    python examples/04_visualize_model.py --scale 200 --undeformed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cableforce.config import (  # noqa: E402
    MODEL_XLSX, SECTION_DIR, SECTION_TXT,
)
from cableforce.model.bridge import CableStayedArchBridge  # noqa: E402
from cableforce.model.builder import BridgeBuilder  # noqa: E402
from cableforce.model.loader import ModelDataLoader  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="建模并显示结果")
    ap.add_argument("--xlsx", default=str(MODEL_XLSX))
    ap.add_argument("--stage", default="仅裸拱",
                    help="建模到的施工阶段，如 仅裸拱 / 嵌补段 / 左塔")
    ap.add_argument("--scale", type=float, default=None,
                    help="变形缩放因子；缺省按模型尺寸自适应")
    ap.add_argument("--undeformed", action="store_true",
                    help="叠加未变形轮廓")
    ap.add_argument("--outline", action="store_true", help="显示外包框")
    args = ap.parse_args()

    loader = ModelDataLoader(
        excel_path=args.xlsx,
        sec_stress_folder=str(SECTION_DIR),
        sec_stress_filename=SECTION_TXT,
        verbose=False,
    )

    bridge = CableStayedArchBridge(**loader.bridge_kwargs(),
                                   g_factor=1.00,
                                   EigenValueAnalysis=False)
    builder = BridgeBuilder(bridge, verbose=False,
                            demolition_stage=False, elePatternLoad=False)
    print(f"建立阶段：{args.stage}")
    builder.build_stage(args.stage)

    # show_bridge 内部会调用 bridge._data_for_PyvistaView() 再交给 PyvistaModelDisplay
    bridge.show_bridge(Amplification_factor=args.scale,
                       show_undeformed=args.undeformed,
                       outline=args.outline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
