# -*- coding: utf-8 -*-
"""cableforce —— 斜拉扣挂拱桥索力优化与施工全过程验证。

一次完整的“索力求优”分为四个阶段，每个阶段一个子包：

=================  ============================================  ==============
阶段                计算内容                                      子包
=================  ============================================  ==============
① 建模              建模参数表 → OpenSees 模型 + 施工阶段           ``model``
② 影响矩阵提取       C1 / C2 / dzg / dxg / 扣塔偏位 / 索力矩阵      ``influence``
③ 索力优化          三层字典序凸优化 → 无应力索力 ``Z_T``          ``optimize``
④ 施工全过程验证     正装施工 → 位移闭环检验 → 索力表              ``verify``
=================  ============================================  ==============

阶段①/②/④ 需要 ``openseespy``；阶段③ 只依赖 numpy/scipy/cvxpy，
可以单独用阶段②导出的 ``.npz`` 运行，适合做快速回归测试。
"""

__version__ = "1.0.0"

from .config import (  # noqa: F401
    CABLE_FPK,
    CABLE_SAFETY_FACTOR,
    DATA_DIR,
    DEFAULT_CABLE_MIN,
    DEFAULT_KOUTA,
    DEFAULT_STRESS,
    DEFAULT_TOWER,
    TON_TO_N,
)
from .optimize import (  # noqa: F401
    CableForceOptimizer,
    CalcAllProcess,
    CalcFloorProcess,
    ProcessContext,
    solve_floor,
    sweep_tower_limit,
)
from .verify import CableForceTable, forward_check  # noqa: F401

__all__ = [
    "__version__",
    # config
    "TON_TO_N", "CABLE_FPK", "CABLE_SAFETY_FACTOR", "DEFAULT_TOWER",
    "DEFAULT_KOUTA", "DEFAULT_CABLE_MIN", "DEFAULT_STRESS", "DATA_DIR",
    # 阶段③
    "CableForceOptimizer", "ProcessContext", "CalcAllProcess",
    "CalcFloorProcess", "solve_floor", "sweep_tower_limit",
    # 阶段④
    "forward_check", "CableForceTable",
]
