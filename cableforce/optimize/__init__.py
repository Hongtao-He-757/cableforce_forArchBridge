# -*- coding: utf-8 -*-
"""阶段③ 索力优化（唯一不依赖 OpenSees 的阶段）。

``constraint``  ``LinearConstraint``：四类约束统一成 ``lo ≤ A·T + b ≤ hi``
``solver``      ``CableForceOptimizer``：三层字典序凸优化（balance / floor）
``floor``       ``solve_floor`` / ``sweep_tower_limit``：地板模式高层封装
``safety``      ``CableForceSafetyLimit`` / ``CableForceSafetyCheck``：索力上限与校核
``process``     ``CalcAllProcess`` / ``CalcFloorProcess``：阶段③对外入口
"""

from .constraint import LinearConstraint  # noqa: F401
from .floor import (  # noqa: F401
    build_optimizer,
    max_stage_force,
    solve_floor,
    split_spec,
    sweep_tower_limit,
)
from .process import CalcAllProcess, CalcFloorProcess, ProcessContext  # noqa: F401
from .safety import CableForceSafetyCheck, CableForceSafetyLimit  # noqa: F401
from .solver import CableForceOptimizer  # noqa: F401

__all__ = [
    "LinearConstraint",
    "CableForceOptimizer",
    "solve_floor", "sweep_tower_limit", "max_stage_force",
    "build_optimizer", "split_spec",
    "CableForceSafetyLimit", "CableForceSafetyCheck",
    "CalcAllProcess", "CalcFloorProcess", "ProcessContext",
]
