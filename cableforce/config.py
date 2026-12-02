# -*- coding: utf-8 -*-
"""全局常量、求解默认值与数据路径。

集中管理三类东西，避免各脚本各写一份：

1. 单位换算与材料常量（``TON_TO_N`` / ``CABLE_FPK``）；
2. 求解默认值（索力安全系数、塔偏限值、索力下限、应力上限）；
3. 数据目录（``DATA_DIR``），四个阶段共用同一份建模参数与影响矩阵。
"""

from __future__ import annotations

import os
from pathlib import Path

# ---- 单位与材料 ------------------------------------------------------------
TON_TO_N = 9806.65
"""1 吨力 = 9806.65 N（与建模阶段 ``__cableEpsInit`` 的换算一致）。"""

CABLE_FPK = {"Cable": 1860.0, "Cable1860": 1860.0}
"""材料名 → 极限抗拉强度 fpk (MPa)。材料表只有 E/泊松比/容重，强度在此给定。"""

# ---- 求解默认值 ------------------------------------------------------------
CABLE_SAFETY_FACTOR = 2.5
"""索力安全系数 K：平衡后索力上限 = 逐索极限索力 / K。"""

DEFAULT_TOWER = "左塔"
DEFAULT_KOUTA = 30.0
"""扣塔偏位限值 δ (mm)。δ 决定精度地板 eps，见 ``sweep_tower_limit``。"""

DEFAULT_CABLE_MIN = 10.0
"""索力下限 (t)。"""

DEFAULT_STRESS = 0.5
"""主拱肋应力上限 (MPa)。"""

DEFAULT_ARCH_TARGET = 5.0
"""主拱线形目标 (mm)，仅 balance 模式使用；floor 模式忽略。"""

DEFAULT_SWEEP = (10.0, 15.0, 20.0, 25.0, 30.0, 32.0)
"""塔偏限值扫描序列 (mm)。"""

# ---- 路径 ------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
RELEASE_DIR = PACKAGE_DIR.parent


def resolve_data_dir() -> Path:
    """定位示例数据目录。

    优先级：

    1. 环境变量 ``CABLEFORCE_DATA_DIR``（指向自备算例）；
    2. 包内 ``cableforce/data``（wheel 与 editable 安装都随包发布，默认走这里）；
    3. 仓库根 ``data/``（兼容旧布局，仅源码目录有效）。

    这样 ``pip install cableforce`` 之后 ``cableforce info`` 才有数据可读。
    """
    env = os.environ.get("CABLEFORCE_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()

    packaged = PACKAGE_DIR / "data"
    if packaged.is_dir():
        return packaged

    legacy = PACKAGE_DIR.parent / "data"
    return legacy if legacy.is_dir() else packaged


DATA_DIR = resolve_data_dir()

MODEL_XLSX = DATA_DIR / "example_bridge_model.xlsx"
MATRIX_NPZ = DATA_DIR / "example_bridge_matrices.npz"
SECTION_DIR = DATA_DIR / "section"
SECTION_TXT = "main_arch_octagon.txt"

__all__ = [
    "TON_TO_N", "CABLE_FPK", "CABLE_SAFETY_FACTOR", "DEFAULT_TOWER",
    "DEFAULT_KOUTA", "DEFAULT_CABLE_MIN", "DEFAULT_STRESS", "DEFAULT_ARCH_TARGET",
    "DEFAULT_SWEEP", "PACKAGE_DIR", "RELEASE_DIR", "DATA_DIR", "MODEL_XLSX",
    "MATRIX_NPZ", "SECTION_DIR", "SECTION_TXT", "resolve_data_dir",
]
