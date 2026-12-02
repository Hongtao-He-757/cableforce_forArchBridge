# -*- coding: utf-8 -*-
"""OpenSeesPy 导入垫片。

阶段①/②/④ 依赖 OpenSeesPy。缺依赖时这里统一给出可读的安装提示，
而不是在 ``import openseespy`` 处抛出裸 traceback。

只做数值后处理（阶段③）时无需导入本模块。
"""

from __future__ import annotations

_HINT = """\
本模块需要 OpenSeesPy（有限元求解器）。

安装（Python 3.9 是目前轮子最全的版本）：
    conda create -n cableforce python=3.9
    conda activate cableforce
    pip install openseespy

只做索力优化（阶段③）时不需要 OpenSees，可直接使用：
    from cableforce.optimize import ProcessContext, CalcFloorProcess
"""

try:
    import openseespy.opensees as ops
except Exception as exc:  # pragma: no cover - 取决于运行环境
    raise ImportError(_HINT) from exc

__all__ = ["ops"]
