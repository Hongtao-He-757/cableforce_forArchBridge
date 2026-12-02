# -*- coding: utf-8 -*-
"""P1 地板模式的高层封装 —— 供 notebook 直接调用。

两个入口
--------
1. ``solve_floor(spec, target_Kouta=...)``
       求「精度地板 + 贴地板的最省索力解」，返回 ``(Z_T, info)``；
       地板指标在 ``info["floor"]``：eps / achieved / gap / max_force / max_T / norm_T。

2. ``sweep_tower_limit(spec, deltas)``
       塔偏限值扫描，返回 DataFrame，每行一个 δ 的地板与最省索力
       （P2「精度—索力前沿」的左端点就是这里的 eps）。

``spec`` 是一个 dict，键与 ``CableForceOptimizer`` 的参数同名::

    spec = dict(
        C1=C1, C2=C2, dxg_dead=dxg_dead,
        ImpactMatrix=ImpactMatrix, dxg_vector=dxg_vector,
        Cable_matrix=Cable_matrix, cableForce_dxg_vector=cableForce_dxg_vector,
        cable_stress_matrix=cable_stress_matrix,
        cable_dxg_stress_matrix=cable_dxg_stress_matrix,
        C1_stress_ImpactMatrix=C1_stress_ImpactMatrix,
        # 控制目标（求解参数）
        target_Kouta=30.0, target_cableForce=10.0,
        target_cableForce_upper=Z_CableLimit['T_upper'],
        target_stress=0.5,
    )

``solve_floor`` 的覆盖参数（也可直接写进 spec）：
    target_Kouta / target_cableForce / target_cableForce_upper / target_stress /
    cable_upper_stages / tension_cap / force_obj

所有矩阵（含 C1）**按传入值原样使用**，不做任何口径换算：
notebook 里 ``C1 = data['C1']``（``epsInit = -2/L``，2 mm 合龙口径）直接传入即可，
算出的 dz、地板与 ``CalcAllProcess`` 的 ``C1@(C2@T)+C1@dg`` 同一口径，可直接比较。

``tension_cap`` 是 Z_T 的口径开关：
    None      → Z_T 只作「无应力参考力」，只约束各阶段实际索力（默认，现状口径）
    数组(N,)  → 额外约束 Z_T <= tension_cap（「Z_T 当现场张拉力」口径，传各索上限 U）
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .solver import CableForceOptimizer

__all__ = [
    "solve_floor", "sweep_tower_limit",
    "max_stage_force", "build_optimizer", "split_spec",
]

_MATRIX_KEYS = (
    "C1", "C2", "dxg_dead", "ImpactMatrix", "dxg_vector", "Cable_matrix",
    "cableForce_dxg_vector", "cable_stress_matrix", "cable_dxg_stress_matrix",
    "C1_stress_ImpactMatrix", "C2_stress_ImpactMatrix", "dzg_stress_Matrix",
)

_SOLVE_KEYS = (
    "target_Kouta", "target_cableForce", "target_cableForce_upper",
    "target_stress", "cable_upper_stages", "tension_cap", "force_obj",
)


# ----------------------------------------------------------------------------
# 内部工具
# ----------------------------------------------------------------------------


def split_spec(spec):
    """把 spec 拆成（优化器矩阵参数, solve 目标参数）。"""
    unknown = set(spec) - set(_MATRIX_KEYS) - set(_SOLVE_KEYS)
    if unknown:
        print(f"[p1_floor] 忽略未知键：{sorted(unknown)}")
    mats = {k: spec[k] for k in _MATRIX_KEYS if k in spec}
    solve = {k: spec[k] for k in _SOLVE_KEYS if k in spec}
    return mats, solve


def build_optimizer(C1, C2, dxg_dead, *,
                    ImpactMatrix=None, dxg_vector=None,
                    Cable_matrix=None, cableForce_dxg_vector=None,
                    cable_stress_matrix=None, cable_dxg_stress_matrix=None,
                    C1_stress_ImpactMatrix=None, C2_stress_ImpactMatrix=None,
                    dzg_stress_Matrix=None, verbose=False):
    """按与 ``CalcAllProcess`` 相同的口径构造 ``CableForceOptimizer``。"""
    return CableForceOptimizer(
        C1, C2, dxg_dead,
        ImpactMatrix=ImpactMatrix,
        dxg_vector=dxg_vector,
        Cable_matrix=Cable_matrix,
        cableForce_dxg_vector=cableForce_dxg_vector,
        cable_stress_matrix=cable_stress_matrix,
        cable_dxg_stress_matrix=cable_dxg_stress_matrix,
        C1_stress_ImpactMatrix=C1_stress_ImpactMatrix,
        C2_stress_ImpactMatrix=C2_stress_ImpactMatrix,
        dzg_stress_Matrix=dzg_stress_Matrix,
        verbose=verbose,
    )


# ----------------------------------------------------------------------------
# 对外接口
# ----------------------------------------------------------------------------


def solve_floor(spec, **overrides):
    """求精度地板 + 贴地板的最省索力解。

    参数
    ----
    spec         : dict，见模块头的 ``spec`` 说明（矩阵 + 控制目标）
    overrides    : 覆盖 spec 里的目标参数，如 ``target_Kouta=30.0``

    返回
    ----
    (Z_T, info)
        Z_T  : (N,1) 无应力索力向量（吨）
        info : ``opt.last_info``；地板指标在 ``info["floor"]``
    """
    mats, opts = split_spec(spec)
    opts.update(overrides)
    opt = build_optimizer(**mats)
    T = opt.solve(0.0, objective="floor", **opts)
    return T, opt.last_info


def sweep_tower_limit(spec, deltas):
    """塔偏限值扫描：每个 δ 解一次地板，返回 DataFrame。

    列：delta_mm / eps / achieved / gap / max_force / max_T / min_T / norm_T / feasible
    """
    mats, opts = split_spec(spec)
    base = {k: v for k, v in opts.items() if k != "target_Kouta"}
    opt = build_optimizer(**mats)

    rows = []
    for d in deltas:
        opt.solve(0.0, target_Kouta=float(d), objective="floor", **base)
        fl = dict(opt.last_info.get("floor") or {})
        rows.append({
            "delta_mm": float(d),
            **{k: fl.get(k) for k in ("eps", "achieved", "gap", "max_force",
                                      "max_T", "min_T", "norm_T")},
            "feasible": opt.last_info.get("feasible"),
        })
    return pd.DataFrame(rows)


def max_stage_force(Z_T, Cable_matrix, cableForce_dxg_vector):
    """逐阶段、逐索的实际索力矩阵 F = Cable_matrix·T + b，及逐索最大值。

    返回 (F, per_cable_max)：F 形状 (阶段, 索)，per_cable_max 形状 (索,)。
    """
    T = np.asarray(Z_T, dtype=float).ravel()
    CM = np.asarray(Cable_matrix, dtype=float)
    CF = np.asarray(cableForce_dxg_vector, dtype=float)
    F = np.einsum("ijk,k->ij", CM, T) + CF
    return F, F.max(axis=0)
