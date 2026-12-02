# -*- coding: utf-8 -*-
"""索力优化的顶层编排：``CalcAllProcess`` / ``CalcFloorProcess``。

这两个函数是“阶段③”的对外入口，把安全系数、约束组装与求解器串起来：

- ``CalcAllProcess(..., objective="balance")`` —— 分层 + 两段罚，四类目标均衡；
- ``CalcAllProcess(..., objective="floor")``   —— 最接地板（本次方法的核心）；
- ``CalcFloorProcess(...)``                    —— floor 模式的便捷包装。

与 notebook 版本的唯一区别：矩阵与 loader 不再依赖全局变量，而是由
``ProcessContext`` 注入，因此可以在任意脚本 / 测试中复用。
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Optional

import numpy as np

from ..config import CABLE_SAFETY_FACTOR
from .safety import CableForceSafetyCheck, CableForceSafetyLimit
from .solver import CableForceOptimizer


@dataclass
class ProcessContext:
    """一次计算的输入上下文：建模数据装载器 + 12 个影响矩阵。

    ``loader`` 只在需要索力安全系数时使用（``CableForceSafetyLimit`` 要从
    截面/材料表算逐索极限索力）。不启用索力约束时可以传 ``None``。
    """

    loader: Any
    C1: np.ndarray
    C2: np.ndarray
    dxg_dead: np.ndarray
    ImpactMatrix: Optional[np.ndarray] = None
    dxg_vector: Optional[np.ndarray] = None
    Cable_matrix: Optional[np.ndarray] = None
    cableForce_dxg_vector: Optional[np.ndarray] = None
    C1_stress_ImpactMatrix: Optional[np.ndarray] = None
    C2_stress_ImpactMatrix: Optional[np.ndarray] = None
    dzg_stress_Matrix: Optional[np.ndarray] = None
    cable_stress_matrix: Optional[np.ndarray] = None
    cable_dxg_stress_matrix: Optional[np.ndarray] = None

    #: npz 中与字段同名的键
    MATRIX_KEYS = (
        "C1", "C2", "dxg_dead", "ImpactMatrix", "dxg_vector", "Cable_matrix",
        "cableForce_dxg_vector", "C1_stress_ImpactMatrix", "C2_stress_ImpactMatrix",
        "dzg_stress_Matrix", "cable_stress_matrix", "cable_dxg_stress_matrix",
    )

    @classmethod
    def from_npz(cls, path, loader=None, **overrides):
        """从阶段②导出的 ``matrix_*.npz`` 直接构造上下文（不需要 OpenSees）。"""
        with np.load(path) as data:
            kwargs = {k: data[k] for k in cls.MATRIX_KEYS if k in data.files}
        kwargs.update(overrides)
        kwargs["loader"] = loader
        return cls(**kwargs)




def CalcAllProcess(ctx, MainTower, target_MainArchRib, target_Kouta,
                   target_cableForce, target_stress,
                   flag=(1, 0, 0, 0),
                   cable_safety_factor=CABLE_SAFETY_FACTOR, cable_fpk=None,
                   upper_stage=None, ratio_limits=None, target2_weight=20.0,
                   objective="balance", tension_cap=None):
    """索力优化（分层 + 两段罚），封装于 cable_force_optimizer。

    MainTower         : 当前针对的塔结构（左塔或右塔）
    target_MainArchRib: 主拱肋线形控制目标（单位 mm）
    target_Kouta      : 扣塔身偏位控制目标（单位 mm）
    target_cableForce : 索力控制目标（索力最小限制，单位 吨）
    target_stress     : 主拱肋单元应力控制目标（单位 MPa）
    flag              : 长度 4 的开关 [主拱, 扣塔, 索力, 应力]，1=考虑 0=不考虑。
                        默认 (1,0,0,0) 即仅主拱线形控制。
    cable_safety_factor: 索力安全系数 K。平衡后索力上限 = 各索极限索力 / K
                        （各索极限索力按当前截面+材料算，见 CableForceSafetyLimit）。
                        None/0 → 不设索力上限（保持原来的“只控下限”行为）。
    cable_fpk         : 索材极限抗拉强度 fpk(MPa)，None → 按材料名查 CABLE_FPK。
    upper_stage       : 索力上限适用的施工阶段。None = 所有阶段（含平衡态，默认，最保守）；
                        0 = 只控平衡后（成桥态）；也可传 list，如 [0]。
    ratio_limits      : **目标1（理想值）**，只作两段罚的**自由区分界**（值落在其内不罚）。
                        它不改报告里利用率 ρ 的分母（恒为 目标2/允许值），也不改 2-范数权重。
                        两种写法：
                        ① 长度 4 的 list，顺序固定 [线形, 塔偏, 索力, 应力]
                           （第 3 项“索力”指**平衡后索力上限**，不是索力下限 10t）；
                        ② dict，键只能是 arch/tower/cable/stress。
                        需 0 < 目标1 ≤ 目标2·(1-1/target2_weight) 才能保持分段凸；
                        某项未给则该项按“理想=0”单段罚。
    target2_weight    : 越限区斜率（默认 20）= 「每超过 1 倍目标2 多罚这么多」。目标2 是
                        **可协商的强偏好**：线形/塔偏/应力不再作硬约束，|值|<=目标1 不罚、
                        目标1→目标2 缓升（目标2 处罚=1）、超过目标2 按 1+W·(|值|-目标2)/目标2 重罚。
                        斜率锚定目标2、与目标1 无关。越大越接近硬约束。
                        **索力（下限 + K 上限）始终是硬约束**。
    说明：择优目标固定为「分层 + 两段罚」（min-max → priority 字典序 → 2-范数），
          结果唯一、可复现。旧的 ratio_objective / ratio_by_limit / infeasible_objective /
           objective_mode / soft_target2 等开关已移除。

    objective         : 'balance'（默认，原行为：分层两段罚、四类均衡）
                        'floor'（最接地板：min max|dz| → 最省索力 → 唯一化；
                        此时 target_MainArchRib 不起作用）
    tension_cap       : 仅 floor 模式。None = Z_T 作无应力参考力（只约束各阶段实际索力）；
                        数组(N,) = 额外加 Z_T <= tension_cap（Z_T 作现场张拉力口径）。
    """
    # ---- 由 ProcessContext 注入矩阵与 loader（原 notebook 中是模块级全局变量）----
    C1 = ctx.C1
    C2 = ctx.C2
    dxg_dead = ctx.dxg_dead
    ImpactMatrix = ctx.ImpactMatrix
    dxg_vector = ctx.dxg_vector
    Cable_matrix = ctx.Cable_matrix
    cableForce_dxg_vector = ctx.cableForce_dxg_vector
    C1_stress_ImpactMatrix = ctx.C1_stress_ImpactMatrix
    C2_stress_ImpactMatrix = ctx.C2_stress_ImpactMatrix
    dzg_stress_Matrix = ctx.dzg_stress_Matrix
    cable_stress_matrix = ctx.cable_stress_matrix
    cable_dxg_stress_matrix = ctx.cable_dxg_stress_matrix
    loader = ctx.loader

    flag = list(flag)
    if len(flag) != 4:
        raise ValueError("flag 需为长度 4 的列表：[主拱, 扣塔, 索力, 应力]")
    use_arch, use_tower, use_cable, use_stress = (bool(f) for f in flag)

    # 索力上限（逐索）= 各索极限索力 / 索力安全系数
    target_cableForce_upper = None
    if use_cable and cable_safety_factor:
        limit = CableForceSafetyLimit(loader, MainTower, safety_factor=cable_safety_factor,
                                      fpk=cable_fpk, verbose=True)
        target_cableForce_upper = limit['T_upper']

    opt = CableForceOptimizer(
        C1, C2, dxg_dead,
        ImpactMatrix=(ImpactMatrix if use_tower else None),
        dxg_vector=(dxg_vector if use_tower else None),
        Cable_matrix=(Cable_matrix if use_cable else None),
        cableForce_dxg_vector=(cableForce_dxg_vector if use_cable else None),
        # 应力（A 套拆索成拱 + B 套施工过程），都是 stress 影响矩阵
        C1_stress_ImpactMatrix=(C1_stress_ImpactMatrix if use_stress else None),
        C2_stress_ImpactMatrix=(C2_stress_ImpactMatrix if use_stress else None),
        dzg_stress_Matrix=(dzg_stress_Matrix if use_stress else None),
        cable_stress_matrix=(cable_stress_matrix if use_stress else None),
        cable_dxg_stress_matrix=(cable_dxg_stress_matrix if use_stress else None),
        include_arch=use_arch,
        ratio_limits=ratio_limits,
        target2_weight=target2_weight,
        verbose=True,
    )
    T = opt.solve(
        target_MainArchRib,
        target_Kouta=(target_Kouta if use_tower else None),
        target_cableForce=(target_cableForce if use_cable else None),
        target_cableForce_upper=target_cableForce_upper,
        target_stress=(target_stress if use_stress else None),
        cable_upper_stages=upper_stage,
        objective=objective,
        tension_cap=tension_cap,
    )

    info = opt.last_info
    print("启用约束:", [c for c, on in
                     zip(['主拱', '扣塔', '索力', '应力'], flag) if on])
    print("求解方法:", info['method'],
          "| 可行:", info['feasible'],
          "| ||T||:", round(float(info['norm']), 4))
    if info.get('ratio') is not None:
        print("归一化利用率 R:", round(info['ratio'], 4),
              "(各项 实际值/目标2·允许值 之和, 越小越好) 分项:",
              {k: round(v, 4) for k, v in info['ratio_by_cat'].items()})
        if info.get('rho_max') is not None:
            print(f"最大利用率 max_c(实际值/允许值): {info['rho_max']:.4f}"
                  "（越小越均衡）")
        if info.get('soft_target2'):
            print(f"目标2 按『可协商强偏好』软化：超过目标2 按 "
                  f"{info.get('target2_weight'):g}× 斜率罚；索力安全仍为硬约束")
        if info.get('ideal_limits'):
            print("目标1(两段罚自由区分界):", info['ideal_limits'])
    if not info['feasible']:
        print("各类别最大违约:", info.get('violation_max'))
        print("  目标2 已软化为「可协商强偏好」：以上为超过目标2 的量，"
              "已按 min-max 均衡折中（索力安全仍为硬约束）")

    # 平衡后索力（倒拆阶段 0）的实际安全系数核算
    if use_cable and target_cableForce_upper is not None:
        CableForceSafetyCheck(loader, T, MainTower, safety_factor=cable_safety_factor,
                              fpk=cable_fpk, Cable_matrix=Cable_matrix,
                              cableForce_dxg_vector=cableForce_dxg_vector, stage=0)

    return T, C1, C2, dxg_dead, ImpactMatrix, dxg_vector, info



def CalcFloorProcess(ctx, MainTower, target_Kouta, target_cableForce, target_stress,
                     flag=(1, 1, 1, 1), cable_safety_factor=CABLE_SAFETY_FACTOR,
                     cable_fpk=None, upper_stage=None, tension_cap=None):
    """**最接地板的无应力索力解**（objective="floor"）。

    与 CalcAllProcess 的区别：不要求「满足某个线形目标」，而是直接
        层0  min max|dz|          → 精度地板 eps
        层1  min max(逐阶段索力)   → 地板面上的最省索力解
        层2  min ||Z_T||²          → 唯一化
    target_MainArchRib 不起作用（传 0.0 占位）；其余 target 与 CalcAllProcess 同义。

    返回 (Z_T, info)；地板指标在 info["floor"]（eps / achieved / gap / max_force）。
    """
    T, _C1, _C2, _dxg, _IM, _dxv, info = CalcAllProcess(
        ctx, MainTower, 0.0, target_Kouta, target_cableForce, target_stress,
        flag=flag, cable_safety_factor=cable_safety_factor,
        cable_fpk=cable_fpk, upper_stage=upper_stage,
        objective="floor", tension_cap=tension_cap)
    return T, info


# ① 原来的 balance 解（保留作对比）
# Z_T_balance, *Z_ProcessParameters = CalcAllProcess('左塔', 5, 50, 10, 0.5, flag=[1, 1, 1, 1])
