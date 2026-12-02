# -*- coding: utf-8 -*-
"""约束模型：把物理约束统一表述成 ``lo ≤ A·T + b ≤ hi`` 的线性块。

四类约束（arch 主拱线形 / tower 扣塔偏位 / cable 索力上下限 / stress 应力）
都归一到 ``LinearConstraint``，再由此派生出归一化利用率、违约量与
两段罚目标所需的行项。
"""

from __future__ import annotations

import dataclasses

import numpy as np

_DEFAULT_TOL = {
    "arch": 1e-2,     # mm
    "tower": 1e-2,    # mm
    "cable": 1e-3,    # 吨
    "stress": 1e-2,   # MPa
    "constraint": 1e-6,
}


@dataclasses.dataclass
class LinearConstraint:
    """一个线性约束块：lo <= A @ T + b <= hi（元素级）。

    A      : (m, N) 影响矩阵
    b      : (m,)   常数项（自重等引起的响应）
    lo / hi: 下/上界。既可为标量（该块所有行同界，允许 ±inf 表示单边或无界），
             也可为长度 m 的数组（**逐行不同界**，用于「索力上限 = 各索极限索力/K」
             这类逐索取值的目标）。数组里同样可用 ±inf 表示该行该侧无界。
    category: 约束类别，用于分组违约量（'arch'/'tower'/'cable'/'stress'）
    scale  : 归一化尺度，用于把不同物理单位（mm/吨/MPa）的违约量拉到同一量级
    weight : 惩罚/目标中的相对权重（默认 1）
    """
    A: np.ndarray
    b: np.ndarray
    lo: float | np.ndarray
    hi: float | np.ndarray
    category: str = "constraint"
    scale: float = 1.0
    weight: float = 1.0
    name: str = ""

    @property
    def m(self):
        """约束行数。"""
        return int(np.shape(self.A)[0])

    @property
    def has_lo(self):
        """是否存在有限下界（数组界时只要有一行有限即为 True）。"""
        return bool(np.any(np.isfinite(self.lo)))

    @property
    def has_hi(self):
        """是否存在有限上界（数组界时只要有一行有限即为 True）。"""
        return bool(np.any(np.isfinite(self.hi)))

    def _bound_col(self, bound):
        """把标量 / (m,) 界广播成 (m,1) 列向量，便于与 cvxpy 的 (m,1) 表达式逐行比较。"""
        return np.broadcast_to(np.asarray(bound, dtype=float).reshape(-1, 1), (self.m, 1))

    @property
    def lo_col(self):
        return self._bound_col(self.lo)

    @property
    def hi_col(self):
        return self._bound_col(self.hi)


def _safe_scale(value, floor=1e-6):
    """归一化尺度，避免除零；至少取 floor。"""
    v = abs(value)
    return v if v > floor else floor


def _assemble_constraints(
    C1, C2, dxg_dead, target_MainArchRib,
    ImpactMatrix=None, dxg_vector=None, target_Kouta=None,
    Cable_matrix=None, cableForce_dxg_vector=None, target_cableForce=None,
    target_cableForce_upper=None, cable_upper_stages=None,
    cable_stress_matrix=None, cable_dxg_stress_matrix=None, target_stress=None,
    C1_stress_ImpactMatrix=None, C2_stress_ImpactMatrix=None, dzg_stress_Matrix=None,
    weights=None, include_arch=True, cable_zero_tol=1e-8,
):
    """由原始影响矩阵组装成统一的 LinearConstraint 列表。

    与 CalcAllProcess 中被注释掉的约束块一一对应；矩阵为 None 表示不启用该项。
    weights: 可选 dict，按类别覆盖惩罚权重，如 {'arch':2.0}。
    target_cableForce_upper: 索力**上限**（吨）。可传标量（全部索同界）或长度 N3 的向量
        （逐索取值 —— 「平衡后索力上限 = 该索极限索力 / 索力安全系数」即属此类）。
        None 表示不启用索力上限。
    cable_upper_stages: 索力上限适用的施工阶段（Cable_matrix 的第一维下标）。
        None = 所有阶段（默认，最保守：任何施工阶段与平衡态都不超限）；
        传 0 = 只控制平衡后（成桥态，倒拆阶段 0）；也可传 list，如 [0] / [0, 1]。
    cable_zero_tol: 索力影响矩阵中｜数值｜<= 该阈值视为“索不存在/未张拉”，跳过其约束。
    """
    weights = weights or {}
    still: list[str] = []

    def _w(cat):
        return float(weights.get(cat, 1.0))

    C1 = np.asarray(C1, dtype=float)
    C2 = np.asarray(C2, dtype=float)
    dxg_dead = np.asarray(dxg_dead, dtype=float)
    if C2.ndim != 2:
        raise ValueError("C2 应为二维影响矩阵")
    N = C2.shape[1]  # 索力向量维度

    blocks: list[LinearConstraint] = []

    # 1) 主拱线形控制：|C1·C2·T + C1·dxg_dead| <= target_MainArchRib
    if include_arch:
        A_arch = C1 @ C2
        b_arch = np.ravel(C1 @ dxg_dead)
        t = float(target_MainArchRib)
        blocks.append(LinearConstraint(
            A_arch, b_arch, -t, t, category="arch",
            scale=_safe_scale(t), weight=_w("arch"), name="主拱线形",
        ))

    # 2) 扣塔偏位控制（逐施工阶段）
    if ImpactMatrix is not None:
        ImpactMatrix = np.asarray(ImpactMatrix, dtype=float)
        dxg_vector = np.asarray(dxg_vector, dtype=float)
        tK = float(target_Kouta)
        for i in range(ImpactMatrix.shape[0]):
            blocks.append(LinearConstraint(
                ImpactMatrix[i], np.ravel(dxg_vector[i]), -tK, tK,
                category="tower", scale=_safe_scale(tK), weight=_w("tower"),
                name=f"扣塔偏位-阶段{i}",
            ))

    # 3) 各阶段拉索索力控制（存在性感知 —— 关键修复）
    #    背景：DetachCalc 中，当施工阶段 i 时第 k 根索尚未张拉/不存在，则
    #    * 列 Cable_matrix[i,:,k] 全 0（该索未施加单位索力），且
    #    * 行 Cable_matrix[i,j,:] 全 0 且 cableForce_dxg_vector[i,j]==0（该索自重贡献为0）。
    #    若此时仍对这一行强加 “索力 >= tF”，左边恒为 0·T + 0 = 0，只要 tF>0 就恒矛盾，
    #    导致“索力控制目标只要 >0 就找不出可行解”。因此：
    #    只对“该阶段实际存在、其索力受 T 支配”的行加约束；存在性用（行向量的非零
    #    灵敏度 或 非零自重贡献）判断，|·|<=cable_zero_tol 视为不存在，跳过并记录。
    #    下限：Cable_matrix[i]·T + b_i >= tF               （target_cableForce）
    #    上限：Cable_matrix[i]·T + b_i <= tU_j             （target_cableForce_upper，
    #          逐索取值：tU_j = 索 j 极限索力 / 索力安全系数；故 hi 为逐行数组）
    if Cable_matrix is not None:
        Cable_matrix = np.asarray(Cable_matrix, dtype=float)
        cableForce_dxg_vector = np.asarray(cableForce_dxg_vector, dtype=float)
        if Cable_matrix.ndim != 3:
            raise ValueError("Cable_matrix 应为 (阶段, 索, 索) 三维影响矩阵")
        N3 = Cable_matrix.shape[1]
        tF = None if target_cableForce is None else float(target_cableForce)
        tU = None
        if target_cableForce_upper is not None:
            tU = np.asarray(target_cableForce_upper, dtype=float).ravel()
            if tU.size == 1:
                tU = np.full(N3, float(tU[0]))          # 标量 → 全部索同界
            if tU.size != N3:
                raise ValueError(
                    f"target_cableForce_upper 长度 {tU.size} 与索数 {N3} 不一致")
        # 上限适用阶段：None = 所有阶段；标量/可迭代则只取列出的阶段
        upper_stages = set()
        if tU is not None:
            if cable_upper_stages is None:
                upper_stages = set(range(Cable_matrix.shape[0]))
            elif np.isscalar(cable_upper_stages):
                upper_stages = {int(cable_upper_stages)}
            else:
                upper_stages = {int(s) for s in cable_upper_stages}
            bad = sorted(s for s in upper_stages if s < 0 or s >= Cable_matrix.shape[0])
            if bad:
                raise ValueError(f"cable_upper_stages 含越界阶段 {bad}"
                                 f"（合法范围 0..{Cable_matrix.shape[0]-1}）")

        for i in range(Cable_matrix.shape[0]):
            Ai = Cable_matrix[i]                 # (N3, N3)：行=索_j 观测值，列=索_k 施力
            bi = np.ravel(cableForce_dxg_vector[i])
            add_lo = tF is not None
            add_hi = tU is not None and i in upper_stages
            if not (add_lo or add_hi):
                continue
            # 逐行判断“索 j 在该阶段是否存在且受控”
            #   · 行向量非零（有别的索影响它） → 它真实存在
            #   · 自重贡献非零 → 它真实存在
            #   · 否则视为不存在（该索该阶段未张拉），跳过，避免 0>=tF 恒矛盾
            row_active = (np.max(np.abs(Ai), axis=1) > cable_zero_tol) | \
                         (np.abs(bi) > cable_zero_tol)
            if not row_active.any():
                still.append(f"阶段{i}: 全部索未张拉，跳过整块")
                continue
            # 仅保留存在且受控的行；不存在的行剔除
            A_sub = Ai[row_active]
            b_sub = bi[row_active]
            if A_sub.shape[0] == 0:
                continue
            if add_lo:
                blocks.append(LinearConstraint(
                    A_sub, b_sub, tF, np.inf,
                    category="cable", scale=_safe_scale(tF, floor=1.0), weight=_w("cable"),
                    name=f"索力下限-阶段{i}",
                ))
            if add_hi:
                U_sub = tU[row_active]               # 逐索上限（吨）
                blocks.append(LinearConstraint(
                    A_sub, b_sub, -np.inf, U_sub,
                    category="cable",
                    scale=_safe_scale(float(np.min(U_sub)), floor=1.0), weight=_w("cable"),
                    name=f"索力上限-阶段{i}",
                ))
            n_skip = int((~row_active).sum())
            if n_skip > 0:
                still.append(f"阶段{i}: 跳过 {n_skip}/{len(row_active)} 个未张拉索约束")

    # 4) 主拱肋单元应力控制 —— 严格对应 补充.txt：
    #    · 4A 拆索成拱（成桥态）：应力 <= target_stress（上限）
    #    · 4B 施工过程（逐阶段/逐角点）：应力 >= target_stress（下限）
    #    两者方向相反，分别按文档实现，均归入 category="stress"。
    tS = None if target_stress is None else float(target_stress)
    sc_S = _safe_scale(tS, floor=1.0) if tS is not None else 1.0

    # 4A) 拆索成拱主拱肋应力（成桥态，一组约束）：
    #     C1_stress_ImpactMatrix @ (C2_stress_ImpactMatrix @ T) + C1_stress_ImpactMatrix @ dzg_stress_Matrix <= tS
    if C1_stress_ImpactMatrix is not None:
        C1s = np.asarray(C1_stress_ImpactMatrix, dtype=float)
        C2s = np.asarray(C2, dtype=float)
        dzg_s = np.asarray(dxg_dead, dtype=float)
        for i in [0, 1]:
            A_S = C1s[::, i, ::] @ C2s
            b_S = np.ravel(C1s[::, i, ::] @ dzg_s)
            name = "拆索成拱截面上中点应力" if i==1 else "拆索成拱截面下中点应力"
            blocks.append(LinearConstraint(
                A_S, b_S, -np.inf, tS, category="stress",
                scale=sc_S, weight=_w("stress"), name="拆索成拱应力上限",
            ))

    # 4B) 施工过程主拱肋应力（逐施工阶段、逐应力角点），按 补充.txt：
    #     cable_stress_matrix[i,:,j,:] @ T + cable_dxg_stress_matrix[i,:,j] >= tS
    #     注意方向为“下限” (>= tS)，与 4A 成桥态“上限” (<= tS) 相反，严格照补充文档。
    #     角点数取 cable_dxg_stress_matrix.shape[2]（与文档循环上界一致）。
    if cable_stress_matrix is not None:
        cable_stress_matrix = np.asarray(cable_stress_matrix, dtype=float)
        cable_dxg_stress_matrix = np.asarray(cable_dxg_stress_matrix, dtype=float)
        n_stage = cable_stress_matrix.shape[0]
        n_point = cable_dxg_stress_matrix.shape[2]  # 应力角点数（N_shapePoint）
        for i in range(n_stage):
            for j in range(n_point):
                blocks.append(LinearConstraint(
                    cable_stress_matrix[i, :, j, :],
                    np.ravel(cable_dxg_stress_matrix[i, :, j]),
                    -np.inf, tS, category="stress",
                    scale=sc_S, weight=_w("stress"),
                    name=f"施工过程应力下限-阶段{i}-点{j}",
                ))

    if not blocks:
        raise ValueError(
            "未启用任何约束（主拱/扣塔/索力/应力全部关闭）；"
            "至少需保留一项控制目标，否则最优解恒为零索力。"
        )

    return blocks, N, still


def _violation(blocks, x):
    """计算 x 相对所有约束的违约量。

    返回 (penalty, by_cat_sum_raw, by_cat_max_raw)：
    - penalty      : 加权归一化违约（Σ weight·sum(row_viol)/scale，无量纲，供惩罚/目标用）
    - by_cat_sum_raw : 各类别原始违约求和（带物理单位）
    - by_cat_max_raw : 各类别原始违约的**逐行最大值**（带物理单位，供可行性判定用）

    可行性用 max_raw（每一根索/每一个控制点单独看最坏违约）判定，
    而非 sum_raw：几百行约束求和会把微小违约累积到很大，导致永远判不出“可行”。
    """
    x = np.asarray(x, dtype=float).ravel()
    penalty = 0.0
    by_cat_sum: dict[str, float] = {}
    by_cat_max: dict[str, float] = {}
    for blk in blocks:
        y = blk.A @ x + blk.b
        v = np.maximum(0.0, blk.lo - y) + np.maximum(0.0, y - blk.hi)  # 逐行违约
        s_raw = float(np.sum(v))
        m_raw = float(np.max(v)) if v.size else 0.0
        by_cat_sum[blk.category] = by_cat_sum.get(blk.category, 0.0) + s_raw
        by_cat_max[blk.category] = max(by_cat_max.get(blk.category, 0.0), m_raw)
        penalty += blk.weight * (s_raw / blk.scale)
    return penalty, by_cat_sum, by_cat_max


def _is_feasible(by_cat_max_raw, tol):
    """逐类别用物理绝对容差判定可行性：每个类别的最坏违约都 <= 对应容差。"""
    for cat, mx in by_cat_max_raw.items():
        if mx > tol.get(cat, tol.get("constraint", 1e-6)):
            return False
    return True


def _row_utilization(blk, y):
    """逐行归一化利用率（>1 即越界），口径与 _ratio_row_terms 一致：
      · 上界行 (hi>0)：实际值/hi
      · 对称下界行 (lo<0)：-实际值/(-lo)（与上界合并即 |实际值|/t）
      · 非负下界行 (lo>0)：lo/实际值（逼近下界 →1，越界 >1）
    三者取 max；无可用界的行记 -inf。
    """
    m = y.shape[0]
    lo_row = np.broadcast_to(np.asarray(blk.lo, dtype=float), (m,))
    hi_row = np.broadcast_to(np.asarray(blk.hi, dtype=float), (m,))
    u = np.full(m, -np.inf)
    for j in range(m):
        uj = -np.inf
        if np.isfinite(hi_row[j]) and hi_row[j] > 0:
            uj = max(uj, y[j] / hi_row[j])
        if np.isfinite(lo_row[j]) and lo_row[j] < 0:
            uj = max(uj, -y[j] / -lo_row[j])
        if np.isfinite(lo_row[j]) and lo_row[j] > 0:
            uj = max(uj, lo_row[j] / y[j] if y[j] > 0 else np.inf)
        u[j] = uj
    return u


def _achieved_values(blocks, x):
    """计算解 x 下每个类别的「实际控制值」，用工程值直接表述，而非抽象违约。

    对每类约束，返回其**最不利的那一行**：
      · 有越界行时，取违约最大的行（与 info['violation_max'] 同源，报告不打架）；
      · 全部满足时，取**利用率最大**的行（= 最接近目标的那一行；若仍取“违约最大”
        则所有行都为 0，argmax 退化为第一行，报出来的值不具可比性）。
      · 双边限 (|value|<=t)：实际值 = 目标限值 ± 违约（违约侧为超差量）
      · 下界限 (value>=t)：  实际值 = 目标 − 违约（最小那根索）
      · 上界限 (value<=t)：  实际值 = 目标 + 违约

    返回 dict{category -> {'value':实际控制值, 'target':目标限值,
                           'side':'+-'/'min'/'max', 'violation':该行违约,
                           'util':该行归一化利用率}}。
    value 为最不利行的取值（带符号），target 为该行对应的目标限值。
    """
    x = np.asarray(x, dtype=float).ravel()
    out: dict[str, dict] = {}
    for blk in blocks:
        y = (blk.A @ x + blk.b).ravel()
        lo_row = np.broadcast_to(np.asarray(blk.lo, dtype=float), y.shape)
        hi_row = np.broadcast_to(np.asarray(blk.hi, dtype=float), y.shape)
        lo_v = np.maximum(0.0, lo_row - y)   # 下界违约（>0 表示低于下界）
        hi_v = np.maximum(0.0, y - hi_row)   # 上界违约（>0 表示高于上界）
        v = lo_v + hi_v
        if v.size == 0:
            continue
        u = _row_utilization(blk, y)
        if not np.isfinite(u).any():
            continue
        # 有越界 → 按违约最大；全满足 → 按利用率最大（最接近目标）
        k = int(np.argmax(v)) if float(np.max(v)) > 0.0 else int(np.argmax(u))
        viol = float(v[k])
        lo_k, hi_k = float(lo_row[k]), float(hi_row[k])
        if not np.isfinite(lo_k):            # 上界约束: value <= hi
            side, target, value = 'max', hi_k, float(y[k])
        elif not np.isfinite(hi_k):          # 下界约束: value >= lo
            side, target, value = 'min', lo_k, float(y[k])
        else:                                # 双边: |value| <= t
            side, target, value = '+-', (lo_k, hi_k), float(y[k])
        rec = out.get(blk.category)
        if rec is None or u[k] > rec['util']:
            # 每类只保留最不利的那一行
            out[blk.category] = {
                'value': value, 'target': target, 'side': side,
                'violation': viol, 'util': float(u[k]),
                'name': blk.name, 'lo': lo_k, 'hi': hi_k,
            }
    return out
_RATIO_LIMIT_ORDER = ("arch", "tower", "cable", "stress")   # [线形, 塔偏, 索力, 应力]


def _normalize_ratio_limits(limits):
    """把「列表限值」统一成 dict{category -> 值}，作为 R 的基础值（分母）。

    · dict        → 按 category 键取，键须属于 _RATIO_LIMIT_ORDER；
    · list/tuple  → 按 [线形, 塔偏, 索力, 应力]（= _RATIO_LIMIT_ORDER）顺序解析，长度须为 4。
    任一项为 None 表示「该项不覆盖」，仍用默认口径：arch/tower/stress 用本次给定的 target，
    cable 用逐索上限 U_j = 极限索力_j / K。
    返回 dict；无任何有效项时返回 None。
    """
    if limits is None:
        return None
    if isinstance(limits, dict):
        bad = set(limits) - set(_RATIO_LIMIT_ORDER)
        if bad:
            raise ValueError(f"ratio_limits 的键只能是 {_RATIO_LIMIT_ORDER}，收到多余键 {sorted(bad)}")
        out = {k: v for k, v in limits.items() if v is not None}
    else:
        seq = list(limits)
        if len(seq) != len(_RATIO_LIMIT_ORDER):
            raise ValueError(
                f"ratio_limits 列表需 {len(_RATIO_LIMIT_ORDER)} 项，顺序为 [线形, 塔偏, 索力, 应力]"
                f"（即 {_RATIO_LIMIT_ORDER}），收到 {len(seq)} 项")
        out = {c: v for c, v in zip(_RATIO_LIMIT_ORDER, seq) if v is not None}
    return out or None


def _ratio_row_terms(blocks, limits=None):
    """把约束块拆成「归一化利用率」行项，供目标 R = Σ_cat ρ_cat 使用。

    每个行项形如 ρ_cat >= (A_row·T + b_row) / denom，denom 即该行的基础值：
      · 上界行（hi 有限）：denom = hi，分子取实际值 → 实际值/基础值；
      · 下界行且 lo < 0（|·|<=t 的对称界）：denom = -lo，分子取 -实际值 → 负侧实际值/基础值。
        两类合起来即 max(实际/t, -实际/t) = |实际|/t，与工程口径「线形/塔偏/应力 取
        最不利绝对偏差除以目标」一致。
      · 下界行且 lo >= 0（如索力下限 10 吨）：**不参与 R**。索力只按安全系数上限
        （hi = 极限索力/K）计利用率，下限仅作硬约束。

    limits : None 或 dict{category -> 标量 或 长度=该类别行数的数组}，**覆盖分母**。
        给了限值的类别，行项的存在与否仍按原来的界判断，只把 denom 换成限值 ——
        于是 R 由「各项离**本次给定目标**多远」（默认）变成「各项离**允许限值**多远」。
        长度 1 的数组按标量广播；None = 全部沿用自然口径（原行为）。

    返回 dict{category -> [(A_row, b_row, denom), ...]}（同类多项取 max）。
    """
    terms: dict[str, list] = {}
    for blk in blocks:
        m = blk.A.shape[0]
        lo_row = np.broadcast_to(np.asarray(blk.lo, dtype=float), (m,))
        hi_row = np.broadcast_to(np.asarray(blk.hi, dtype=float), (m,))
        # 只有当该块确有行项时才解析限值（如「索力下限」块 lo>0 无行项，不应被 length 校验拦住）
        need = bool(((np.isfinite(hi_row) & (hi_row > 0.0))
                     | (np.isfinite(lo_row) & (lo_row < 0.0))).any())
        lim = None
        if need and limits and limits.get(blk.category) is not None:
            arr = np.asarray(limits[blk.category], dtype=float).ravel()
            if arr.size == 1:
                lim = np.full(m, float(arr[0]))
            elif arr.size == m:
                lim = arr
            else:
                raise ValueError(f"ratio_limits['{blk.category}'] 需为标量或长度 {m} 的数组，"
                                 f"收到长度 {arr.size}")
        lst = terms.setdefault(blk.category, [])
        for j in range(m):
            if np.isfinite(hi_row[j]) and hi_row[j] > 0.0:
                d = float(lim[j]) if lim is not None else float(hi_row[j])
                if d > 0.0:
                    lst.append((blk.A[j], float(blk.b[j]), d))
            if np.isfinite(lo_row[j]) and lo_row[j] < 0.0:
                d = float(lim[j]) if lim is not None else -float(lo_row[j])
                if d > 0.0:
                    lst.append((-blk.A[j], -float(blk.b[j]), d))
    return {c: v for c, v in terms.items() if v}


def _ratio_value(blocks, x, terms=None):
    """计算解 x 的归一化利用率：返回 (R, {category: ρ_cat})。

    ρ_cat = max(0, 该类别所有行项的最大比值)（截零：负利用率不做“抵扣”，
    否则某一项的富余会把另一项顶出去，失去“各项都往里缩”的意义）。
    R = Σ_cat ρ_cat。与 _solve_min_ratio 的线性目标同构，故可用它给候选解排序。
    """
    x = np.asarray(x, dtype=float).ravel()
    if terms is None:
        terms = _ratio_row_terms(blocks)
    rho: dict[str, float] = {}
    for cat, lst in terms.items():
        rho[cat] = max(0.0, max(float((A @ x + b) / d) for A, b, d in lst))
    return float(sum(rho.values())), rho


def _penalty(blocks, x, rho):
    """元启发式惩罚目标：||T|| + rho * 加权归一化违约。"""
    x = np.asarray(x, dtype=float).ravel()
    pen, _, _ = _violation(blocks, x)
    return float(np.linalg.norm(x)) + rho * pen


def _multi_objectives(blocks, X):
    """NSGA-II 多目标：第 0 列 = ||T||，其后每列 = 某类别违约求和。"""
    X = np.asarray(X, dtype=float)
    cats = sorted({blk.category for blk in blocks})
    F = np.zeros((X.shape[0], 1 + len(cats)))
    for p in range(X.shape[0]):
        F[p, 0] = float(np.linalg.norm(X[p]))
        _, by_cat, _ = _violation(blocks, X[p])
        for j, c in enumerate(cats):
            F[p, 1 + j] = by_cat.get(c, 0.0)
    return F, cats
