# -*- coding: utf-8 -*-
"""索力优化求解器 ``CableForceOptimizer``。

三层字典序凸优化：

- ``balance``：分层（min-max → 字典序 → 2-范数）+ 两段罚，四类目标均衡；
- ``floor``  ：精度地板 min max|dz| → 地板面上最省索力 → ‖Z_T‖² 唯一化。

求解策略为「硬约束凸 → 弹性凸 → 凸 Pareto 前沿」，全程可复现。
"""

from __future__ import annotations

import dataclasses

import numpy as np

try:
    import cvxpy as cp
    _HAS_CVXPY = True
except Exception:  # pragma: no cover
    cp = None
    _HAS_CVXPY = False

try:
    from scipy.optimize import minimize as _scipy_minimize
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _scipy_minimize = None
    _HAS_SCIPY = False

from .constraint import (
    LinearConstraint,
    _DEFAULT_TOL,
    _achieved_values,
    _assemble_constraints,
    _is_feasible,
    _multi_objectives,
    _normalize_ratio_limits,
    _penalty,
    _ratio_row_terms,
    _ratio_value,
    _violation,
)


def _safe_solve(prob):
    """按“高精度→稳健”的顺序尝试多个求解器，取到 optimal 即止；异常/失败吞掉，
    由外层用 T.value 判定。字典序求解对精度敏感（逐层 cap 会放大误差），
    故优先用高精度内点法（Clarabel/ECOS），OSQP 开启 polish 收紧容差，SCS 兜底。"""
    installed = set(getattr(cp, "installed_solvers", lambda: [])())
    attempts = []
    if "CLARABEL" in installed:
        attempts.append(dict(solver=cp.CLARABEL))
    if "ECOS" in installed:
        attempts.append(dict(solver=cp.ECOS, abstol=1e-8, reltol=1e-8, feastol=1e-8))
    if "OSQP" in installed:
        attempts.append(dict(solver=cp.OSQP, eps_abs=1e-7, eps_rel=1e-7,
                             max_iter=40000, polish=True))
    attempts.append({})  # cvxpy 默认
    if "SCS" in installed:
        attempts.append(dict(solver=cp.SCS, eps=1e-7, max_iters=40000))

    for kw in attempts:
        try:
            prob.solve(**kw)
        except Exception:
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and prob.value is not None:
            if prob.status == "optimal":
                break  # 拿到精确最优即停；inaccurate 则继续尝试更好的
    return prob


def _build_soft_model(blocks, N, bounds):
    """构造带非负松弛变量的弹性凸模型（阶段二/三共用）。

    返回 (T, base_cons, soft_cons, total_viol_expr)：
    - base_cons : 索力上下界约束
    - soft_cons : 弹性化后的原约束（expr >= lo - s / expr <= hi + s）
    - total_viol: 加权归一化总违约表达式 Σ (weight/scale)·sum(s)
    """
    lo = bounds[:, 0]
    hi = bounds[:, 1]
    T = cp.Variable((N, 1))

    base_cons = []
    for i in range(N):
        if np.isfinite(lo[i]):
            base_cons.append(T[i] >= lo[i])
        if np.isfinite(hi[i]):
            base_cons.append(T[i] <= hi[i])

    soft_cons = []
    terms = []
    for blk in blocks:
        m = blk.A.shape[0]
        expr = blk.A @ T + blk.b.reshape(-1, 1)
        wk = blk.weight / blk.scale
        if blk.has_lo:
            s = cp.Variable((m, 1), nonneg=True)
            soft_cons.append(expr >= blk.lo_col - s)
            terms.append(wk * cp.sum(s))
        if blk.has_hi:
            s = cp.Variable((m, 1), nonneg=True)
            soft_cons.append(expr <= blk.hi_col + s)
            terms.append(wk * cp.sum(s))

    total = sum(terms) if terms else cp.Constant(0)
    return T, base_cons, soft_cons, total


def _build_soft_model_by_cat(blocks, N, bounds):
    """构造带松弛变量的弹性凸模型，并给出**逐类别、逐行最大违约**的 cvxpy 表达式。

    与 _build_soft_model 不同，这里的各类别违约表达式度量的是「该类别最坏单行违约」
    （epigraph：v >= 每行违约），与 _violation 返回的 by_cat_max 完全一致。
    这样字典序优化锁定的“最小违约”就是 _is_feasible 判定所依据的那个量，
    不会出现“报告值 9.6 vs 实际 4.16”的错位。

    返回 (T, base_cons, soft_cons, viol_by_cat)：
    - viol_by_cat : dict{category -> cvxpy 表达式}，每项 = 该类别最坏单行违约（物理单位）
    """
    lo = bounds[:, 0]
    hi = bounds[:, 1]
    T = cp.Variable((N, 1))

    base_cons = []
    for i in range(N):
        if np.isfinite(lo[i]):
            base_cons.append(T[i] >= lo[i])
        if np.isfinite(hi[i]):
            base_cons.append(T[i] <= hi[i])

    soft_cons = []
    cat_max: dict[str, list] = {}
    for blk in blocks:
        m = blk.A.shape[0]
        expr = blk.A @ T + blk.b.reshape(-1, 1)
        strain = []
        if blk.has_lo:
            strain.append(blk.lo_col - expr)      # 下界违约（>=0 为违约量）
            # 弹性化：允许该行超出下界，由 s 吸收（用于可行解，keep >= lo 的硬形式）
            s = cp.Variable((m, 1), nonneg=True)
        if blk.has_hi:
            strain.append(expr - blk.hi_col)      # 上界违约（>=0 为违约量）
        if not strain:
            continue
        # 该块最坏单行违约 v：v >= 每一行的违约量（凸 epigraph，取 max）
        v = cp.Variable(nonneg=True)
        for st in strain:
            soft_cons.append(v >= cp.max(st))
        cat_max.setdefault(blk.category, []).append(v)

    viol_by_cat = {c: (sum(terms) if terms else cp.Constant(0))
                   for c, terms in cat_max.items()}
    return T, base_cons, soft_cons, viol_by_cat


# ==============================================================================
# 阶段一：硬约束凸优化
# ==============================================================================


def _solve_convex_hard(blocks, N, bounds, verbose):
    """cvxpy（缺省时 scipy trust-constr）求解硬约束凸问题。返回 (T, status)。"""
    lo = bounds[:, 0]
    hi = bounds[:, 1]

    if _HAS_CVXPY:
        T = cp.Variable((N, 1))
        cons = []
        for blk in blocks:
            expr = blk.A @ T + blk.b.reshape(-1, 1)
            if blk.has_lo:
                cons.append(expr >= blk.lo_col)
            if blk.has_hi:
                cons.append(expr <= blk.hi_col)
        for i in range(N):
            if np.isfinite(lo[i]):
                cons.append(T[i] >= lo[i])
            if np.isfinite(hi[i]):
                cons.append(T[i] <= hi[i])

        prob = cp.Problem(cp.Minimize(cp.norm(T, "fro")), cons)
        _safe_solve(prob)

        if T.value is None:
            return None, prob.status
        return np.asarray(T.value, dtype=float).reshape(-1, 1), prob.status

    # ---- scipy 降级路径（trust-constr 求解凸 QP） ----
    if not _HAS_SCIPY:
        return None, "no_solver"
    from scipy.optimize import LinearConstraint as _SCLC

    rows_A, lb_list, ub_list = [], [], []
    for blk in blocks:
        rows_A.append(blk.A)
        b = np.ravel(blk.b)
        lo_b = np.broadcast_to(np.asarray(blk.lo, dtype=float), b.shape)
        hi_b = np.broadcast_to(np.asarray(blk.hi, dtype=float), b.shape)
        lb_list.append(np.where(np.isfinite(lo_b), lo_b - b, -np.inf))
        ub_list.append(np.where(np.isfinite(hi_b), hi_b - b, np.inf))
    A_big = np.vstack(rows_A) if rows_A else np.zeros((0, N))
    lb = np.concatenate(lb_list) if lb_list else np.array([])
    ub = np.concatenate(ub_list) if ub_list else np.array([])
    lin = _SCLC(A_big, lb, ub)

    bnds = [(lo[i] if np.isfinite(lo[i]) else -1e4, hi[i] if np.isfinite(hi[i]) else 1e4) for i in range(N)]

    x0 = np.zeros(N)
    arch = next((blk for blk in blocks if blk.category == "arch"), blocks[0])
    try:
        x0 = np.linalg.lstsq(arch.A, -arch.b, rcond=None)[0]
        x0 = np.clip(x0, [b[0] for b in bnds], [b[1] for b in bnds])
    except Exception:
        pass

    res = _scipy_minimize(
        lambda x: 0.5 * float(x @ x), x0, jac=lambda x: x,
        constraints=[lin], bounds=bnds, method="trust-constr",
        options={"maxiter": 2000},
    )
    if res.x is None:
        return None, res.message
    return np.asarray(res.x).reshape(-1, 1), "optimal" if res.success else res.message


# ==============================================================================
# 目标 R：在满足全部硬约束的解集中最小化「归一化利用率之和」
# ==============================================================================


def _solve_min_ratio(blocks, N, bounds, verbose=False, terms=None):
    """min R = Σ_cat ρ_cat  s.t. 全部硬约束 + 索力上下界（线性规划）。

    ρ_cat = max(该类别各行项比值)，行项定义见 _ratio_row_terms。约束与
    _solve_convex_hard 完全相同，故解必可行；目标为线性 → 最优解唯一确定，
    不受求解器浮点噪声影响（这正是「解不稳定」的根源：原准则 min‖T‖ 与
    「各项都往里缩」无关，可行集内哪个点被选中取决于求解器）。

    terms : 已构造好的行项 dict（由调用方按 R 的基础值口径生成）；None 则按
        约束块的自然口径（= 本次给定目标）临时构造。

    返回 (T, {category: ρ_cat}, status)；cvxpy 不可用或求解失败返回 (None, None, status)。
    """
    if not _HAS_CVXPY:
        return None, None, "no_cvxpy"
    if terms is None:
        terms = _ratio_row_terms(blocks)
    if not terms:
        return None, None, "no_ratio_terms"

    lo_b, hi_b = bounds[:, 0], bounds[:, 1]
    T = cp.Variable((N, 1))
    cons = []
    for blk in blocks:
        expr = blk.A @ T + blk.b.reshape(-1, 1)
        if blk.has_lo:
            cons.append(expr >= blk.lo_col)
        if blk.has_hi:
            cons.append(expr <= blk.hi_col)
    for i in range(N):
        if np.isfinite(lo_b[i]):
            cons.append(T[i] >= lo_b[i])
        if np.isfinite(hi_b[i]):
            cons.append(T[i] <= hi_b[i])

    rho_vars = []
    for _cat, lst in terms.items():
        # nonneg：负利用率不做抵扣（见 _ratio_value 注释），同时保证目标有下界
        rho = cp.Variable(nonneg=True)
        for A, b, d in lst:
            cons.append(rho >= (A.reshape(1, -1) @ T + b) / d)
        rho_vars.append(rho)

    prob = cp.Problem(cp.Minimize(cp.sum(cp.hstack(rho_vars))), cons)
    _safe_solve(prob)
    if T.value is None:
        return None, None, prob.status

    Tv = np.asarray(T.value, dtype=float).reshape(-1, 1)
    _, rho = _ratio_value(blocks, Tv.ravel(), terms)
    if verbose:
        print(f"  [R] 最小归一化利用率之和: status={prob.status}, "
              f"R={sum(rho.values()):.4f}, 各项={ {k: round(v, 4) for k, v in rho.items()} }")
    return Tv, rho, prob.status


def _solve_min_ratio_elastic(blocks, N, bounds, terms=None, verbose=False):
    """**不可行**时的「整体最接近基础目标」解：min R = Σ_cat ρ_cat。

    与 `_solve_min_ratio` 的区别在于**放松哪些约束**：
      · 硬保留：索力变量上下界 bounds；**索力（cable）块的全部上下界** —— 索力是安全指标
        （下限=不许松弛/受压，上限=极限索力/K，即 K=2.5 那一条），属工程底线，弹性阶段
        也不能让它超限；
      · 放松为 R 中的目标：**线形 / 塔偏 / 应力** 三项控制目标（它们才是“期望值”，且正是
        它们互斥导致无解）。
    于是三项在 R 里按各自的基础值等权折中，不会出现“某项被彻底牺牲、另一项顶满”的失控局面
    （这正是原来 priority 字典序在不可行时的后果：排在最后的一项独自承担全部残差）。

    返回 (T, {category: ρ_cat}, status)；cvxpy 不可用或求解失败返回 (None, None, status)。
    """
    if not _HAS_CVXPY:
        return None, None, "no_cvxpy"
    if terms is None:
        terms = _ratio_row_terms(blocks)
    if not terms:
        return None, None, "no_ratio_terms"

    lo_b, hi_b = bounds[:, 0], bounds[:, 1]
    T = cp.Variable((N, 1))
    cons = []
    for i in range(N):
        if np.isfinite(lo_b[i]):
            cons.append(T[i] >= lo_b[i])
        if np.isfinite(hi_b[i]):
            cons.append(T[i] <= hi_b[i])
    for blk in blocks:      # 索力（安全指标）保持硬约束，其余目标交给 R 折中
        if blk.category != "cable":
            continue
        expr = blk.A @ T + blk.b.reshape(-1, 1)
        if blk.has_lo:
            cons.append(expr >= blk.lo_col)
        if blk.has_hi:
            cons.append(expr <= blk.hi_col)

    rho_vars = []
    for _cat, lst in terms.items():
        rho = cp.Variable(nonneg=True)
        for A, b, d in lst:
            cons.append(rho >= (A.reshape(1, -1) @ T + b) / d)
        rho_vars.append(rho)

    prob = cp.Problem(cp.Minimize(cp.sum(cp.hstack(rho_vars))), cons)
    _safe_solve(prob)
    if T.value is None:
        return None, None, prob.status

    Tv = np.asarray(T.value, dtype=float).reshape(-1, 1)
    _, rho = _ratio_value(blocks, Tv.ravel(), terms)
    if verbose:
        print(f"  [R·弹性] 不可行时整体最接近基础目标: status={prob.status}, "
              f"R={sum(rho.values()):.4f}, 各项={ {k: round(v, 4) for k, v in rho.items()} }")
    return Tv, rho, prob.status


# ==============================================================================
# 分层（lexicographic）目标：min-max → priority 字典序 → 2-范数整体贴合
# ==============================================================================


def _dev_row_terms(blocks, limits=None):
    """每个物理行一个「归一化偏差」项 (A_row, b_row, d)，项值 = (A_row·x + b_row)/d。

    供**2-范数次级目标** Σ 项值² 使用：平方后符号无关，故对称行只记一次（不拆 ±）。
    分母 d 的口径与 `_ratio_row_terms` 完全一致：
      · 上界行 (hi>0)          → d = hi（或 limits[category] 覆盖值）
      · 负侧下界行 (lo<0)      → d = -lo（或覆盖值）
      · 非负下界行 (lo>=0，如索力下限) → 不参与
    limits : None 或 dict{category -> 标量 / 长度 m 数组}，覆盖分母（同 `_ratio_row_terms`）。

    返回 dict{category -> [(A_row, b_row, d), ...]}。
    """
    terms: dict[str, list] = {}
    for blk in blocks:
        m = blk.A.shape[0]
        lo_row = np.broadcast_to(np.asarray(blk.lo, dtype=float), (m,))
        hi_row = np.broadcast_to(np.asarray(blk.hi, dtype=float), (m,))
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
            d = None
            if np.isfinite(hi_row[j]) and hi_row[j] > 0.0:
                d = float(lim[j]) if lim is not None else float(hi_row[j])
            elif np.isfinite(lo_row[j]) and lo_row[j] < 0.0:
                d = float(lim[j]) if lim is not None else -float(lo_row[j])
            if d is not None and d > 0.0:
                lst.append((blk.A[j], float(blk.b[j]), d))
    return {c: v for c, v in terms.items() if v}


def _dev_resid_sq(terms_sq, x):
    """Σ_cat Σ_row ((A_row·x + b_row)/d)² —— 类内「整体贴合」的归一化残差平方和。"""
    x = np.asarray(x, dtype=float).ravel()
    s = 0.0
    for _cat, lst in (terms_sq or {}).items():
        for A, b, d in lst:
            s += float((A @ x + b) / d) ** 2
    return float(s)


def _soft_two_tier_terms(blocks, ideal_limits, weight, eps=1e-9, verbose=False):
    """**两段罚**行项：把「目标2」从硬约束改成**可协商的强偏好**。

    每个控制行按「目标1（理想）→ 目标2（必须）」做两段罚（对 |值|，凸、分段线性）：
      · |值| ≤ 目标1            → 罚 0                （已达理想，不罚）
      · 目标1 < |值| ≤ 目标2     → 0 → 1 线性缓升       （软区，越接近理想越好）
      · |值| > 目标2            → 1 + weight·(|值|-目标2)/目标2
                                                     （越限区，近似硬）
    实现为**凸函数的上包络**：每行给 2 条线性 epigraph 项，取 max 即得该分段函数
    （凸函数的上包络 = 延长各分段直线的 max，故与分段定义逐点一致）。

    目标2 = 该行自身的界（hi，或对称行的 -lo）；目标1 = ideal_limits[category]
    （= ratio_limits，理想值）。
    **越限段斜率锚定在 目标2**（= weight/目标2），与 目标1 无关 —— 于是 weight 的含义
    稳定为「超过目标2 每 1 倍目标2 就多罚 weight」，不会因为把 目标1 调小而变相放松越限。
    目标1 只影响软区（缓升段）：值越靠近理想、罚越小。

    目标1 的合法性：
      · 未给 / ≤0 / ≥目标2 → 退化为单段罚（目标1=0，此时两段斜率恰为 weight 倍关系）；
      · 为使分段函数保持**凸**（越限段不缓于缓升段）需 目标1 ≤ 目标2·(1-1/weight)；
        超过该上限时按上限**夹住**并打印提示（weight<=1 时无合法正理想，一律取 0）。
    weight 越大越接近硬约束（默认见构造器 target2_weight）。
    索力下限行（lo>0）不参与（与 R 口径一致）。

    返回 dict{category -> [(A_eff, b_eff, d=1.0), ...]}，供 `_solve_layered` 的 terms_max。
    """
    terms: dict[str, list] = {}
    for blk in blocks:
        m = blk.A.shape[0]
        lo_row = np.broadcast_to(np.asarray(blk.lo, dtype=float), (m,))
        hi_row = np.broadcast_to(np.asarray(blk.hi, dtype=float), (m,))
        lst = terms.setdefault(blk.category, [])
        ideal_scalar, ideal_arr = 0.0, None
        lim = ideal_limits.get(blk.category) if ideal_limits else None
        if lim is not None:
            arr = np.asarray(lim, dtype=float).ravel()
            if arr.size == 1:
                ideal_scalar = float(arr[0])
            elif arr.size == m:
                ideal_arr = arr
            else:
                raise ValueError(f"ratio_limits['{blk.category}'] 需为标量或长度 {m} 的数组，"
                                 f"收到长度 {arr.size}")
        for j in range(m):
            sides = []
            if np.isfinite(hi_row[j]) and hi_row[j] > 0.0:
                sides.append((blk.A[j], float(blk.b[j]), float(hi_row[j])))
            if np.isfinite(lo_row[j]) and lo_row[j] < 0.0:
                sides.append((-blk.A[j], -float(blk.b[j]), -float(lo_row[j])))
            if not sides:
                continue
            a = float(ideal_arr[j]) if ideal_arr is not None else ideal_scalar
            for A_, b_, bmust in sides:
                if bmust <= eps:
                    continue
                # 目标1 合法性：正、且 < 保证凸性的上限
                a_use = 0.0
                if a > 0.0 and weight > 1.0:
                    cap = bmust * (1.0 - 1.0 / weight)
                    a_use = min(a, cap)
                    if a_use < a - 1e-12 and verbose:
                        print(f"  [目标1] {blk.category}: 理想值 {a:g} 超过上限 {cap:g}"
                              f"（= 目标2 {bmust:g} × (1-1/{weight:g})），按 {cap:g} 夹住")
                span = bmust - a_use                     # 缓升段: a_use → bmust 映射到 0 → 1
                # 第1段（缓升）：(y - a_use)/span，y = 目标2 处 = 1
                lst.append((A_ / span, (b_ - a_use) / span, 1.0))
                # 第2段（越限重罚）：1 + weight*(y - 目标2)/目标2，斜率锚定 目标2
                lst.append((A_ * weight / bmust,
                            1.0 + weight * (b_ - bmust) / bmust, 1.0))
    return {c: v for c, v in terms.items() if v}


def _solve_layered(blocks, N, bounds, terms_max, terms_sq=None,
                   priority=("arch", "stress", "cable", "tower"),
                   hard_categories=None, lock_relax=1e-4, verbose=False):
    """**分层（lexicographic）最优**：min-max → priority 字典序 → 2-范数整体贴合。

    逐层均为凸问题、逐层锁定最优值，故解唯一、可复现：

      第1层 · min-max  : min J, J >= ρ_c ∀c，ρ_c = 该类各行项的最大值（epigraph）。
                         → 把**最坏的那一类**压到最小 ⇒ 四项都不失控、无人被牺牲。
      第2层 · 字典序   : 在第1层最优面（J <= J*(1+lock)）内，按 priority 顺序
                         （默认 arch→stress→cable→tower）逐个把 ρ_c 压到最小并锁定
                         ⇒ “靠前的项尽可能好”，且因有 J 兜底不会把末位顶崩。
      第3层 · 2-范数   : 在前两层锁定的最优面内，min Σ ((A·x+b)/d)² + ε‖T‖²
                         ⇒ 类内整体贴合（max 看不见的分布信息）+ 唯一化。

    hard_categories : None = 全部约束块作硬约束（**可行时**用）；
                      {"cable"} = 只把索力（安全指标）作硬约束，线形/塔偏/应力只进目标
                      （**不可行时的弹性**用，与 `_solve_min_ratio_elastic` 同口径）。
    terms_max : dict{cat -> [(A,b,d), ...]}，各项 = 归一化偏差（`_ratio_row_terms` 生成）。
    terms_sq  : dict{cat -> [(A,b,d), ...]}，每个物理行一项（`_dev_row_terms` 生成）。
    lock_relax: 逐层锁定的相对松弛（默认 1e-4，远大于求解器精度、远小于真实差异）。

    返回 (T, rho_final, resid_sq, status)；cvxpy 不可用或无行项时返回 (None, None, None, status)。
    """
    if not _HAS_CVXPY:
        return None, None, None, "no_cvxpy"
    terms_max = terms_max or {}
    if not terms_max:
        return None, None, None, "no_ratio_terms"
    terms_sq = terms_sq or {}

    lo_b, hi_b = bounds[:, 0], bounds[:, 1]
    T = cp.Variable((N, 1))
    cons = []
    for i in range(N):
        if np.isfinite(lo_b[i]):
            cons.append(T[i] >= lo_b[i])
        if np.isfinite(hi_b[i]):
            cons.append(T[i] <= hi_b[i])
    for blk in blocks:
        if hard_categories is not None and blk.category not in hard_categories:
            continue
        expr = blk.A @ T + blk.b.reshape(-1, 1)
        if blk.has_lo:
            cons.append(expr >= blk.lo_col)
        if blk.has_hi:
            cons.append(expr <= blk.hi_col)

    rho_vars = {}
    for cat, lst in terms_max.items():
        rho = cp.Variable(nonneg=True)
        for A, b, d in lst:
            cons.append(rho >= (A.reshape(1, -1) @ T + b) / d)
        rho_vars[cat] = rho

    # ---- 第1层：min-max（谁利用率最大就先压谁；不牺牲任何一项）----
    J = cp.Variable(nonneg=True)
    for rho in rho_vars.values():
        cons.append(J >= rho)
    prob = cp.Problem(cp.Minimize(J), cons)
    _safe_solve(prob)
    if T.value is None:
        return None, None, None, f"layer1:{prob.status}"
    T_last = np.asarray(T.value, dtype=float).reshape(-1, 1)
    Jstar = float(J.value)
    cons.append(J <= Jstar * (1.0 + lock_relax) + 1e-6)

    # ---- 第2层：priority 字典序（在 min-max 最优面内，靠前的项尽可能好）----
    order = [c for c in priority if c in rho_vars]
    order += [c for c in rho_vars if c not in order]
    rho_star = {}
    for cat in order:
        rho = rho_vars[cat]
        prob = cp.Problem(cp.Minimize(rho), cons)
        _safe_solve(prob)
        if T.value is None:
            break
        T_last = np.asarray(T.value, dtype=float).reshape(-1, 1)
        rs = float(rho.value)
        rho_star[cat] = rs
        cons.append(rho <= rs * (1.0 + lock_relax) + 1e-6)

    # ---- 第3层：2-范数整体贴合（+ 极小 ‖T‖² 唯一化）----
    resid = []
    for _cat, lst in terms_sq.items():
        for A, b, d in lst:
            resid.append((A.reshape(1, -1) @ T + b) / d)
    if resid:
        obj = cp.sum_squares(cp.hstack(resid)) + 1e-8 * cp.sum_squares(T)
        prob = cp.Problem(cp.Minimize(obj), cons)
        _safe_solve(prob)
        if T.value is not None:
            T_last = np.asarray(T.value, dtype=float).reshape(-1, 1)

    _, rho_final = _ratio_value(None, T_last.ravel(), terms=terms_max)
    resid_val = _dev_resid_sq(terms_sq, T_last.ravel())
    if verbose:
        print(f"  [分层] min-max J*={Jstar:.4f}; 字典序锁定="
              f"{ {k: round(v, 4) for k, v in rho_star.items()} }; 归一化残差平方和={resid_val:.4g}")
    return T_last, rho_final, resid_val, "optimal"


# ==============================================================================
# 地板模式（P1）：先求「精度地板」，再求贴地板的「最省索力」解
# ==============================================================================


def _arch_block_of(blocks):
    """取出唯一的 arch 约束块。

    地板模式下它只提供 A_arch、b_arch（A = C1C2，b = C1·dxg），
    **不参与可行域** —— 它是被最小化的对象，不是约束。
    """
    arch = [b for b in blocks if b.category == "arch"]
    if len(arch) != 1:
        raise ValueError(
            "floor 目标需要且仅需要一个 arch 约束块"
            f"（构造器需 include_arch=True）；当前找到 {len(arch)} 个")
    return arch[0]


def _solve_floor_lex(blocks, N, bounds, lock_relax=1e-4, force_obj="max_stage",
                     tension_cap=None, verbose=False):
    """地板模式：三层字典序凸优化。返回 (T, floor_info, status)。

    层0（地板）    min t   s.t.  -t <= A_arch·T + b_arch <= t,  T ∈ F
    层1（最省索力）min s   s.t.  s >= 逐阶段实际索力（force_obj='max_stage'）
                               或 s >= Z_T（force_obj='max_z'）
    层2（唯一化）  min ‖T‖²，在 t ≤ t*(1+lock)、s ≤ s*(1+lock) 的最优面内

    F = 其余全部约束块（扣塔偏位/索力/应力）+ 索力上下界 [+ tension_cap]。

    tension_cap : None（默认，Z_T 只作「无应力参考力」，只约束各阶段实际索力）；
                  一维数组 (N,) 时额外加 Z_T <= tension_cap
                  （「Z_T 当现场张拉力」口径：传各索上限 U）。
    force_obj   : 'max_stage'（默认，周银式 min max 实际索力）
                  'max_z'（min max 无应力索力 Z_T）
                  'none'（跳过第 1 层）
    """
    if not _HAS_CVXPY:
        return None, {"status": "no_cvxpy"}, "no_cvxpy"

    ab = _arch_block_of(blocks)
    Aa, ba = ab.A, np.ravel(ab.b)

    lo_b, hi_b = bounds[:, 0], bounds[:, 1]
    T = cp.Variable((N, 1))
    t = cp.Variable(nonneg=True)
    cons = [Aa @ T + ba.reshape(-1, 1) <= t,
            -(Aa @ T + ba.reshape(-1, 1)) <= t]

    # F：除 arch 外的全部约束块，一律硬约束
    for blk in blocks:
        if blk is ab:
            continue
        expr = blk.A @ T + blk.b.reshape(-1, 1)
        if blk.has_lo:
            cons.append(expr >= blk.lo_col)
        if blk.has_hi:
            cons.append(expr <= blk.hi_col)
    for i in range(N):
        if np.isfinite(lo_b[i]):
            cons.append(T[i] >= lo_b[i])
        if np.isfinite(hi_b[i]):
            cons.append(T[i] <= hi_b[i])
    if tension_cap is not None:
        cap = np.asarray(tension_cap, dtype=float).ravel()
        if cap.size == 1:
            cap = np.full(N, float(cap[0]))
        if cap.size != N:
            raise ValueError(f"tension_cap 长度 {cap.size} 与索数 {N} 不一致")
        cons.append(T <= cap.reshape(-1, 1))

    status = []
    prob = cp.Problem(cp.Minimize(t), cons)
    _safe_solve(prob)
    status.append(f"layer0:{prob.status}")
    if T.value is None or t.value is None:
        return None, {"status": "; ".join(status)}, prob.status
    eps = float(t.value)
    cons.append(t <= eps * (1.0 + lock_relax) + 1e-9)

    s_star = float("nan")
    if force_obj in ("max_stage", "max_z"):
        s = cp.Variable()
        if force_obj == "max_stage":
            cable_blocks = [b for b in blocks if b.category == "cable"]
            if cable_blocks:
                for blk in cable_blocks:
                    cons.append(s >= blk.A @ T + blk.b.reshape(-1, 1))
            else:
                force_obj = "max_z"          # 未启用索力约束 → 退化为 min max Z_T
        if force_obj == "max_z":
            cons.append(s >= T)
        prob = cp.Problem(cp.Minimize(s), cons)
        _safe_solve(prob)
        status.append(f"layer1:{prob.status}")
        if T.value is None or s.value is None:
            return None, {"status": "; ".join(status), "eps": eps}, prob.status
        s_star = float(s.value)
        cons.append(s <= s_star * (1.0 + lock_relax) + 1e-6)

    prob = cp.Problem(cp.Minimize(cp.sum_squares(T)), cons)
    _safe_solve(prob)
    status.append(f"layer2:{prob.status}")
    if T.value is None:
        return None, {"status": "; ".join(status), "eps": eps}, prob.status

    Tv = np.asarray(T.value, dtype=float).reshape(-1, 1)
    dz = Aa @ Tv.ravel() + ba
    achieved = float(np.abs(dz).max())
    info = {
        "status": "; ".join(status),
        "eps": eps,
        "achieved": achieved,
        "gap": (achieved / eps - 1.0) if eps > 1e-9 else 0.0,
        "force_obj": force_obj,
        "max_force": s_star,
        "max_T": float(Tv.max()),
        "min_T": float(Tv.min()),
        "norm_T": float(np.linalg.norm(Tv)),
        "tension_cap": tension_cap is not None,
    }
    if verbose:
        print(f"  [地板] eps={eps:.6f} mm | 实算 max|dz|={achieved:.6f} mm "
              f"| 离地板 {info['gap'] * 100:+.4f}% | 最省索力指标={s_star:.3f} t")
    return Tv, info, "optimal"


# ==============================================================================
# 阶段二：弹性凸优化（字典序：先最小违约，再最小索力；永远有解）
# ==============================================================================


def _solve_convex_elastic(blocks, N, bounds, relax, verbose):
    """字典序弹性凸优化。返回 (T, Vmin_weighted) 或 (None, None)。

    Phase A: min 加权总违约 V* → 得“最接近可行”的违约下界。
    Phase B: 固定 V <= V*(1+relax) 下 min ||T||^2 → 在近似可行集里挑最小索力。
    """
    if not _HAS_CVXPY:
        return None, None

    T, base, soft, total = _build_soft_model(blocks, N, bounds)

    # Phase A —— 最小化总违约
    _safe_solve(cp.Problem(cp.Minimize(total), base + soft))
    if T.value is None:
        return None, None
    T_phaseA = np.asarray(T.value, dtype=float).reshape(-1, 1)
    Vmin = float(total.value)

    # Phase B —— 近似可行集内最小索力
    cap = Vmin * (1.0 + relax) + 1e-9
    _safe_solve(cp.Problem(cp.Minimize(cp.sum_squares(T)), base + soft + [total <= cap]))
    if T.value is None:
        return T_phaseA, Vmin  # Phase B 失败则退回 Phase A 解
    return np.asarray(T.value, dtype=float).reshape(-1, 1), Vmin


def _solve_convex_lexicographic(blocks, N, bounds, priority, relax, verbose):
    """字典序（抢占式）弹性凸优化 —— 返回唯一、确定、几何优先的最优解。

    按 priority 给定的类别优先级，逐层做凸优化：
      第 k 层：在“前 k-1 层违约已被固定在各自最小值(允许 relax 上浮)”的前提下，
               最小化第 k 层类别的违约 V_k*，然后加约束 V_k <= V_k*(1+relax)。
    最后一层：在所有类别违约都被固定后，最小化 ||T||^2。

    这样：成拱偏差(arch) 先被压到最小 → 再压主拱肋应力(stress) → 再压平衡后索力(cable)
    → 再压扣塔偏位(tower) → 最后才在这些都锁定的“最优面”上挑最小索力。
    目标一变时结果依然确定、不再随前沿网格跳动，
    且严格是“成拱最优先、应力次之”准则下的全局最优。

    返回 (T, order_info)；cvxpy 不可用返回 (None, None)。
    """
    if not _HAS_CVXPY:
        return None, None

    T, base, soft, viol_by_cat = _build_soft_model_by_cat(blocks, N, bounds)

    present = [c for c in priority if c in viol_by_cat]
    # priority 未覆盖到的类别追加到末尾（保证所有违约都参与字典序，不被遗漏）
    present += [c for c in viol_by_cat if c not in present]

    fixed_caps = []
    order_info = []
    for cat in present:
        expr = viol_by_cat[cat]
        _safe_solve(cp.Problem(cp.Minimize(expr), base + soft + fixed_caps))
        if T.value is None:
            return None, None
        vstar = float(expr.value)
        cap = vstar * (1.0 + relax) + 1e-9
        fixed_caps.append(expr <= cap)
        order_info.append({"category": cat, "min_viol": vstar})
        if verbose:
            print(f"    [字典序] 锁定 {cat}: 最小违约={vstar:.6g}")

    # 末层：所有违约锁定后，最小化索力范数
    _safe_solve(cp.Problem(cp.Minimize(cp.sum_squares(T)), base + soft + fixed_caps))
    if T.value is None:
        return None, None
    return np.asarray(T.value, dtype=float).reshape(-1, 1), order_info


# ==============================================================================
# 阶段三：凸 ε-约束 Pareto 前沿（取代 NSGA-II）
# ==============================================================================


def _pareto_convex(blocks, N, bounds, n_points, verbose):
    """在 (总违约 V, ||T||) 两目标间做 ε-约束扫描，逐点凸优化。

    对每个 ε：min ||T|| s.t. 总违约 <= ε。ε 越大越松、||T|| 越小，
    形成一条真正的凸 Pareto 前沿。返回 {'points':[...], 'knee':idx, 'cats':...}。
    """
    if not _HAS_CVXPY:
        return None

    T, base, soft, total = _build_soft_model(blocks, N, bounds)

    # V 下界（最小违约端）
    _safe_solve(cp.Problem(cp.Minimize(total), base + soft))
    if T.value is None:
        return None
    Vmin = float(total.value)

    # V 上界（最小索力端）：允许极大违约，看 ||T||→最小时违约有多大
    eps = cp.Parameter(nonneg=True)
    prob_norm = cp.Problem(cp.Minimize(cp.sum_squares(T)), base + soft + [total <= eps])
    eps.value = max(Vmin * 1e6, 1e6)
    _safe_solve(prob_norm)
    Vmax = float(total.value) if T.value is not None else Vmin * 10.0

    lo_e = max(Vmin, 0.0) + 1e-9
    hi_e = max(Vmax, lo_e * (1.0 + 1e-6))
    grid = np.geomspace(lo_e, hi_e, n_points) if hi_e > lo_e else np.array([lo_e])

    pts = []
    for e in grid:
        eps.value = float(e)
        _safe_solve(prob_norm)
        if T.value is None:
            continue
        Tv = np.asarray(T.value, dtype=float).reshape(-1, 1)
        pen, sraw, mraw = _violation(blocks, Tv.ravel())
        pts.append({
            "T": Tv,
            "norm": float(np.linalg.norm(Tv)),
            "penalty": pen,
            "violation_sum": sraw,
            "violation_max": mraw,
        })
    if not pts:
        return None

    # 膝盖点：在归一化的 (penalty, norm) 空间里离理想点(min,min)最近者
    P = np.array([[p["penalty"], p["norm"]] for p in pts], dtype=float)
    Pn = P.copy()
    for c in range(2):
        mn, mx = P[:, c].min(), P[:, c].max()
        Pn[:, c] = (P[:, c] - mn) / (mx - mn) if mx > mn else 0.0
    knee = int(np.argmin(np.linalg.norm(Pn, axis=1)))

    return {"points": pts, "knee": knee}


# ==============================================================================
# 后备（仅 cvxpy 不可用时或 legacy 策略）：PSO + NSGA-II
# ==============================================================================


def _solve_pso(blocks, N, bounds, rho, pop_size, iters, seed, verbose):
    """标准 PSO（惯性权重线性递减）最小化 ||T|| + rho·总违约。返回 (T, penalty)。"""
    rng = np.random.default_rng(seed)
    lo = bounds[:, 0]
    hi = bounds[:, 1]

    X = lo + (hi - lo) * rng.random((pop_size, N))
    V = np.zeros_like(X)
    Vmax = 0.2 * (hi - lo)

    F = np.array([_penalty(blocks, x, rho) for x in X])
    pbest = X.copy()
    pbest_f = F.copy()
    gbest = pbest[np.argmin(pbest_f)].copy()
    gbest_f = float(pbest_f.min())

    w0, w1, c1, c2 = 0.9, 0.4, 2.0, 2.0
    for it in range(iters):
        w = w0 - (w0 - w1) * (it / max(1, iters - 1))
        r1 = rng.random((pop_size, N))
        r2 = rng.random((pop_size, N))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        V = np.clip(V, -Vmax, Vmax)
        X = np.clip(X + V, lo, hi)

        F = np.array([_penalty(blocks, x, rho) for x in X])
        improved = F < pbest_f
        pbest[improved] = X[improved]
        pbest_f[improved] = F[improved]
        if pbest_f.min() < gbest_f:
            gbest = pbest[np.argmin(pbest_f)].copy()
            gbest_f = float(pbest_f.min())

        if verbose and (it % max(1, iters // 5) == 0 or it == iters - 1):
            print(f"    [PSO] iter {it + 1}/{iters}, best penalty = {gbest_f:.6g}")

    pen, _, _ = _violation(blocks, gbest)
    return gbest.reshape(-1, 1), pen


def _dominates(a, b):
    """最小化意义下 a 是否支配 b（元素级 <= 且至少一个 <）。"""
    return bool(np.all(a <= b) and np.any(a < b))


def _fast_non_dominated_sort(F):
    """快速非支配排序，返回 (fronts, rank)。"""
    n = F.shape[0]
    S = [[] for _ in range(n)]
    n_dom = np.zeros(n, dtype=int)
    rank = np.zeros(n, dtype=int)
    fronts = []

    front0 = []
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(F[p], F[q]):
                S[p].append(q)
            elif _dominates(F[q], F[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            rank[p] = 0
            front0.append(p)
    fronts.append(front0)

    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    rank[q] = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)

    return fronts[:-1], rank


def _crowding_distance(F):
    """计算同一前沿内的拥挤距离（边界点取 inf）。"""
    k = F.shape[0]
    if k <= 2:
        return np.full(k, np.inf)
    dist = np.zeros(k)
    for m in range(F.shape[1]):
        order = np.argsort(F[:, m])
        f = F[order, m]
        span = f[-1] - f[0]
        if span <= 0:
            continue
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        dist[order[1:-1]] += (f[2:] - f[:-2]) / span
    return dist


def _sbx(p1, p2, lo, hi, eta, rng):
    u = rng.random(p1.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)),
                    (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = np.clip(0.5 * ((1 + beta) * p1 + (1 - beta) * p2), lo, hi)
    c2 = np.clip(0.5 * ((1 - beta) * p1 + (1 + beta) * p2), lo, hi)
    return c1, c2


def _polynomial_mutation(x, lo, hi, eta, mut_prob, rng):
    x = x.copy()
    for i in range(x.shape[0]):
        if rng.random() < mut_prob:
            u = rng.random()
            if u < 0.5:
                delta = (2 * u) ** (1 / (eta + 1)) - 1
            else:
                delta = 1 - (2 * (1 - u)) ** (1 / (eta + 1))
            x[i] = x[i] + delta * (hi[i] - lo[i])
    return np.clip(x, lo, hi)


def _nsga2(objective_fn, bounds, pop_size, n_gen, seed, verbose):
    """通用 NSGA-II。objective_fn(X) -> (pop, M)。返回 (X, F)。"""
    rng = np.random.default_rng(seed)
    N = bounds.shape[0]
    lo = bounds[:, 0]
    hi = bounds[:, 1]

    X = lo + (hi - lo) * rng.random((pop_size, N))
    F = objective_fn(X)

    for gen in range(n_gen):
        fronts, rank = _fast_non_dominated_sort(F)

        crowd = np.zeros(pop_size)
        for fr in fronts:
            crowd[fr] = _crowding_distance(F[fr])

        offspring = []
        while len(offspring) < pop_size:
            cand = [rng.integers(0, pop_size) for _ in range(2)]
            p1 = X[min(cand, key=lambda i: (rank[i], -crowd[i]))]
            cand = [rng.integers(0, pop_size) for _ in range(2)]
            p2 = X[min(cand, key=lambda i: (rank[i], -crowd[i]))]
            c1, c2 = _sbx(p1, p2, lo, hi, 20.0, rng)
            offspring.append(_polynomial_mutation(c1, lo, hi, 20.0, 1.0 / N, rng))
            offspring.append(_polynomial_mutation(c2, lo, hi, 20.0, 1.0 / N, rng))
        offspring = np.array(offspring[:pop_size])

        X_all = np.vstack([X, offspring])
        F_all = objective_fn(X_all)
        fronts_all, rank_all = _fast_non_dominated_sort(F_all)

        X_next, F_next = [], []
        count = 0
        for fr in fronts_all:
            if count + len(fr) <= pop_size:
                X_next.append(X_all[fr])
                F_next.append(F_all[fr])
                count += len(fr)
            else:
                remain = pop_size - count
                fr = np.asarray(fr)
                cd = _crowding_distance(F_all[fr])
                order = fr[np.argsort(-cd)]
                X_next.append(X_all[order[:remain]])
                F_next.append(F_all[order[:remain]])
                break
        X = np.vstack(X_next)
        F = np.vstack(F_next)

        if verbose and (gen % max(1, n_gen // 5) == 0 or gen == n_gen - 1):
            print(f"    [NSGA-II] gen {gen + 1}/{n_gen}, front1 = {len(fronts_all[0])}")

    return X, F


def _select_pareto_solution(blocks, X, F, tol, verbose):
    """从 NSGA-II 非支配前沿里挑一个 Pareto 解（后备用）。

    优先：各类别违约均在容差内的个体中范数最小者；
    若无，则取膝盖点（归一化目标空间中距理想点最近者）。
    """
    X = np.asarray(X)
    F = np.asarray(F)

    feas_mask = []
    for p in range(X.shape[0]):
        _, _, mraw = _violation(blocks, X[p])
        feas_mask.append(_is_feasible(mraw, tol))
    feas_mask = np.asarray(feas_mask)

    if feas_mask.any():
        idx = np.where(feas_mask)[0]
        pick = idx[np.argmin(F[idx, 0])]
    else:
        Fn = F.copy()
        for m in range(F.shape[1]):
            fmin, fmax = F[:, m].min(), F[:, m].max()
            Fn[:, m] = (F[:, m] - fmin) / (fmax - fmin) if fmax > fmin else 0.0
        pick = int(np.argmin(np.linalg.norm(Fn, axis=1)))

    return X[pick].reshape(-1, 1), F[pick]


# ==============================================================================
# 类：索力优化求解器
# ==============================================================================


class CableForceOptimizer:
    """索力优化求解器（全凸三级级联：硬约束凸 → 弹性凸 → 凸 Pareto 前沿）。

    实例化时一次性传入影响矩阵（OpenSees 提取代价高），之后用 `solve()` 反复调用，
    只需传控制目标即可，换目标无需重建模型。
    """

    def __init__(
        self,
        C1, C2, dxg_dead,
        ImpactMatrix=None, dxg_vector=None,
        Cable_matrix=None, cableForce_dxg_vector=None,
        cable_stress_matrix=None, cable_dxg_stress_matrix=None,
        C1_stress_ImpactMatrix=None, C2_stress_ImpactMatrix=None, dzg_stress_Matrix=None,
        include_arch=True,
        nonneg=False, T_lower=None, T_upper=None,
        tol=None,
        priority=("arch", "stress", "cable", "tower"),
        cable_zero_tol=1e-8,
        ratio_limits=None, target2_weight=20.0,
        verbose=True,
    ):
        """
        参数
        ----
        C1, C2, dxg_dead                        : 主拱线形控制所需矩阵（必填）
        ImpactMatrix, dxg_vector                : 扣塔偏位控制（可选，None=不启用）
        Cable_matrix, cableForce_dxg_vector     : 索力（下限 + 上限）控制（可选）
        cable_stress_matrix, cable_dxg_stress_matrix : 施工过程主拱肋应力上限控制（B套，可选）
        C1_stress_ImpactMatrix, C2_stress_ImpactMatrix, dzg_stress_Matrix
                                                : 拆索成拱主拱肋应力上限控制（A套，可选）
                                                  应力均为上限：应力 <= target_stress
        nonneg    : 是否强制 T >= 0（默认 False，与原代码一致）
        T_lower / T_upper : 索力上下界（吨），None 时自动给出宽松界
        tol       : dict，按类别的物理绝对容差（可行性判定），缺省见 _DEFAULT_TOL
        priority  : 分层最优第 2 层「字典序」的顺序（默认 成拱→应力→索力→塔偏）：
                    第 1 层 min-max 之后，在最优面内按此顺序把各类利用率逐个再压到最小。
        cable_zero_tol : 索力影响矩阵的“存在性阈值”。|数值|<=该阈值视为“索不存在/未张拉”，
                    跳过其索力上/下限约束（否则 0>=tF 在 tF>0 时恒矛盾、误判无可行解）。
        （索力上限为 solve() 的 target，见 `target_cableForce_upper` / `cable_upper_stages`）
        ratio_limits : **目标1（理想值）**：dict{category->值} 或长度 4 的
                    [线形, 塔偏, 索力, 应力]（cable 项 = 平衡后索力上限）。**只作两段罚
                    的自由区分界**：值落在该界以内完全不罚。未给某项则该类按「理想=0」
                    单段罚。不影响 ρ 的分母（恒为 目标2/允许值），也不影响 2-范数权重。
                    需 0 < 目标1 ≤ 目标2·(1-1/weight) 才能保持分段凸（越限段更陡）；
                    超过上限会按上限夹住并打印提示。
        target2_weight : 越限区的斜率（默认 20），含义 = 「每超过 1 倍目标2 就多罚这么多」：
                    越大越接近硬约束。
        verbose   : 是否打印过程

        说明：目标函数已固定为「分层 + 两段罚」——第1层 min-max（不失控）、第2层按
        priority 字典序（靠前项尽可能好）、第3层 2-范数整体贴合；线形/塔偏/应力按两段罚
        把「目标2」当可协商的强偏好（目标1 以内不罚、超过目标2 重罚），索力安全始终硬约束。
        旧的比例目标开关与后备路径（PSO/NSGA-II/Pareto/硬约束级联）已从参数面移除，
        内部实现保留但不再可切换。
        """
        self.C1 = np.asarray(C1, dtype=float)
        self.C2 = np.asarray(C2, dtype=float)
        self.dxg_dead = np.asarray(dxg_dead, dtype=float)
        if self.C2.ndim != 2:
            raise ValueError("C2 应为二维影响矩阵")

        self.ImpactMatrix = None if ImpactMatrix is None else np.asarray(ImpactMatrix, dtype=float)
        self.dxg_vector = None if dxg_vector is None else np.asarray(dxg_vector, dtype=float)
        self.Cable_matrix = None if Cable_matrix is None else np.asarray(Cable_matrix, dtype=float)
        self.cableForce_dxg_vector = (None if cableForce_dxg_vector is None
                                      else np.asarray(cableForce_dxg_vector, dtype=float))
        self.cable_stress_matrix = (None if cable_stress_matrix is None
                                    else np.asarray(cable_stress_matrix, dtype=float))
        self.cable_dxg_stress_matrix = (None if cable_dxg_stress_matrix is None
                                        else np.asarray(cable_dxg_stress_matrix, dtype=float))
        self.C1_stress_ImpactMatrix = (None if C1_stress_ImpactMatrix is None
                                       else np.asarray(C1_stress_ImpactMatrix, dtype=float))
        self.C2_stress_ImpactMatrix = (None if C2_stress_ImpactMatrix is None
                                       else np.asarray(C2_stress_ImpactMatrix, dtype=float))
        self.dzg_stress_Matrix = (None if dzg_stress_Matrix is None
                                  else np.asarray(dzg_stress_Matrix, dtype=float))

        # 配置
        self.nonneg = nonneg
        self.T_lower = T_lower
        self.T_upper = T_upper
        self.weights = {}          # 旧罚函数用的按类权重；分层目标不用，固定为空
        self.tol = dict(_DEFAULT_TOL)
        if tol:
            self.tol.update(tol)
        self.priority = tuple(priority)
        self.cable_zero_tol = cable_zero_tol
        # 目标函数：固定为「分层 + 两段罚」。
        #   线形/塔偏/应力 按两段罚把「目标2」当可协商的强偏好；索力安全始终硬约束。
        self.ratio_objective = True       # 内部固定：启用“比率类”分层目标
        self.objective_mode = "layered"   # 固定：min-max → 字典序 → 2-范数
        self.soft_target2 = True          # 固定：目标2 = 可协商的强偏好（两段罚）
        self.target2_weight = float(target2_weight)
        self.ratio_limits = _normalize_ratio_limits(ratio_limits)   # 目标1（理想值）
        self.ratio_by_limit = False       # 内部保留字段（软模式恒以 ratio_limits 为目标1）
        self.infeasible_objective = "ratio"   # 内部保留字段（软模式下不可行分支不进入）
        # 后备/legacy 常数（元启发式、Pareto 等内部实现保留，但不再可从参数切换）
        self.elastic_relax = 0.05
        self.pareto_points = 15
        self.rho = 100.0
        self.pso_pop = 60
        self.pso_iters = 150
        self.nsga2_pop = 80
        self.nsga2_gen = 120
        self.seed = 0
        self.verbose = verbose

        # 变量维度
        self.N = self.C2.shape[1]

        # 记录已启用的约束组（供 solve 校验对应 target 是否缺失）
        self.include_arch = bool(include_arch)
        self._active = {
            "arch": self.include_arch,
            "tower": self.ImpactMatrix is not None,
            "cable": self.Cable_matrix is not None,
            "stress": (self.cable_stress_matrix is not None
                       or self.C1_stress_ImpactMatrix is not None),
        }

        # 最近一次求解结果
        self.last_T = None
        self.last_info = None
        # 归一化利用率行项（solve 时按当前 blocks 缓存，供候选排序用）
        self._ratio_terms = None
        # 每个物理行一个的归一化偏差项（分层目标的第3层 2-范数用；同源缓存）
        self._ratio_sq_terms = None
        # 本次 solve 实际采用的 R 基础值（None = 未启用列表限值，沿用本次给定的目标）
        self._ratio_limits_used = None
        self._use_ratio_limit = False
        # 不可行时用于择优的 R 行项（仅 infeasible_objective='ratio' 时非空）
        self._inel_terms = {}
        self._inel_sq_terms = {}

        # 索力上下界（与目标无关）
        self._bounds = self._make_bounds()

    # ------------------------------------------------------------------ #
    def _make_bounds(self):
        """构造索力上下界 (N,2)。"""
        N = self.N
        if self.nonneg and self.T_lower is None:
            lo = np.zeros(N)
        elif self.T_lower is not None:
            lo = np.full(N, float(self.T_lower))
        else:
            lo = np.full(N, -1e4)

        if self.T_upper is not None:
            hi = np.full(N, float(self.T_upper))
        else:
            upper = 1e4
            if self.cableForce_dxg_vector is not None:
                m = float(np.max(np.abs(self.cableForce_dxg_vector)))
                if m > 0:
                    upper = max(100.0, 5.0 * m)
            hi = np.full(N, upper)
        return np.stack([lo, hi], axis=1)

    # ------------------------------------------------------------------ #
    def _resolve_ratio_limits(self, ratio_limits=None):
        """解析本次采用的「目标1（理想值）」字典；None = 沿用构造器设定。

        返回 (是否给了目标1, dict|None)。
        """
        lim = self.ratio_limits if ratio_limits is None else _normalize_ratio_limits(ratio_limits)
        return (bool(lim), lim or None)

    # ------------------------------------------------------------------ #
    def _build_blocks(self, target_MainArchRib, target_Kouta, target_cableForce, target_stress,
                      target_cableForce_upper=None, cable_upper_stages=None):
        """按目标组装约束块，并校验已启用组的 target 是否缺失。"""
        if self._active["tower"] and target_Kouta is None:
            raise ValueError("已传入 ImpactMatrix/dxg_vector（扣塔偏位控制），需提供 target_Kouta")
        if self._active["cable"] and target_cableForce is None and target_cableForce_upper is None:
            raise ValueError("已传入 Cable_matrix/cableForce_dxg_vector（索力控制），需提供 "
                             "target_cableForce（下限）或 target_cableForce_upper（上限）")
        if self._active["stress"] and target_stress is None:
            raise ValueError("已传入应力影响矩阵（应力上限控制），需提供 target_stress")

        blocks, _, still = _assemble_constraints(
            self.C1, self.C2, self.dxg_dead, target_MainArchRib,
            self.ImpactMatrix, self.dxg_vector, target_Kouta,
            self.Cable_matrix, self.cableForce_dxg_vector, target_cableForce,
            target_cableForce_upper, cable_upper_stages,
            self.cable_stress_matrix, self.cable_dxg_stress_matrix, target_stress,
            self.C1_stress_ImpactMatrix, self.C2_stress_ImpactMatrix, self.dzg_stress_Matrix,
            weights=self.weights, include_arch=self.include_arch,
            cable_zero_tol=self.cable_zero_tol,
        )
        self._still = still
        return blocks

    # ------------------------------------------------------------------ #
    def solve(
        self,
        target_MainArchRib,
        target_Kouta=None,
        target_cableForce=None,
        target_cableForce_upper=None,
        target_stress=None,
        strategy="auto",
        cable_upper_stages=None,
        ratio_limits=None,
        target2_weight=None,
        objective="balance",
        tension_cap=None,
        force_obj="max_stage",
    ):
        """索力优化求解（**分层 + 两段罚**，或 **地板模式**）。

        objective : 'balance'（默认，原行为：分层两段罚，在四类指标间均衡折中）
                    'floor'  （P1 地板模式：先最小化 max|dz| 求精度地板，
                              再求贴地板的「最省索力」解；此模式下
                              target_MainArchRib 不起作用，可传任意值/0）
        tension_cap : 仅 floor 模式。None = 只约束各阶段实际索力（Z_T 作无应力参考力）；
                      一维数组 (N,) = 额外约束 Z_T <= tension_cap（Z_T 作现场张拉力口径）。
        force_obj : 仅 floor 模式。第 1 层目标：
                    'max_stage'（默认，周银式 min max 逐阶段实际索力）
                    'max_z'（min max Z_T） / 'none'（跳过第 1 层）

        target_cableForce_upper : 索力上限（吨）。标量 = 全部索同界；长度 N3 的向量 =
            逐索上限（「平衡后索力上限 = 该索极限索力 / 索力安全系数」属此类）。
        cable_upper_stages : 上限适用阶段；None=所有施工阶段（含平衡态，默认）。
        ratio_limits : **目标1（理想值）**，只作「两段罚的自由区分界」，不影响 ρ 的分母、
            也不影响第3层 2-范数的权重。dict{category->值} 或长度 4 的
            [线形, 塔偏, 索力, 应力]（cable 项 = 平衡后索力上限）；None = 沿用构造器设定。
            未给时该类别按「理想=0」单段罚。
        target2_weight : 两段罚中「超过目标2 后的额外斜率倍数」；None = 沿用构造器设定。

        目标函数固定为「分层 + 两段罚」：线形/塔偏/应力按两段罚软化（目标1 以内不罚、
        超过目标2 按 target2_weight 倍斜率重罚），索力（下限 + K 上限）始终硬约束；
        求解为 第1层 min-max（不失控）→ 第2层 priority 字典序（靠前项尽可能好）→ 第3层 2-范数。

        strategy（内部保留，一般不用改）：
          'auto'（默认）/ 'convex' / 'elastic' / 'pareto' / 'pso' / 'nsga2'

        返回
        ----
        T : (N,1) 索力向量（吨），形状与原来 `np.array(T.value)` 一致。
            详细求解信息存在 self.last_info。
        """
        if objective not in ("balance", "floor"):
            raise ValueError(f"objective 只能是 'balance' 或 'floor'，收到 {objective!r}")
        if objective == "floor":
            # arch 不进可行域（地板由 t 决定）：用 ±inf 让它没有上下界，
            # 这样 _finish 也不会拿一个虚假的 arch 目标去判可行/不可行。
            target_MainArchRib = float("inf")
        blocks = self._build_blocks(target_MainArchRib, target_Kouta, target_cableForce, target_stress,
                                    target_cableForce_upper, cable_upper_stages)
        N = self.N
        bounds = self._bounds
        verbose = self.verbose
        # 目标函数固定为「分层 + 两段罚」；以下内部字段供 legacy 路径读取
        use_ratio = self.ratio_objective
        mode = self.objective_mode
        self._objective_mode = mode
        # 目标1（理想值）= ratio_limits，**只承担一个角色**：两段罚的自由区分界。
        #   ρ（实际/允许值）与第3层 2-范数的分母一律锚定 目标2 本身，
        #   不随 目标1 变化 —— 否则 目标1 会同时变成“利用率分母”和“最小二乘权重”，
        #   一个参数干三件事、互相冲突（详见 _soft_two_tier_terms 的说明）。
        self._use_ratio_limit, ideal = self._resolve_ratio_limits(ratio_limits)
        self._ratio_limits_used = ideal
        self._ratio_terms = _ratio_row_terms(blocks)
        self._ratio_sq_terms = _dev_row_terms(blocks)
        # 目标2 软化为「可协商的强偏好」（两段罚），越限按 target2_weight 倍斜率重罚
        self._soft_target2 = True
        self._target2_weight = (self.target2_weight if target2_weight is None
                                else float(target2_weight))
        self._soft_ideal = ideal
        # 不可行分支（软模式下不再进入）保留一份行项，供 legacy 路径使用
        self._inel_objective = self.infeasible_objective
        self._inel_terms = _ratio_row_terms(blocks, ideal)
        self._inel_sq_terms = _dev_row_terms(blocks, ideal)

        info = {
            "N": N,
            "n_constraints": len(blocks),
            "targets": {
                "MainArchRib": target_MainArchRib,
                "Kouta": target_Kouta,
                "cableForce": target_cableForce,
                "cableForce_upper": target_cableForce_upper,
                "cable_upper_stages": cable_upper_stages,
                "stress": target_stress,
            },
            "strategy": strategy,
            "method": None,
            "feasible": None,
            "stages": [],
            "violation_penalty": None,
            "violation_sum": None,
            "violation_max": None,
            "norm": None,
            "ratio_objective": use_ratio,   # 本次实际采用的择优思路（可被 solve 参数覆盖）
            "objective_mode": mode,         # 比率类目标的形态：layered（默认）/ min_ratio（旧）
            "soft_target2": bool(self._soft_target2),      # 目标2 是否按「可协商强偏好」软化
            "target2_weight": self._target2_weight,        # 越限后额外斜率倍数（越大越近硬）
            "ratio_by_limit": False,                        # 内部保留字段：ρ 的分母恒为 目标2
            "ratio_limits": self._ratio_limits_used,        # 本次实际采用的 目标1（None=不设自由区）
            "ideal_limits": self._ratio_limits_used,        # 同上（新名，语义明确）
            "infeasible_objective": self._inel_objective,   # 不可行时的解：priority / ratio
            "ratio": None,
            "ratio_by_cat": None,
            "rho_max": None,            # max_c ρ_c（分层目标的第1层指标；越小越好）
            "pareto_front": None,
            "skipped": list(self._still),  # 记录因“索未张拉/不存在”而跳过的约束
        }

        # ---------- floor 模式（P1）：先求地板，再求最省索力 ----------
        if objective == "floor":
            T_f, floor_info, st_f = _solve_floor_lex(
                blocks, N, bounds, lock_relax=1e-4, force_obj=force_obj,
                tension_cap=tension_cap, verbose=verbose)
            info["floor"] = floor_info
            if T_f is None:
                self._finish(info, np.zeros((N, 1)),
                             f"floor_infeasible:{st_f}", blocks)
                info["floor"] = floor_info
                return self.last_T
            self._finish(info, T_f, "floor_lex", blocks)
            info["floor"] = floor_info
            if verbose:
                print(f"[索力优化] floor 模式：地板 eps={floor_info['eps']:.6f} mm, "
                      f"实算 max|dz|={floor_info['achieved']:.6f} mm, "
                      f"gap={floor_info['gap'] * 100:+.4f}%, "
                      f"最省索力指标={floor_info['max_force']:.3f} t")
            return T_f

        if verbose:
            print(f"[索力优化] 变量维度 N={N}, 约束块数={len(blocks)}, 策略={strategy}, "
                  f"cvxpy={'on' if _HAS_CVXPY else 'off'}")

        def _record(stage, method, T, note=""):
            if T is None:
                info["stages"].append({"stage": stage, "method": method, "ok": False, "note": note})
                return False, np.inf
            pen, sraw, mraw = _violation(blocks, T.ravel())
            ok = _is_feasible(mraw, self.tol)
            info["stages"].append({
                "stage": stage, "method": method, "ok": ok,
                "violation_penalty": pen, "violation_max": mraw, "note": note,
            })
            return ok, pen

        # 候选池：跨阶段挑最优。挑选准则见 _best_candidate：
        #   1) 可行优先；2) 按 self.priority 逐类别违约字典序（成拱偏差最小→应力最小→平衡后索力最小→…）；
        #   3) 最后比索力范数。这样不可行时始终“成拱优先、应力次之”，且结果确定。
        candidates = []  # 每项: (T, feasible, penalty, norm, method, mraw, R)

        def _add_candidate(T, method):
            if T is None:
                return False
            pen, _, mraw = _violation(blocks, T.ravel())
            feas = _is_feasible(mraw, self.tol)
            R = self._ratio_of(T)
            candidates.append((T, feas, pen, float(np.linalg.norm(T)), method, mraw, R))
            return feas

        # ---------- 软模式（目标2 为可协商的强偏好）：直接解「两段罚 + 分层」 ----------
        # 线形/塔偏/应力不再硬约束，越目标2 按 target2_weight 倍斜率重罚；索力安全仍硬。
        if self._soft_target2 and use_ratio:
            terms_soft = _soft_two_tier_terms(blocks, self._soft_ideal, self._target2_weight,
                                              verbose=verbose)
            if terms_soft:
                T_s, _rho_s, _rsq_s, st_s = _solve_layered(
                    blocks, N, bounds, terms_soft, self._ratio_sq_terms,
                    priority=self.priority, hard_categories={"cable"}, verbose=verbose)
                if T_s is not None:
                    _record(1, "layered_soft", T_s, f"status={st_s}")
                    self._finish(info, T_s, "layered_soft", blocks)
                    return T_s
                if verbose:
                    print(f"  [软目标2] 分层两段罚未求出 (status={st_s})，回退常规级联")
            elif verbose:
                print("  [软目标2] 无可软化目标，回退常规级联")

        # ---------- 单一策略（非 auto）：直达对应求解器 ----------
        if strategy == "convex":
            T, status = _solve_convex_hard(blocks, N, bounds, verbose)
            ok, _ = _record(1, "convex_hard", T, f"status={status}")
            if T is None or not ok:
                if verbose:
                    print(f"  [convex] 硬约束无可行解 (status={status})，返回零向量")
                T0 = np.zeros((N, 1))
                self._finish(info, T0, "convex_infeasible", blocks)
                return T0
            self._finish(info, T, "convex_hard", blocks)
            return T

        if strategy == "elastic":
            T, _v = _solve_convex_elastic(blocks, N, bounds, self.elastic_relax, verbose)
            _record(2, "convex_elastic", T)
            self._finish(info, T if T is not None else np.zeros((N, 1)), "convex_elastic", blocks)
            return self.last_T

        if strategy == "pareto":
            self._run_pareto(info, blocks, N, bounds, verbose)
            return self.last_T

        if strategy == "pso":
            T, _p = _solve_pso(blocks, N, bounds, self.rho, self.pso_pop, self.pso_iters, self.seed, verbose)
            _record(2, "pso", T)
            self._finish(info, T, "pso", blocks)
            return T

        if strategy == "nsga2":
            self._run_nsga2(info, blocks, N, bounds, verbose)
            return self.last_T

        # ============================================================
        # 以下为 strategy == "auto" 的级联
        # ============================================================

        # ---------------- 阶段一：硬约束凸优化 ----------------
        T, status = _solve_convex_hard(blocks, N, bounds, verbose)
        if T is not None:
            feas = _add_candidate(T, "convex_hard")
            ok, pen = _record(1, "convex_hard", T, f"status={status}")
            if verbose:
                print(f"  [阶段1] 硬约束凸优化 status={status}, 可行={ok}")
            if ok:
                # 思路A：可行集内再解一层 min R（唯一确定、“各项都往里缩”的解）。失败则用硬解。
                # 思路B：不动，直接用硬约束凸优化解（min‖T‖）。
                if use_ratio:
                    if mode == "layered":
                        # 分层：min-max → 字典序 → 2-范数（可行集内，全部约束硬）
                        Tr, _rho, _rsq, st_r = _solve_layered(
                            blocks, N, bounds, self._ratio_terms, self._ratio_sq_terms,
                            priority=self.priority, hard_categories=None, verbose=verbose)
                        method_r = "layered_minmax"
                    else:
                        Tr, _rho, st_r = _solve_min_ratio(blocks, N, bounds, verbose,
                                                          terms=self._ratio_terms)
                        method_r = "min_ratio"
                    _add_candidate(Tr, method_r)
                    _record(1, method_r, Tr, f"status={st_r}")
                best = self._best_candidate(candidates)
                self._finish(info, best[0], best[4], blocks)
                return best[0]
        else:
            _record(1, "convex_hard", None, f"status={status}")
            if verbose:
                print(f"  [阶段1] 硬约束凸优化无解 (status={status})，转入弹性凸优化")

        # ---------------- 阶段二：弹性凸优化（cvxpy） / PSO（降级） ----------------
        if _HAS_CVXPY:
            T2, _v = _solve_convex_elastic(blocks, N, bounds, self.elastic_relax, verbose)
            if T2 is not None:
                feas = _add_candidate(T2, "convex_elastic")
                ok, pen = _record(2, "convex_elastic", T2)
                if verbose:
                    print(f"  [阶段2] 弹性凸优化, 违约惩罚={pen:.4g}{'（可行）' if ok else ''}")
                if ok:
                    self._finish(info, T2, "convex_elastic", blocks)
                    return T2
        else:
            T_pso, _p = _solve_pso(blocks, N, bounds, self.rho, self.pso_pop, self.pso_iters, self.seed, verbose)
            feas = _add_candidate(T_pso, "pso")
            ok, pen = _record(2, "pso", T_pso)
            if verbose:
                print(f"  [阶段2·降级] PSO, 违约惩罚={pen:.4g}{'（可行）' if ok else ''}")
            if ok:
                self._finish(info, T_pso, "pso", blocks)
                return T_pso

        # ---------------- 阶段三：凸 Pareto 前沿（cvxpy） / NSGA-II（降级） ----------------
        # 不可行 + infeasible_objective='ratio'：直接返回「弹性 min R」，即索力安全约束
        # 仍硬、只把线形/塔偏/应力按基础值等权折中的解（“整体最接近基础目标”）。
        if self._inel_terms:
            if mode == "layered":
                # 不可行 · 分层弹性：索力（安全）仍硬，线形/塔偏/应力按分层目标折中 —— 无失控项
                T_ir, _rho_ir, _rsq_ir, st_ir = _solve_layered(
                    blocks, N, bounds, self._inel_terms, self._inel_sq_terms,
                    priority=self.priority, hard_categories={"cable"}, verbose=verbose)
                method_ir = "layered_elastic"
            else:
                T_ir, _rho_ir, st_ir = _solve_min_ratio_elastic(
                    blocks, N, bounds, terms=self._inel_terms, verbose=verbose)
                method_ir = "min_ratio_elastic"
            if T_ir is not None:
                _record(3, method_ir, T_ir, f"status={st_ir}")
                self._finish(info, T_ir, method_ir, blocks)
                return T_ir
            if verbose:
                print(f"  [阶段3] 弹性目标未求出 (status={st_ir})，转 priority 字典序")

        if _HAS_CVXPY:
            self._run_pareto(info, blocks, N, bounds, verbose, candidates=candidates)
            return self.last_T
        else:
            self._run_nsga2(info, blocks, N, bounds, verbose, candidates=candidates)
            return self.last_T

    # ------------------------------------------------------------------ #
    def _run_pareto(self, info, blocks, N, bounds, verbose, candidates=None):
        """阶段三：字典序凸优化选出“前沿中的最优解”（成拱/应力/索力尽可能小、确定性），
        同时扫描并记录整条凸 Pareto 前沿供查看，最后与已有候选统一比较后落定。"""
        pool = list(candidates) if candidates else []

        # (1) 字典序抢占式最优解 —— 这是不可行时返回的主解：几何优先、唯一、确定
        T_lex, order = _solve_convex_lexicographic(
            blocks, N, bounds, self.priority, self.elastic_relax, verbose)
        if T_lex is not None:
            pen_l, _, mraw_l = _violation(blocks, T_lex.ravel())
            pool.append((T_lex, _is_feasible(mraw_l, self.tol), pen_l,
                         float(np.linalg.norm(T_lex)), "pareto_lexicographic", mraw_l,
                         self._ratio_of(T_lex)))

        # (2) 扫描整条前沿（供报告/查看），并把膝盖点也纳入候选池
        res = _pareto_convex(blocks, N, bounds, self.pareto_points, verbose)
        knee = None
        if res is not None:
            pts = res["points"]
            knee = res["knee"]
            T_knee = pts[knee]["T"]
            info["pareto_front"] = {
                "penalty": [p["penalty"] for p in pts],
                "norm": [p["norm"] for p in pts],
                "knee": knee,
            }
            pen_k, _, mraw_k = _violation(blocks, T_knee.ravel())
            pool.append((T_knee, _is_feasible(mraw_k, self.tol), pen_k,
                         float(np.linalg.norm(T_knee)), "pareto_knee", mraw_k,
                         self._ratio_of(T_knee)))

        if not pool:
            self._finish_from_candidates(info, candidates, blocks, N, fallback="pareto_empty")
            return

        best = self._best_candidate(pool)
        T_best, feas, pen, norm, method, mraw_b = best[:6]
        info["stages"].append({
            "stage": 3, "method": "pareto_lexicographic", "ok": feas,
            "violation_penalty": pen, "violation_max": mraw_b,
            "note": f"字典序优先级={self.priority}, 膝盖 idx={knee}, 最终采用={method}",
        })
        if verbose:
            print(f"  [阶段3] 字典序最优（优先级={self.priority}）, 最终采用={method}, "
                  f"违约惩罚={pen:.4g}, 可行={feas}")
            if order:
                print(f"          逐层最小违约: {order}")
        self._finish(info, T_best, method, blocks)

    # ------------------------------------------------------------------ #
    def _run_nsga2(self, info, blocks, N, bounds, verbose, candidates=None):
        """降级路径：NSGA-II 多目标 + 前沿选点。"""
        obj_fn = lambda X: _multi_objectives(blocks, X)[0]
        X, F = _nsga2(obj_fn, bounds, self.nsga2_pop, self.nsga2_gen, self.seed, verbose)
        fronts, _rank = _fast_non_dominated_sort(F)
        front1 = fronts[0]
        T_par, _F_par = _select_pareto_solution(blocks, X[front1], F[front1], self.tol, verbose)

        pool = list(candidates) if candidates else []
        pen_p, _, mraw_p = _violation(blocks, T_par.ravel())
        pool.append((T_par, _is_feasible(mraw_p, self.tol), pen_p,
                     float(np.linalg.norm(T_par)), "nsga2_pareto", mraw_p,
                     self._ratio_of(T_par)))

        best = self._best_candidate(pool)
        T_best, feas, pen, norm, method, mraw_b = best[:6]
        info["pareto_front"] = {"X": X[front1], "F": F[front1]}
        info["stages"].append({
            "stage": 3, "method": "nsga2_pareto", "ok": feas,
            "violation_penalty": pen, "note": f"前沿个体={len(front1)}, 最终采用={method}",
        })
        if verbose:
            print(f"  [阶段3·降级] NSGA-II 前沿个体={len(front1)}, 最终采用={method}, 违约惩罚={pen:.4g}")
        self._finish(info, T_best, method, blocks)

    # ------------------------------------------------------------------ #
    def _ratio_of(self, T):
        """解 T 的归一化利用率之和 R（无行项时返回 0.0）。

        行项优先取「可行时择优」那份；思路B 下它为空，但若 infeasible_objective='ratio'
        则退回不可行用的那份（两份基础值口径相同，只是用途不同）。
        """
        terms = self._ratio_terms or self._inel_terms
        if T is None or not terms:
            return 0.0
        R, _ = _ratio_value(None, T, terms=terms)
        return R

    # ------------------------------------------------------------------ #
    def _layered_sort_key(self, T):
        """分层模式下可行候选的排序键：(max_c ρ_c, priority 字典序, 归一化残差², ‖T‖)。

        各项先按 1e-4 量化（远大于求解器噪声、远小于真实差异），避免浮点噪声决定胜负；
        与 `_best_candidate` 里“违约按容差取整再比”的思路一致。
        """
        terms = self._ratio_terms
        if T is None or not terms:
            return ()
        T = np.asarray(T, dtype=float).ravel()
        _, rho = _ratio_value(None, T, terms=terms)
        order = [c for c in self.priority if c in rho]
        order += [c for c in rho if c not in order]
        qt = 1e-4
        rho_max_q = int(round(max(rho.values()) / qt)) if rho else 0
        lex = tuple(int(round(rho[c] / qt)) for c in order)
        rsq = _dev_resid_sq(self._ratio_sq_terms, T) if self._ratio_sq_terms else 0.0
        return (rho_max_q, lex, rsq, float(np.linalg.norm(T)))

    # ------------------------------------------------------------------ #
    def _best_candidate(self, pool):
        """从候选池挑最优（确定性）：
          1) 可行(0)优先于不可行(1)；
          2) 可行者之间比 R = Σ「最不利实际值/基础值」—— 唯一确定地取“各项都尽量往里缩”的解；
          3) 不可行者之间：
             · infeasible_objective='ratio'  → 比 R（整体最接近基础目标，无失控项）；
             · infeasible_objective='priority'（默认）→ 按 self.priority 逐类别“最大违约”排
               字典序 —— 先保证成拱偏差最小、再应力最小、再平衡后索力最小、然后扣塔偏位；
               每类违约按该类容差取整后再比（容差内视为并列，见下方 key 的注释）；
          4) 最后比较索力范数（越小越好）。
        """
        cats = list(self.priority)
        # 补齐 priority 未列出的类别，保证键完整、可比
        seen = set(cats)
        for c in pool[0][5]:
            if c not in seen:
                cats.append(c); seen.add(c)

        def key(c):
            mraw = c[5]
            feas = c[1]
            # 各类违约先按该类别物理容差取整，再比字典序：可行性判定也是以容差为尺度
            # （_is_feasible: max 违约 <= tol 即算满足），故小于容差的差异都应视为“并列”。
            # 否则 1e-10 级求解器噪声会盖过真实差异 —— 曾出现成拱违约 1.8e-12 与 7.5e-10 mm
            # （都远小于 0.01mm 容差、实为并列）决定了胜负，从而丢弃了扣塔偏位 0.00mm 的解、
            # 选用了扣塔偏位 6.98mm 的解。
            viol_vec = tuple(
                np.floor(mraw.get(cat, 0.0) / max(self.tol.get(cat, 1e-6), 1e-12))
                for cat in cats)
            if feas:
                # 可行者之间：分层模式比「分层键」(max利用率→字典序→残差→范数)；
                # 旧模式比 R（等权求和）；思路B 比范数。
                if self._ratio_terms and getattr(self, "_objective_mode", "min_ratio") == "layered":
                    return (0, self._layered_sort_key(c[0]), c[3])
                return (0, (), (c[6] if self._ratio_terms else 0.0), c[3])
            # 不可行者之间：按 priority 字典序牺牲（原准则）。
            # 注意不能拿 R 来比不可行候选：R 只管上限侧（索力下限不参与），
            # 于是“把索力压成负数”看起来反而更优、却违反工程底线。
            # 「整体最接近基础目标」由 _solve_min_ratio_elastic 单独求解后直接返回。
            return (1, viol_vec, 0.0, c[3])

        return min(pool, key=key)

    def _finish_from_candidates(self, info, candidates, blocks, N, fallback):
        if candidates:
            best = self._best_candidate(candidates)
            self._finish(info, best[0], best[4], blocks)
        else:
            T0 = np.zeros((N, 1))
            self._finish(info, T0, fallback, blocks)

    # ------------------------------------------------------------------ #
    def _finish(self, info, T, method, blocks):
        """记录并写入最终结果。"""
        info["method"] = method
        info["T"] = T
        if T is not None:
            pen, sraw, mraw = _violation(blocks, T.ravel())
            info["violation_penalty"] = pen
            info["violation_sum"] = sraw
            info["violation_max"] = mraw
            info["feasible"] = _is_feasible(mraw, self.tol)
            info["norm"] = float(np.linalg.norm(T))
            # 直接给出各控制目标的「实际控制值 vs 目标」，比抽象违约更直观
            info["achieved"] = _achieved_values(blocks, T.ravel())
            # 归一化利用率之和 R：思路A 是择优目标；思路B 只作对比报告（不影响选解）
            # 分母口径与本次求解一致（列表限值 / 本次目标）
            terms = self._ratio_terms or _ratio_row_terms(blocks)
            if terms:
                R, rho = _ratio_value(None, T.ravel(), terms=terms)
                info["ratio"] = R
                info["ratio_by_cat"] = rho
                info["rho_max"] = max(rho.values()) if rho else None
            else:
                info["ratio"] = None
                info["ratio_by_cat"] = None
                info["rho_max"] = None
        else:
            info["violation_penalty"] = None
            info["violation_sum"] = None
            info["violation_max"] = None
            info["feasible"] = None
            info["norm"] = None
            info["achieved"] = None
            info["ratio"] = None
            info["ratio_by_cat"] = None

        self.last_T = T
        self.last_info = info

        if self.verbose:
            print(f"[索力优化] 采用方法={method}, 可行={info['feasible']}, "
                  f"||T||={info['norm']}, 逐类别最大违约={self._fmt(info['violation_max'])}")
            if info.get("soft_target2"):
                obj = (f"分层·软目标2（目标2=可协商强偏好：未超即≤1、越限按 "
                       f"{getattr(self, '_target2_weight', 20.0):g}× 斜率重罚；索力安全仍硬约束）")
            elif info.get("feasible"):
                if info.get("ratio_objective"):
                    obj = ("分层最优（min-max → 字典序 → 2-范数）"
                           if info.get("objective_mode") == "layered"
                           else "min R（思路A·归一化利用率之和最小）")
                else:
                    obj = "min‖T‖（思路B）"
            elif info.get("infeasible_objective") == "ratio":
                obj = ("不可行 → 分层弹性（索力硬约束，其余 min-max 折中，无失控项）"
                       if info.get("objective_mode") == "layered"
                       else "不可行 → min R·弹性（整体最接近基础目标，非字典序牺牲）")
            else:
                obj = "不可行 → priority 字典序牺牲（R 不参与）"
            print(f"          择优目标={obj}")
            if info.get("ratio") is not None:
                print("          R 基础值=本次给定目标2（允许值）")
                print(f"          归一化利用率 R={info['ratio']:.4f} "
                      f"(各项 实际值/允许值 之和, 越小越好) 分项={self._fmt(info['ratio_by_cat'])}")
                if info.get("rho_max") is not None:
                    print(f"          最大利用率 max_c(实际值/允许值)={info['rho_max']:.4f} "
                          f"(各类里最贴近允许值的那一项；越小越均衡)")
                if info.get("ideal_limits"):
                    print(f"          目标1（两段罚自由区分界，越小越难满足）"
                          f"={self._fmt(info['ideal_limits'])}")
            if info["achieved"]:
                print(f"          实际控制值: {self._fmt_achieved(info['achieved'])}")

    @staticmethod
    def _fmt(d):
        if not d:
            return d
        return {k: round(v, 5) for k, v in d.items()}

    # ------------------------------------------------------------------ #
    @staticmethod
    def _fmt_achieved(av):
        """把逐类别「实际控制值 vs 目标」格式化成易懂字符串。"""
        if not av:
            return {}
        out = {}
        for cat, r in av.items():
            t = r['target']
            u = f" 利用率={r['util']:.4f}" if np.isfinite(r.get('util', np.nan)) else ""
            if r['side'] == '+-':
                out[cat] = (f"|实际|={abs(r['value']):.4f} 目标≤{abs(r['target'][0]):.4f}"
                            f" 违约={r['violation']:.4f}{u}")
            elif r['side'] == 'min':
                out[cat] = (f"实际={r['value']:.4f} 目标≥{t:.4f}"
                            f" 违约={r['violation']:.4f}{u}")
            else:  # 'max'
                out[cat] = (f"实际={r['value']:.4f} 目标≤{t:.4f}"
                            f" 违约={r['violation']:.4f}{u}")
        return out

    # ------------------------------------------------------------------ #
    def verify(self, T, target_MainArchRib, target_Kouta=None,
               target_cableForce=None, target_stress=None, do_print=True,
               target_cableForce_upper=None, cable_upper_stages=None,
               ratio_limits=None):
        """核算任一 T 相对给定目标的：实际控制值、违约、可行性，返回 dict。

        会同时报告每类「实际控制值 vs 目标」（最不利的那一行），比只看违约更直观。
        ratio_limits : 目标1（理想值），None = 用构造器设定；给定时 R 与 rho 以它为分母。
        """
        blocks = self._build_blocks(target_MainArchRib, target_Kouta, target_cableForce, target_stress,
                                    target_cableForce_upper, cable_upper_stages)
        T = np.asarray(T, dtype=float).reshape(-1, 1)
        pen, sraw, mraw = _violation(blocks, T.ravel())
        feas = _is_feasible(mraw, self.tol)
        av = _achieved_values(blocks, T.ravel())
        use_lim, lim = self._resolve_ratio_limits(ratio_limits)
        # ρ（实际/允许值）的分母恒为 目标2 本身，不随 目标1 变化
        R, rho = _ratio_value(blocks, T.ravel(), terms=_ratio_row_terms(blocks))
        report = {
            "feasible": feas,
            "violation_penalty": pen,
            "violation_max": mraw,
            "violation_sum": sraw,
            "achieved": av,
            "norm": float(np.linalg.norm(T)),
            "ratio": R,
            "ratio_by_cat": rho,
            "rho_max": (max(rho.values()) if rho else None),
            "ratio_by_limit": False,
            "ratio_limits": lim,
            "ideal_limits": lim,
        }
        if do_print:
            print(f"[核算] 可行={feas}, ||T||={report['norm']:.4f}, R={R:.4f} "
                  f"(R 基础值=本次给定目标2·允许值)")
            print(f"       实际控制值(最不利行):")
            for cat, line in self._fmt_achieved(av).items():
                print(f"         {cat:8s} {line}")
            print(f"       归一化利用率(实际值/允许值): {self._fmt(rho)}")
            if rho:
                print(f"       最大利用率 max_c(实际值/允许值): {max(rho.values()):.4f}")
            if lim:
                print(f"       目标1(两段罚自由区分界)={self._fmt(lim)}")
            print(f"       逐类别最大违约={self._fmt(mraw)}")
            print(f"       容差={self.tol}")
        return report

    # ------------------------------------------------------------------ #
    def __call__(self, target_MainArchRib, target_Kouta=None, target_cableForce=None,
                 target_stress=None, strategy="auto", target_cableForce_upper=None,
                 cable_upper_stages=None, ratio_limits=None, target2_weight=None):
        """让实例可直接调用：opt(target_MainArchRib, ...) 等价于 opt.solve(...)。"""
        return self.solve(target_MainArchRib, target_Kouta, target_cableForce,
                          target_cableForce_upper, target_stress, strategy, cable_upper_stages,
                          ratio_limits, target2_weight)


# ==============================================================================
# 自测（python cable_force_optimizer.py 可直接运行）
# ==============================================================================


def _demo():
    rng = np.random.default_rng(0)

    N = 8
    n_arch = 12
    C2 = rng.normal(0, 1, (10, N))          # 索力 -> 嵌补段位移
    C1 = rng.normal(0, 0.5, (n_arch, 10))   # 嵌补段 -> 拱竖向位移

    # 情形 1（可行）：令自重响应恰好抵消一个正索力解 → 凸优化应直接解出。
    T_true = 10.0 + rng.random((N, 1)) * 5.0
    dxg_dead_feasible = -(C2 @ T_true)

    # 情形 2（不可行）：自重响应大且目标极苛刻 → 凸优化无解，走全凸级联。
    dxg_dead_hard = rng.normal(0, 3, (10, 1))

    opt = CableForceOptimizer(C1, C2, dxg_dead_feasible)

    print("=" * 70)
    print("演示 1：线形目标宽松（可达 |线形|≈0，罚≈0）")
    T1 = opt.solve(target_MainArchRib=10.0)
    print("  -> 方法:", opt.last_info["method"], "| 可行:", opt.last_info["feasible"],
          "| ||T|| =", round(float(np.linalg.norm(T1)), 4), "| 形状:", T1.shape)

    print()
    print("=" * 70)
    print("演示 2：线形目标苛刻（可达下限 2.36mm > 目标2=0.5mm；两段罚 → min-max 均衡）")
    opt2 = CableForceOptimizer(C1, C2, dxg_dead_hard)
    T2 = opt2.solve(target_MainArchRib=0.5)
    print("  -> 方法:", opt2.last_info["method"], "| 可行:", opt2.last_info["feasible"],
          "| ||T|| =", round(float(np.linalg.norm(T2)), 4))
    print("  -> 逐类别最大违约:", opt2._fmt(opt2.last_info["violation_max"]))
    if opt2.last_info.get("pareto_front"):
        pf = opt2.last_info["pareto_front"]
        print("  -> Pareto 前沿(违约,范数)对数:", len(pf.get("norm", [])), "| 膝盖 idx:", pf.get("knee"))

    print()
    print("=" * 70)
    print("演示 3：verify() 手工核算 T2")
    opt2.verify(T2, target_MainArchRib=0.5)

    # ---- 索力上限（逐索）：tU_j = 索 j 极限索力 / 索力安全系数 ----
    Cable_matrix = np.zeros((1, N, N))      # 单阶段（平衡态）
    Cable_matrix[0] = np.eye(N)             # 该阶段索力 = T 本身
    dxg_c = np.zeros((1, N))
    U = np.full(N, 6.0); U[0] = 3.0         # 逐索上限（各不相同）

    print()
    print("=" * 70)
    print("演示 4：索力上限（逐索）—— 可行，T 被压在 [下限, 逐索上限] 内")
    opt4 = CableForceOptimizer(C1, C2, dxg_dead_feasible,
                               Cable_matrix=Cable_matrix, cableForce_dxg_vector=dxg_c,
                               include_arch=False)
    T4 = opt4.solve(target_MainArchRib=10.0, target_cableForce=2.0,
                    target_cableForce_upper=U)
    print("  -> T =", np.round(T4.ravel(), 4), "| 逐索上限 =", U,
          "| 可行 =", opt4.last_info["feasible"])

    print()
    print("=" * 70)
    print("演示 5：下限(5) 与 上限(索1=3) 互斥 → 弹性凸给出最接近解、判为不可行")
    T5 = opt4.solve(target_MainArchRib=10.0, target_cableForce=5.0,
                    target_cableForce_upper=U)
    print("  -> T =", np.round(T5.ravel(), 4), "| 可行 =", opt4.last_info["feasible"],
          "| 逐类别最大违约 =", opt4._fmt(opt4.last_info["violation_max"]))

    print()
    print("=" * 70)
    print("演示 6：分层最优（min-max → priority 字典序 → 2-范数）")
    print("  线形<=100（目标2），另给理想值 30（目标1）；索力下限2t / 逐索上限 U。")
    print("  第1层 min-max 把『利用率最大的那一类』压到最小 ⇒ 两类尽量均衡、不牺牲。")
    o6 = CableForceOptimizer(C1, C2, dxg_dead_feasible,
                             Cable_matrix=Cable_matrix, cableForce_dxg_vector=dxg_c,
                             ratio_limits=[30.0, None, None, None], verbose=False)
    T6 = o6.solve(target_MainArchRib=100.0, target_cableForce=2.0, target_cableForce_upper=U)
    i6 = o6.last_info
    print(f"  方法={i6['method']} ||T||={np.linalg.norm(T6):.3f}"
          f" | 分项ρ(实际/理想)={o6._fmt(i6['ratio_by_cat'])} | max ρ={i6['rho_max']:.4f}")

    print()
    print("=" * 70)
    print("演示 7：目标1（理想值）造出「不罚区」—— 给 ratio_limits 的效果")
    print("  线形<=100（目标2）；给理想值 30 时 |线形|<=30 完全不罚（自由区）。")
    print("  对比 无理想值（=0，全程受罚） vs 理想值=30（前 30mm 免罚）看解怎么变。")
    kw7 = dict(target_MainArchRib=100.0, target_cableForce=2.0, target_cableForce_upper=U)
    for tag, rl in (("无理想值(=0)", None), ("理想值=30", [30.0, None, None, None])):
        o7 = CableForceOptimizer(C1, C2, dxg_dead_feasible,
                                 Cable_matrix=Cable_matrix, cableForce_dxg_vector=dxg_c,
                                 ratio_limits=rl, verbose=False)
        T7 = o7.solve(**kw7)
        i7 = o7.last_info
        print(f"  {tag:14s}: ||T||={np.linalg.norm(T7):7.3f}"
              f" | 分项ρ={o7._fmt(i7['ratio_by_cat'])} | max ρ={i7['rho_max']:.4f}")

    print()
    print("=" * 70)
    print("演示 8：两段罚曲线自检（ideal=4, 目标2=10, W=5 → 期望 0 / 0.333 / 1 / 2.0）")
    print("  越限段斜率锚定 目标2：罚 = 1 + W·(|值|−目标2)/目标2，与 ideal 无关")
    _blk = LinearConstraint(np.array([[1.0]]), np.array([0.0]), -10.0, 10.0, category="arch")
    _tt = _soft_two_tier_terms([_blk], {"arch": 4.0}, 5.0)
    for x in (3.0, 6.0, 10.0, 12.0):
        _r, _rho = _ratio_value(None, np.array([x]), terms=_tt)
        print(f"  |值|={abs(x):5.1f} → 罚={_rho['arch']:.4f}")
    print("  同一 目标2=10、只改 ideal —— 越限段罚值应完全不变（说明 目标1 不控制目标2 的硬度）:")
    for _a in (2.0, 4.0, 8.0):
        _t = _soft_two_tier_terms([_blk], {"arch": _a}, 5.0)
        _row = "  ".join(f"|值|={v:4.1f}→{_ratio_value(None, np.array([v]), terms=_t)[1]['arch']:.4f}"
                         for v in (6.0, 10.0, 12.0))
        print(f"    ideal={_a:4.1f}: {_row}")


if __name__ == "__main__":
    _demo()
