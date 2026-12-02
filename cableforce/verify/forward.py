# -*- coding: utf-8 -*-
"""独立闭环检验：正装位移 vs 线性式 ``A·T + b``。

这是**外部一致性**检验——用正装（或实测）得到的 18 点 dz 与线性叠加式对比，
而不是 ``C1@(C2@T)+C1@dg`` 那种恒等式自检。
"""

from __future__ import annotations

import numpy as np


def forward_check(dz_forward, Z_T, spec):
    """正装 dz 与线性式 ``A·T + b`` 的闭环对比。

    参数
    ----
    dz_forward : (k,) 正装（或实测）得到的成拱误差
    Z_T        : 索力向量
    spec       : 至少含 C1 / C2 / dxg_dead（与 dz_forward 同口径）

    返回 dict
    --------
    max_abs_err : max|dz_forward - (A·T + b)|          ← 闭环误差（真正要看这个）
    rel_err     : 上述差的相对范数
    identity    : max|W·dz_forward|，W 为 C1 左零空间（模型恒等式残差）
    eta         : ‖W·dz_forward‖ / ‖dz_forward‖（可证伪指标，阈值 0.3）
    k / rank_C1 : 控制点数与 C1 的秩
    """
    C1 = np.asarray(spec["C1"], dtype=float)
    C2 = np.asarray(spec["C2"], dtype=float)
    dxg = np.asarray(spec["dxg_dead"], dtype=float)

    b = np.ravel(C1 @ dxg)
    pred = C1 @ C2 @ np.asarray(Z_T, dtype=float).ravel() + b
    dz = np.ravel(np.asarray(dz_forward, dtype=float))
    if dz.size != pred.size:
        raise ValueError(f"dz_forward 长度 {dz.size} 与 A·T+b 长度 {pred.size} 不一致")

    r = dz - pred
    U, s, _ = np.linalg.svd(C1, full_matrices=True)
    rk = int(np.sum(s > s.max() * max(C1.shape) * np.finfo(float).eps))
    W = U[:, rk:].T
    nd = max(float(np.linalg.norm(dz)), 1e-12)
    return {
        "max_abs_err": float(np.abs(r).max()),
        "rel_err": float(np.linalg.norm(r) / nd),
        "identity": float(np.abs(W @ dz).max()),
        "eta": float(np.linalg.norm(W @ dz) / nd),
        "k": int(dz.size),
        "rank_C1": rk,
    }
