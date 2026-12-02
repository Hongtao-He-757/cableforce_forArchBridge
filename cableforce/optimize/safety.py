# -*- coding: utf-8 -*-
"""索力安全系数与上限校核。

平衡后索力上限 ``U_j = 极限索力_j / K``，其中极限索力 ``= fpk_j · A_j``
（A 取截面表、fpk 按索材给定），再除 9806.65 换算为吨，与建模/优化
全程的索力口径一致。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import CABLE_FPK, CABLE_SAFETY_FACTOR, TON_TO_N

# ============================================================================
# 索力安全系数 K = 极限索力 / 实际平衡索力
#   ⇒ 平衡后索力上限 U_j = 索 j 的极限索力 / K = (fpk_j · A_j) / K
# 极限索力按「当前拉索截面 + 材料」定：A 取自截面表、fpk 取自材料名，
# 单位 A[mm²]×fpk[MPa]=N，再除 9806.65 换成「吨」，与建模/优化全程索力口径一致。
# ============================================================================

# 材料名 → 极限抗拉强度 fpk(MPa)。材料表只有 E/泊松比/容重，没有强度，故此处按索材给定。


def CableForceSafetyLimit(loader, MainTower='左塔', safety_factor=CABLE_SAFETY_FACTOR,
                          fpk=None, fpk_map=None, ton_to_N=TON_TO_N, verbose=True):
    """算各拉索的「极限索力」与「平衡后索力上限」（吨）。

        极限索力   T_ult_j = fpk_j · A_j / ton_to_N
        索力上限   U_j     = T_ult_j / K            （K = 索力安全系数）

    loader        : ModelDataLoader（用其 ControlCableEle_data / element_data / addMat / addSec）
    MainTower     : '左塔' / '右塔'
    safety_factor : 索力安全系数 K；None 或 0 表示不设上限（U_j = inf）
    fpk           : 标量，强制所有索用同一 fpk(MPa)；None 则按 fpk_map 按材料名查
    fpk_map       : {材料名: fpk(MPa)}，缺省用 CABLE_FPK

    返回 dict（数组均按「控制拉索对编号」1..N 升序 → 与 Z_T 下标「编号-1」对齐）：
        T_ult / T_upper / A / fpk / eleTag / table（明细 DataFrame）/ safety_factor
    """
    cableTab = loader.ControlCableEle_data
    if cableTab is None or len(cableTab) == 0:
        raise ValueError('loader.ControlCableEle_data 为空，取不到拉索表')
    pos_col = cableTab.columns[3]                      # 「位置2」：左塔 / 右塔
    towers = list(dict.fromkeys(cableTab[pos_col]))
    if MainTower not in towers:
        raise ValueError('拉索表中无「{}」这一位置，可选：{}'.format(MainTower, towers))

    eleTab = loader.element_data                       # 列：单元编号 / 材料 / 截面 / …
    ele2mat = {int(r[0]): int(r[1]) for r in eleTab.iloc[:, :3].itertuples(index=False)}
    ele2sec = {int(r[0]): int(r[2]) for r in eleTab.iloc[:, :3].itertuples(index=False)}

    fpk_map = dict(CABLE_FPK) if fpk_map is None else dict(fpk_map)
    rows = []
    for r in cableTab[cableTab[pos_col] == MainTower].itertuples(index=False):
        eleTags = [int(v) for v in r[1:3] if pd.notna(v)]      # 该索的单元（一般 2 个）
        A_list, f_list, mat_list, sec_list = [], [], [], []
        for ele in eleTags:
            matName = loader.addMat.materials['mat_{}'.format(ele2mat[ele])].name
            secTag = ele2sec[ele]
            A_list.append(float(loader.addSec.sections['sec_{}'.format(secTag)].get_A()))
            f = float(fpk) if fpk is not None else fpk_map.get(matName, np.nan)
            if not np.isfinite(f):
                raise ValueError(
                    '材料「{}」未给极限抗拉强度 fpk，请在 fpk_map 里补上（如 {{"{}": 1860.0}}），'
                    '或直接传 fpk=…'.format(matName, matName))
            f_list.append(f)
            mat_list.append(matName)
            sec_list.append(secTag)
        A, f = min(A_list), min(f_list)
        if max(A_list) - A > 1e-6 and verbose:
            print('  提示：{} 编号 {} 的各单元截面不等 {}，取下限 {}'.format(
                MainTower, int(r[0]), A_list, A))
        rows.append({
            '控制拉索对编号': int(r[0]),
            '单元': eleTags[0],
            '材料': '/'.join(dict.fromkeys(mat_list)),
            '截面': '/'.join('sec_{}'.format(s) for s in dict.fromkeys(sec_list)),
            'A(mm2)': A,
            'fpk(MPa)': f,
            '极限索力(吨)': f * A / ton_to_N,
        })

    df = pd.DataFrame(rows).sort_values('控制拉索对编号').reset_index(drop=True)
    if not np.array_equal(df['控制拉索对编号'].to_numpy(), np.arange(1, len(df) + 1)):
        raise ValueError('拉索编号不是 1..N 连续整数，与 Z_T 下标（编号-1）的对应关系不成立：'
                         + str(df['控制拉索对编号'].to_numpy()))

    K = None if safety_factor in (None, 0) else float(safety_factor)
    df['上限(吨)'] = df['极限索力(吨)'] / K if K else np.inf

    info = {'MainTower': MainTower, 'safety_factor': K, 'table': df,
            'T_ult': df['极限索力(吨)'].to_numpy(), 'T_upper': df['上限(吨)'].to_numpy(),
            'A': df['A(mm2)'].to_numpy(), 'fpk': df['fpk(MPa)'].to_numpy(),
            'eleTag': df['单元'].to_numpy()}
    if verbose:
        if K:
            print('[{}] 拉索 {} 根 | 索力安全系数 K={} | 极限索力 {:.2f}~{:.2f} 吨 | '
                  '平衡后索力上限 {:.2f}~{:.2f} 吨（最严：编号 {}）'.format(
                      MainTower, len(df), K, info['T_ult'].min(), info['T_ult'].max(),
                      info['T_upper'].min(), info['T_upper'].max(),
                      int(df['上限(吨)'].idxmin()) + 1))
        else:
            print('[{}] 拉索 {} 根 | K=None（不设上限）| 极限索力 {:.2f}~{:.2f} 吨'.format(
                MainTower, len(df), info['T_ult'].min(), info['T_ult'].max()))
    return info


def CableForceSafetyCheck(loader, T, MainTower='左塔', safety_factor=CABLE_SAFETY_FACTOR,
                          fpk=None, Cable_matrix=None, cableForce_dxg_vector=None,
                          stage=0, top=8, ton_to_N=TON_TO_N):
    """核算给定索力向量 T 下各索的「实际平衡后索力」与「实际安全系数」。

        实际平衡后索力 T_bal_j = Cable_matrix[stage] · T + cableForce_dxg_vector[stage]
                                （stage=0 即倒拆阶段 0 = 平衡/成桥态）
        实际安全系数   K_j     = 极限索力_j / T_bal_j      （K_j < 目标 K 即超上限）

    不传影响矩阵时退回用 T 本身作平衡后索力（口径与索力表「索力(吨)」一致）。
    返回按实际安全系数升序（最不利在前）的 DataFrame，并打印最不利的 top 根索。
    """
    info = CableForceSafetyLimit(loader, MainTower, safety_factor=safety_factor,
                                 fpk=fpk, ton_to_N=ton_to_N, verbose=False)
    df = info['table'].copy()
    T = np.asarray(T, dtype=float).reshape(-1)
    if T.size != len(df):
        raise ValueError('T 长度 {} 与 {} 的拉索数 {} 不一致'.format(T.size, MainTower, len(df)))

    if Cable_matrix is not None:
        T_bal = np.asarray(Cable_matrix, dtype=float)[stage] @ T \
            + np.ravel(np.asarray(cableForce_dxg_vector, dtype=float)[stage])
        src = '倒拆阶段{}（0=平衡/成桥态）'.format(stage)
    else:
        T_bal, src = T.copy(), 'T 本身（未传影响矩阵，近似口径）'

    df['张拉索力Z_T(吨)'] = T
    df['平衡后索力(吨)'] = T_bal
    df['实际安全系数'] = np.where(np.abs(T_bal) > 1e-9, df['极限索力(吨)'] / T_bal, np.inf)
    df['超上限'] = T_bal > df['上限(吨)'] + 1e-9
    df = df.sort_values('实际安全系数').reset_index(drop=True)

    print('[{}] 索力安全系数核算（平衡后索力取自 {}，目标 K={}）'.format(
        MainTower, src, info['safety_factor']))
    print('  实际 K 范围 {:.3f} ~ {:.3f} | 超上限 {} 根 / {} 根'.format(
        df['实际安全系数'].min(), df['实际安全系数'].max(),
        int(df['超上限'].sum()), len(df)))
    cols = ['控制拉索对编号', '材料', '截面', 'A(mm2)', '极限索力(吨)',
            '张拉索力Z_T(吨)', '平衡后索力(吨)', '实际安全系数', '上限(吨)', '超上限']
    print(df[cols].head(top).to_string(index=False, float_format=lambda v: '{:.3f}'.format(v)))
    return df
