# -*- coding: utf-8 -*-
"""索力表生成器：把索力向量 Z_T 整理成「一索一行」的 4 列索力表。

输出列
------
   索单元号 | 扣索位置 | 索力(吨) | 正装施工阶段

- 「扣索位置」取自源表「成拱线型控制要素」的「扣索位置」列，
  扣1 → 扣索1、背1 → 背索1。
- 「正装施工阶段」由「大悬臂逆向移除」表推得：先按其「目标单元」串展开成单元号，
  再找该索所处的「拆除阶段」，逆序换算成正装施工阶段。

单位制：索力以「吨」为口径（1 吨力 = 9806.65 N，与 __cableEpsInit / __cableForceTon 一致）。
"""

import numpy as np
import pandas as pd

_FACTOR = {'吨': 1.0, 'kN': 9.80665, 'N': 9806.65}


class CableForceTable:
    """索力表生成器：Z_T →「索单元号 | 扣索位置 | 索力 | 正装施工阶段」。

    用法
    ----
    >>> cft = CableForceTable(loader.ControlCableEle_KouBeiSuo_data, loader.DetachData)
    >>> df = cft.build(Z_T)                          # 4 列 DataFrame
    >>> cft.to_excel(Z_T, 'Z_T_table.xlsx')    # 直接写盘
    >>> cft.summary(Z_T)                             # 看统计
    >>> cft.build(Z_T, unit='kN')                    # 换单位
    """

    # 表中没出现过的索 = 从未被拆除，一直留在最初那个施工节段里 → 阶段1
    STAGE_INITIAL = '阶段1'

    def __init__(self, cableData, DetachData=None, unit='吨'):
        """
        cableData  : loader.ControlCableEle_KouBeiSuo_data
                     列 = [控制拉索对编号, 索1..索8, 位置2, 扣索位置]
        DetachData : loader.DetachData（「大悬臂逆向移除」表）
                     列 = [拆除阶段, 目标单元, 位置]；None 时第 4 列全空
        unit       : '吨'（默认）/ 'kN' / 'N'
        """
        if '扣索位置' not in cableData.columns:
            raise ValueError('cableData 需带「扣索位置」列，请传 ControlCableEle_KouBeiSuo_data')
        if unit not in _FACTOR:
            raise ValueError('unit 只能是 %s 之一' % list(_FACTOR))

        self.cableData = cableData
        self.DetachData = DetachData
        self.unit = unit
        self.n_pair = int(cableData['控制拉索对编号'].max())    # 单塔控制拉索对数
        self.towers = list(dict.fromkeys(cableData['位置2']))   # 保持源表顺序（左塔、右塔）

        self._stage_lookup = None    # {(位置, 单元号): '阶段N'}，首次用到时构建
        self._n_forward = 0          # 正装施工阶段总数

    # ==================== 内部工具 ====================

    @staticmethod
    def _getData(sequenceStr):
        """等价于 TowerShapeControl.__getData：从 Midas 风格字符串取单元/节点号。

        '11365to11370' → 11365..11370；'1 to 9 by 2' → 带步长；
        '无' → []；其余按单个整数（按空格切分）。
        """
        def _parse(Str):
            Str = str(Str)
            if 'to' in Str and 'by' in Str:
                s, e, step = map(int, Str.replace('to', ' ').replace('by', ' ').split())
                return list(range(s, e + 1, step))
            if 'to' in Str:
                s, e = map(int, Str.replace('to', ' ').split())
                return list(range(s, e + 1))
            if Str == '无':
                return []
            return [int(Str)]

        allData = []
        for idata in str(sequenceStr).split(' '):
            if idata == '':          # 连续空格产生的空串（原实现会在此报错）
                continue
            allData.extend(_parse(idata))
        return allData

    @staticmethod
    def _formatKousuo(value):
        """扣1 → 扣索1，背1 → 背索1；其余原样返回。"""
        t = str(value).strip()
        if t.startswith('扣'):
            return '扣索' + t[1:]
        if t.startswith('背'):
            return '背索' + t[1:]
        return t

    def _buildStageLookup(self):
        """构建 {(位置, 单元号): '阶段N'}，N 为该索的正装施工阶段（结果缓存）。

        换算：正装施工先有 1 个初始施工阶段（阶段1，即全部拆完后剩下的那个模型），
        之后还要添加 M 次（M = 表内最大拆除阶段），故总施工阶段数 = M + 1。
        正装添加是拆除的逆过程，故某索的 正装施工阶段 = (M + 2) − 它的拆除阶段。
        例：M = 17 → 总 18 个阶段；拆除阶段 17 → 阶段2，拆除阶段 1 → 阶段18。
        """
        if self._stage_lookup is not None:
            return self._stage_lookup, self._n_forward

        lookup = {}
        if self.DetachData is None:
            self._stage_lookup, self._n_forward = lookup, 0
            return lookup, 0

        d = self.DetachData.dropna(how='all')
        c_stage, c_ele, c_pos = list(d.columns)[:3]

        rows = []
        for _, row in d.iterrows():
            try:
                stage = int(float(row[c_stage]))          # 该行的「拆除阶段」
            except (TypeError, ValueError):
                continue
            rows.append((stage, str(row[c_pos]).strip(), row[c_ele]))

        n_forward = max(s for s, _, _ in rows) + 1        # 总施工阶段数 = 最大拆除阶段 + 1
        for stage, pos, ele in rows:
            for e in self._getData(ele):                  # 「目标单元」按 __getData 展开
                lookup[(pos, e)] = '阶段%d' % (n_forward - stage + 1)   # 逆序换算

        self._stage_lookup, self._n_forward = lookup, n_forward
        return lookup, n_forward

    # ==================== 对外接口 ====================

    @property
    def nForwardStage(self):
        """正装施工阶段总数。"""
        self._buildStageLookup()
        return self._n_forward

    def stageOf(self, eleTag, position):
        """查某根索所属的正装施工阶段；表中没有则返回 STAGE_INITIAL。"""
        lookup, _ = self._buildStageLookup()
        if not lookup:
            return None
        return lookup.get((str(position).strip(), int(eleTag)), self.STAGE_INITIAL)

    def build(self, Z_T, unit=None, verbose=True):
        """展开成 4 列 DataFrame：[索单元号, 扣索位置, 索力(unit), 正装施工阶段]。

        一对索两行：索1、索2 各自单独占一行；顺序为「按塔 → 按编号 → 索1 在索2 前」。
        """
        unit = unit or self.unit
        if unit not in _FACTOR:
            raise ValueError('unit 只能是 %s 之一' % list(_FACTOR))

        T = np.asarray(Z_T, dtype=float).reshape(-1)
        if T.size != self.n_pair:
            raise ValueError('Z_T 长度 %d 与单塔控制拉索对数 %d 不一致'
                             % (T.size, self.n_pair))

        # 一对索两行
        frames = []
        for ele_col in ('索1', '索2'):
            part = self.cableData[['位置2', '控制拉索对编号', '扣索位置', ele_col]].copy()
            part.columns = ['位置2', '控制拉索对编号', '扣索位置', '索单元号']
            frames.append(part)
        out = pd.concat(frames, ignore_index=True)
        out['索力(%s)' % unit] = (
            T[out['控制拉索对编号'].to_numpy() - 1] * _FACTOR[unit])

        # 恢复「按塔 → 按编号 → 索1 在索2 前」的顺序
        out['_塔序'] = out['位置2'].map({t: i for i, t in enumerate(self.towers)})
        out = (out.sort_values(['_塔序', '控制拉索对编号', '索单元号'], kind='stable')
                  .drop(columns=['_塔序', '控制拉索对编号'])
                  .reset_index(drop=True))

        out['扣索位置'] = out['扣索位置'].map(self._formatKousuo)

        # 第 4 列：正装施工阶段
        lookup, _ = self._buildStageLookup()
        if lookup:
            out['正装施工阶段'] = [
                self.stageOf(e, p) for p, e in zip(out['位置2'], out['索单元号'])]
        else:
            out['正装施工阶段'] = None

        out = out[['索单元号', '扣索位置', '索力(%s)' % unit, '正装施工阶段']]

        if verbose:
            print(out.to_string(index=False))
            self._printSummary(out, unit)
        return out

    def to_excel(self, Z_T, path, unit=None, verbose=True):
        """生成并写入 Excel，返回写出的 DataFrame。"""
        df = self.build(Z_T, unit=unit, verbose=verbose)
        df.to_excel(path, index=False, engine='openpyxl')
        if verbose:
            print('已写入 %s  %s' % (path, df.shape))
        return df

    def summary(self, Z_T, unit=None):
        """打印统计：索力合计/最大/最小/平均、各正装施工阶段的索数。"""
        unit = unit or self.unit
        self._printSummary(self.build(Z_T, unit=unit, verbose=False), unit)

    def _printSummary(self, df, unit):
        f = df['索力(%s)' % unit]
        per_tower = ' / '.join(
            '%s %d 根' % (t, (self.cableData['位置2'] == t).sum() * 2) for t in self.towers)

        print('-' * 60)
        print('索单元 %d 根（%s）| 合计 %.4f %s | 最大 %.4f | 最小 %.4f | 平均 %.4f'
              % (len(df), per_tower, f.sum(), unit, f.max(), f.min(), f.mean()))
        if df['正装施工阶段'].isna().all():
            return
        counts = df['正装施工阶段'].value_counts()
        print('正装施工阶段 %d 个，各阶段索数：' % self.nForwardStage)
        print('  ' + '  '.join('%s:%d' % (k, counts[k]) for k in
                               sorted(counts.index, key=lambda s: int(s[2:]))))
