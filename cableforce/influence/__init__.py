# -*- coding: utf-8 -*-
"""阶段② 影响矩阵提取。

``arch``   ``ArchTheoryDataExtraction``：C1（嵌补段初应变→拱肋线形）、
           C2（索力→嵌补段位移）、dzg/dxg（自重位移）及其应力矩阵
``tower``  ``TowerShapeControl``：``DetachCalc``（倒拆，扣塔偏位/索力矩阵）
           与 ``Formal_construction``（正装施工，供阶段④）

两者都依赖 OpenSeesPy，故本 ``__init__`` 不做预先导入。
"""
