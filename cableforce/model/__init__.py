# -*- coding: utf-8 -*-
"""阶段① 建模。

``materials``        材料/截面属性类（C40/C55/Q235/Q345/Cable1860、Section）
``section_stress``   ``SectionStressAnalyzer``：任意截面在轴力/剪力下的应力分布
``loader``           ``ModelDataLoader``：读取建模参数 Excel 表
``bridge``           ``CableStayedArchBridge``：OpenSees 模型（需 openseespy）
``builder``          ``BridgeBuilder``：分阶段建模驱动器（需 openseespy）

注意：``bridge`` / ``builder`` 依赖 OpenSeesPy，故本 ``__init__`` 不做预先导入，
按需 ``from cableforce.model.bridge import CableStayedArchBridge``。
"""
