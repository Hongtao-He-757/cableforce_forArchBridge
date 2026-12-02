# -*- coding: utf-8 -*-
"""建模数据装载：Excel 建模参数表 → 材料/截面/节点/单元/索力等 DataFrame。

``ModelDataLoader`` 一次性读取并清洗整本建模参数表，对外暴露的属性名与
原 ``ModelDataLoader_original.py`` 保持一致，下游 ``CableStayedArchBridge``
可直接按原名取用。

本模块**不依赖 OpenSees**，只用到 pandas / openpyxl。
"""

from __future__ import annotations

import os

import pandas as pd

from .materials import Material, Section

# ============================================================================
# 材料 / 截面对象容器
#   —— 保持与原 CreatMatClass / CreatSecClass 完全一致的对外契约：
#      .materials['mat_<tag>'] / .sections['sec_<tag>']
#      （CableStayedArchBridge 通过 self.matAll.materials[...] 等直接读取）
# ============================================================================


class CreatMatClass:
    """根据「材料」表构建各材料对象，键为 'mat_<编号>'。"""

    def __init__(self, matData):
        self.matData = matData
        self.materials = {}
        # 单遍构建：列 0=编号 1=名称 2=E 3=v 4=容重 5=alpha 6=单位制
        for i in range(matData.shape[0]):
            row = matData.iloc[i]
            key = "mat_{}".format(int(row.iloc[0]))
            self.materials[key] = Material(
                str(row.iloc[1]),
                float(row.iloc[2]), float(row.iloc[3]),
                float(row.iloc[4]), float(row.iloc[5]),
                unit_system=str(row.iloc[6]),
            )


class CreatSecClass:
    """根据「截面」表构建各截面对象，键为 'sec_<编号>'。"""

    def __init__(self, secData):
        self.secData = secData
        self.sections = {}
        # 单遍构建：列 0=编号 1=A 2=Avy 3=Avz 4=Jx 5=Iy 6=Iz 7=变截面系数
        for i in range(secData.shape[0]):
            row = secData.iloc[i]
            key = "sec_{}".format(int(row.iloc[0]))
            self.sections[key] = Section(
                float(row.iloc[1]), float(row.iloc[2]), float(row.iloc[3]),
                float(row.iloc[4]), float(row.iloc[5]), float(row.iloc[6]),
                float(row.iloc[7]),
            )


# ============================================================================
# 集成化数据加载器
# ============================================================================


class ModelDataLoader:
    """
    一次性加载建模所需的全部数据，并暴露与原脚本同名的属性。

    典型用法
    --------
    >>> loader = ModelDataLoader(file_name='example_bridge_model.xlsx')
    >>> bridge = CableStayedArchBridge(**loader.bridge_kwargs())
    >>> tsc = TowerShapeControl(bridge, builder,
    ...         loader.addMat, loader.addSec, loader.fiberSecData,
    ...         loader.ControlCableEle_data, loader.TowerShape_data,
    ...         loader.DetachData, loader.Arch_stress_data)
    """

    # ---- 工作表名（可按需覆盖为类属性/构造参数）----
    SHEET_MAT      = '材料'
    SHEET_SEC      = '截面'
    SHEET_NODE     = '节点(分部分)'
    SHEET_ELE      = '单元(分部分)'
    SHEET_RIGID    = '刚臂(分部分)'
    SHEET_BOUNDARY = '边界(分部分)'
    SHEET_INHERENT = '固有节点荷载'
    SHEET_CONTROL  = '成拱线型控制要素'
    SHEET_FIBER    = '纤维截面'
    SHEET_DETACH   = '大悬臂逆向移除'

    # ---- 「成拱线型控制要素」表的列切片 {属性名: (起, 止)} ----
    CONTROL_SLICES = {
        'ArchControlPoint_data':          (0, 8),    # 主拱控制点
        'ControlCableEle_data':           (10, 20),  # 拉索控制点
        'EmbeddedSegment_data':           (22, 32),  # 嵌补段控制（单元号、悬臂顶点）
        'TowerShape_data':                (35, 38),  # 扣塔线形控制点
        'Arch_stress_data':               (41, 44),  # 主拱单元应力控制
        'ControlCableEle_KouBeiSuo_data': (10, 21),  # 拉索控制点(含扣背索)
    }

    FIBER_COLS = 7  # 纤维截面只取前 7 列

    def __init__(self, excel_path=None, file_name=None,
                 sec_stress_folder='section',
                 sec_stress_filename='main_arch_octagon.txt',
                 build_material_section=True, verbose=True):
        """
        参数
        ----
        excel_path : str, 可选
            Excel 完整/相对路径。与 file_name 二选一（优先 excel_path）。
        file_name : str, 可选
            相对当前工作目录的 Excel 文件名。
        sec_stress_folder / sec_stress_filename : str
            截面应力文件的子目录与文件名，用于拼接 file_secStress_path。
        build_material_section : bool
            是否构建 addMat / addSec（默认 True）。
        verbose : bool
            是否打印加载概况（默认 True）。
        """
        if excel_path is None and file_name is None:
            raise ValueError("必须提供 excel_path 或 file_name 之一")

        self.file_path = excel_path if excel_path is not None \
            else os.path.join(os.getcwd(), file_name)
        self.base_dir = os.path.dirname(self.file_path) or '.'
        # 截面应力文件路径：优先「子目录」版；若不存在则回退到 base_dir 根下同名文件；
        # 两者都不存在时仍保留「子目录」版（作为预期路径，便于报错定位）。
        _sec_sub = os.path.join(self.base_dir, sec_stress_folder, sec_stress_filename)
        _sec_flat = os.path.join(self.base_dir, sec_stress_filename)
        if os.path.isfile(_sec_sub):
            self.file_secStress_path = _sec_sub
        elif os.path.isfile(_sec_flat):
            self.file_secStress_path = _sec_flat
        else:
            self.file_secStress_path = _sec_sub

        self.verbose = verbose
        self._build_ms = build_material_section

        # 数据容器（load() 中填充）——基础表
        self.mat_data = self.sec_data = None
        self.node_data = self.element_data = None
        self.rigid_data = self.boundary_data = None
        self.Inherent_node_load_data = None
        self.fiberSecData = self.DetachData = None
        # 控制子表由 CONTROL_SLICES 动态生成
        for attr in self.CONTROL_SLICES:
            setattr(self, attr, None)
        # 材料/截面对象容器
        self.addMat = self.addSec = None

        self.load()

    # ------------------------------------------------------------------ #
    #  加载
    # ------------------------------------------------------------------ #
    @staticmethod
    def _clean(df):
        """删除全空行与全空列。"""
        return df.dropna(how='all').dropna(axis=1, how='all')

    def load(self):
        """（重新）加载全部数据。工作簿仅打开一次。"""
        # 关键效率点：pd.ExcelFile 只解压/解析工作簿一次，各表按需 parse
        with pd.ExcelFile(self.file_path) as xls:
            self.mat_data               = self._clean(xls.parse(self.SHEET_MAT))
            self.sec_data               = self._clean(xls.parse(self.SHEET_SEC))
            self.node_data              = self._clean(xls.parse(self.SHEET_NODE))
            self.element_data           = self._clean(xls.parse(self.SHEET_ELE))
            self.rigid_data             = self._clean(xls.parse(self.SHEET_RIGID))
            self.boundary_data          = self._clean(xls.parse(self.SHEET_BOUNDARY))
            self.Inherent_node_load_data = self._clean(xls.parse(self.SHEET_INHERENT))
            self.DetachData             = self._clean(xls.parse(self.SHEET_DETACH))

            # 纤维截面：只取前 7 列
            self.fiberSecData = self._clean(
                xls.parse(self.SHEET_FIBER).iloc[:, :self.FIBER_COLS])

            # 控制表：读一次后按区段切分
            control_df = xls.parse(self.SHEET_CONTROL)

        for attr, (start, stop) in self.CONTROL_SLICES.items():
            setattr(self, attr, self._clean(control_df.iloc[:, start:stop]))

        # 构建材料/截面对象容器
        if self._build_ms:
            self.addMat = CreatMatClass(self.mat_data)
            self.addSec = CreatSecClass(self.sec_data)

        if self.verbose:
            self._print_summary()

    # ------------------------------------------------------------------ #
    #  便捷接口
    # ------------------------------------------------------------------ #
    def bridge_kwargs(self):
        """
        返回可直接展开给 CableStayedArchBridge(...) 的关键字字典，
        实现「零改动接入」：CableStayedArchBridge(**loader.bridge_kwargs())
        """
        return dict(
            matData=self.addMat,
            secData=self.addSec,
            nodeData=self.node_data,
            eleData=self.element_data,
            rigidData=self.rigid_data,
            boundaryData=self.boundary_data,
            fiberSecData=self.fiberSecData,
            Inherent_node_load_data=self.Inherent_node_load_data,
        )

    def get_data(self, attr_name):
        """安全获取某数据属性；为空/不存在返回 None。"""
        data = getattr(self, attr_name, None)
        if data is None:
            return None
        if isinstance(data, pd.DataFrame) and data.empty:
            return None
        return data

    def _print_summary(self):
        """打印与原脚本一致的数据概况。"""
        print(
            "当前含有的数据分别有:材料数{}个，截面数{}个，节点数{}个，"
            "单元数{}个，刚臂数{}个，边界数{}个。".format(
                len(self.mat_data), len(self.sec_data), len(self.node_data),
                len(self.element_data), len(self.rigid_data), len(self.boundary_data),
            )
        )
