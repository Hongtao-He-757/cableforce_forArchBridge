# -*- coding: utf-8 -*-
"""主拱线形影响矩阵提取（成拱理论）。

``ArchTheoryDataExtraction`` 提取四类量：

- ``C1Calc``  —— 嵌补段初应变 → 主拱控制点竖向位移（C1，k×n_g）
- ``C2Calc``  —— 扣背索索力 → 嵌补段水平位移（C2，n_g×m）
- ``dzgCalc`` —— 结构自重 → 主拱控制点位移（dzg_dead）
- ``dxgCalc`` —— 结构自重 → 嵌补段位移（dxg_dead）

以及对应的截面应力影响矩阵（与 ``stress_calc=True`` 配套）。

依赖：``openseespy``。
"""

from __future__ import annotations

import math

import numpy as np
from tqdm import tqdm

from .._opensees import ops
from ..model.section_stress import SectionStressAnalyzer as SSA


class ArchTheoryDataExtraction:
    def __init__(self, Bridge, BridgeBuilder, pattern,
                 ArchControlPoint_data, ControlCableEle_data, EmbeddedSegment_data,
                 ControlCableEle_KouBeiSuo_data, Arch_stress_data,
                 section_shape="8边形", stress_calc=False, file_secStress_path=None):
        """
        参数：
        - Bridge：CableStayedArchBridge 实例（域逻辑）
        - BridgeBuilder：阶段化建模器
        - pattern：荷载模式号
        - ArchControlPoint_data / ControlCableEle_data / EmbeddedSegment_data 等：控制点与控制单元数据
        - section_shape：截面形状（'8边形' / '4边形'），决定应力角点编号
        - stress_calc：是否同时提取截面应力
        """
        self.Bridge = Bridge
        self.BridgeBuilder = BridgeBuilder
        self.pattern = pattern

        self.ArchPoint = ArchControlPoint_data
        self.cableEle = ControlCableEle_data
        self.segment = EmbeddedSegment_data
        self.cableEle_KouBeiSuo_data = ControlCableEle_KouBeiSuo_data

        if stress_calc:
            self.Arch_stress_data = Arch_stress_data
            self.SSA = SSA(file_secStress_path)  # 截面应力分析器，路径经构造参数注入
            if section_shape == "8边形":
                self.N_shapePoint = 2
                self.point_str = ['1_out_1', '1_out_2', '2_out_1', '2_out_2', '3_out_1', '3_out_2', '4_out_1', '4_out_2',
                                  '1_in_1' , '1_in_2' , '2_in_1' , '2_in_2' , '3_in_1' , '3_in_2' , '4_in_1' , '4_in_2']
            elif section_shape == "4边形":
                self.N_shapePoint = 2
                self.point_str = ['1_out', '2_out', '3_out', '4_out',
                                  '1_in' , '2_in' , '3_in' , '4_in']
        self.stress_calc = stress_calc

    # ========== 辅助方法 ==========

    def _calculate_element_length(self, element_tag):
        """计算单元两端节点间的长度"""
        ele_nodes = ops.eleNodes(int(element_tag))
        i_coords = ops.nodeCoord(int(ele_nodes[0]))
        j_coords = ops.nodeCoord(int(ele_nodes[1]))
        return math.sqrt(sum((ic - jc)**2 for ic, jc in zip(i_coords, j_coords)))

    # ========== 影响矩阵与自重影响计算 ==========

    def C1Calc(self, OnlyBareArches, EmbeddedSegment, positionC1):
        """
        计算 C1 影响矩阵：逐个嵌补段控制行施加初应变，提取其对主拱控制点竖向位移的影响

        参数：
        - OnlyBareArches：裸拱阶段名（'仅裸拱'）
        - EmbeddedSegment：嵌补段阶段名（'嵌补段'）
        - positionC1：目标结构（'左塔' / '右塔'）

        每次迭代前先将上一行的初应变 Parameter 清零、再设置当前行；结构线弹性下，
        净初应变仅等于当前行，提取到的即为该行的影响列。
        """
        # 主拱控制点
        ArchPoint_grouped = self.ArchPoint.groupby('位置1')
        group_arch_points = ArchPoint_grouped.get_group(positionC1)
        N1 = group_arch_points.shape[0]  # 控制点数

        if self.stress_calc:
            group_stress = self.Arch_stress_data.groupby('位置5').get_group(positionC1)
            N3 = group_stress.shape[0]

        # 嵌补段控制单元
        group_segment = self.segment.groupby('位置3').get_group('控制单元')
        N2 = group_segment.shape[0]  # 控制行数

        C1_ImpactMatrix = np.zeros((N1, N2), dtype=float)

        if self.stress_calc:
            C1_stress_ImpactMatrix = np.zeros((N3, self.N_shapePoint, N2), dtype=float)

        # 建立模型（裸拱 + 嵌补段）并做初始分析
        self.BridgeBuilder.initialize_fresh()
        self.BridgeBuilder.set_load_mode('无荷载')
        self.BridgeBuilder.build_stage(OnlyBareArches, reset=True)
        self.BridgeBuilder.build_stage(EmbeddedSegment, reset=False)

        self.Bridge.FreeNodeCheck()
        self.Bridge.Load_control()
        ops.analyze(1)  # 无荷载，参考态位移为零
        ops.loadConst('-time', 0.0)

        # 嵌补段单元的初应变参数字典
        parameterTag_dic = self.BridgeBuilder.accumulated_parameterTag_dic

        # 上一行设置的 Parameter，用于下一行迭代前清零
        prev_param_tags = []

        # 逐个控制行提取影响列
        for i_ControlRow in tqdm(range(N2),
                                desc=f'{positionC1} 的 C1 影响矩阵提取',
                                bar_format='{l_bar}{bar} [{n_fmt}/{total_fmt}]'):
            # 清零上一行的初应变
            for p_tag in prev_param_tags:
                ops.updateParameter(p_tag, 0.0)

            # 对当前行的嵌补段单元施加初应变 eps = -2/L
            current_param_tags = []
            for kong_j in range(group_segment.shape[1] - 2):
                targetEleTag = int(group_segment.iloc[i_ControlRow, kong_j + 1])

                if targetEleTag in parameterTag_dic:
                    ele_length = self._calculate_element_length(targetEleTag)
                    epsInit = -2.0 / ele_length
                    param_tag = parameterTag_dic[targetEleTag][0]
                    ops.updateParameter(param_tag, epsInit)
                    current_param_tags.append(param_tag)

            # 分析求解
            ops.analyze(4)
            ops.loadConst('-time', 0.0)

            # 提取主拱控制点竖向位移
            for i_KeyRow in range(group_arch_points.shape[0]):
                itargetNodeTag = int(group_arch_points.iloc[i_KeyRow, 1])
                idz = ops.nodeDisp(itargetNodeTag)[2]
                C1_ImpactMatrix[i_KeyRow, i_ControlRow] = idz

            # 提取截面应力
            if self.stress_calc:
                for i_KeyRow in range(group_stress.shape[0]):
                    itargetNodeTag = int(group_stress.iloc[i_KeyRow, 1])
                    N, Vy, Vz, T, My, Mz = ops.eleResponse(itargetNodeTag, 'forces')[:6]
                    stress_info = self.SSA.calculate_edge_midpoint_stresses(N, Vy, Vz, My, Mz, T)
                    C1_stress_ImpactMatrix[i_KeyRow, 0, i_ControlRow] = stress_info['top_edge_midpoint']['stress_z']
                    C1_stress_ImpactMatrix[i_KeyRow, 1, i_ControlRow] = stress_info['bottom_edge_midpoint']['stress_z']

            # 记录当前行 Parameter，供下次迭代清零
            prev_param_tags = current_param_tags

        if self.stress_calc:
            return C1_ImpactMatrix, C1_stress_ImpactMatrix
        else:
            return C1_ImpactMatrix

    def dzgCalc(self, MainTower, load_up_or_dead=False):
        """
        建立单侧塔，计算自重下嵌补段的水平位移（及应力）影响 dzg

        单次建模 + 单次分析：施加单元自重与固有节点荷载后提取结果。
        """
        # 嵌补段控制单元
        group_segment = self.segment.groupby('位置3').get_group('控制单元')
        N1 = group_segment.shape[0]
        dzg_ImpactMatrix = np.zeros((N1, 1), dtype=float)

        # 嵌补段单元数据
        data_seg = self.Bridge.eleData.groupby('位置').get_group('嵌补段')

        # 建立单塔模型
        self.BridgeBuilder.initialize_fresh()
        self.BridgeBuilder.build_stage(MainTower, reset=True)

        # 施加单元自重（BridgeBuilder '仅荷载' 模式）
        self.BridgeBuilder.set_load_mode('仅荷载')
        self.BridgeBuilder._apply_loads()
        self.Bridge.FreeNodeCheck()

        # 施加固有节点荷载（自重工况）
        if load_up_or_dead == False:
            self.Bridge.add_Inherent_node_load('dead')

        self.Bridge.Load_control()
        ops.analyze(1)
        ops.loadConst('-time', 0.0)

        # 提取嵌补段控制单元节点的水平位移
        all_nodes = ops.getNodeTags()
        for i_row in range(N1):
            ele_iControl = int(group_segment.iloc[i_row, 1])
            for i_ele in range(data_seg.shape[0]):
                if ele_iControl == int(data_seg.iloc[i_ele, 0]):
                    for ii in range(2):
                        node_ii = int(data_seg.iloc[i_ele, 4 + ii])
                        if node_ii in all_nodes:
                            dzg_ImpactMatrix[i_row, 0] = ops.nodeDisp(node_ii, 1)

        # 提取截面应力
        if self.stress_calc:
            group_stress = self.Arch_stress_data.groupby('位置5').get_group(MainTower)
            N2 = group_stress.shape[0]
            dzg_stress_ImpactMatrix = np.zeros((N2, self.N_shapePoint, 1), dtype=float)
            for i_row in range(N2):
                ele_iControl = int(group_stress.iloc[i_row, 1])
                N, Vy, Vz, T, My, Mz = ops.eleResponse(ele_iControl, 'forces')[:6]
                stress_info = self.SSA.calculate_edge_midpoint_stresses(N, Vy, Vz, My, Mz, T)
                dzg_stress_ImpactMatrix[i_row, 0, 0] = stress_info['top_edge_midpoint']['stress_z']
                dzg_stress_ImpactMatrix[i_row, 1, 0] = stress_info['bottom_edge_midpoint']['stress_z']

            return dzg_ImpactMatrix, dzg_stress_ImpactMatrix
        else:
            return dzg_ImpactMatrix

    def C2Calc(self, MainTower):
        """
        建立单侧塔，计算 C2 影响矩阵：逐根（行）拉索施加单位索力，提取其对嵌补段水平位移的影响

        每次迭代前先将上一行拉索的初应变 Parameter 清零、再设置当前行；结构线弹性下，
        净初应变仅等于当前行，提取到的即为该行的影响列。
        """
        # 嵌补段控制单元
        group_segment = self.segment.groupby('位置3').get_group('控制单元')
        N1 = group_segment.shape[0]

        # 当前塔的控制拉索
        group_cable = self.cableEle.groupby('位置2').get_group(MainTower)
        Row_cable, Column_cable = group_cable.shape[0], group_cable.shape[1]
        N2 = Row_cable

        C2_ImpactMatrix = np.zeros((N1, N2), dtype=float)

        if self.stress_calc:
            group_stress = self.Arch_stress_data.groupby('位置5').get_group(MainTower)
            N3 = group_stress.shape[0]
            C2_stress_ImpactMatrix = np.zeros((N3, self.N_shapePoint, N2), dtype=float)

        # 嵌补段单元数据
        data_seg = self.Bridge.eleData.groupby('位置').get_group('嵌补段')

        # 建立单塔模型并做初始分析
        self.BridgeBuilder.initialize_fresh()
        self.BridgeBuilder.set_load_mode('无荷载')
        self.BridgeBuilder.build_stage(MainTower, reset=True)

        self.Bridge.FreeNodeCheck()
        self.Bridge.Load_control()
        ops.analyze(1)  # 无荷载，参考态位移为零
        ops.loadConst('-time', 0.0)

        # 拉索的初应变参数字典与单元信息（含截面 / 材料名）
        parameterTag_dic = self.BridgeBuilder.accumulated_parameterTag_dic
        eleInformation = self.BridgeBuilder.accumulated_eleInformation

        # 上一行拉索的 Parameter，用于下一行迭代前清零
        prev_cable_tags = []

        for i_CableRow in tqdm(range(Row_cable), desc=f'{MainTower} 的 C2 影响矩阵提取',
                              bar_format='{l_bar}{bar} [{n_fmt}/{total_fmt}]'):
            # 清零上一行拉索的初应变
            for p_tag in prev_cable_tags:
                ops.updateParameter(p_tag, 0.0)

            # 对当前行拉索施加单位索力（换算为初应变 eps = F / (A·E)）
            current_cable_tags = []
            for i_CableColumn in range(Column_cable - 2):
                i_cable_eleTag = group_cable.iloc[i_CableRow, i_CableColumn + 1]
                SecStr = eleInformation[i_cable_eleTag][-1]
                MatStr = eleInformation[i_cable_eleTag][-2]
                SecA = self.Bridge.secAll.sections[SecStr].get_A()
                MatE = self.Bridge.matAll.materials[MatStr].get_E()
                epsInit = 1 * 9806.65 / (SecA * MatE)  # 单位索力 1 tonf ≈ 9806.65 N
                param_tag = parameterTag_dic[i_cable_eleTag][0]
                ops.updateParameter(param_tag, epsInit)
                current_cable_tags.append(param_tag)

            # 分析求解
            ops.analyze(2)

            # 提取嵌补段控制单元节点的水平位移
            all_nodes = ops.getNodeTags()
            for i_row in range(N1):
                ele_iControl = int(group_segment.iloc[i_row, 1])
                for i_ele in range(data_seg.shape[0]):
                    if ele_iControl == int(data_seg.iloc[i_ele, 0]):
                        for ii in range(2):
                            node_ii = int(data_seg.iloc[i_ele, 4 + ii])
                            if node_ii in all_nodes:
                                C2_ImpactMatrix[i_row, i_CableRow] = ops.nodeDisp(node_ii, 1)

            # 提取截面应力
            if self.stress_calc:
                for i_row in range(N3):
                    ele_iControl = int(group_stress.iloc[i_row, 1])
                    N, Vy, Vz, T, My, Mz = ops.eleResponse(ele_iControl, 'forces')[:6]
                    stress_info = self.SSA.calculate_edge_midpoint_stresses(N, Vy, Vz, My, Mz, T)
                    C2_stress_ImpactMatrix[i_row, 0, i_CableRow] = stress_info['top_edge_midpoint']['stress_z']
                    C2_stress_ImpactMatrix[i_row, 1, i_CableRow] = stress_info['bottom_edge_midpoint']['stress_z']

            # 记录当前行 Parameter，供下次迭代清零
            prev_cable_tags = current_cable_tags

        if self.stress_calc:
            return C2_ImpactMatrix, C2_stress_ImpactMatrix
        else:
            return C2_ImpactMatrix

    def dxgCalc(self, OnlyBareArches, EmbeddedSegment, positionC1, load_up_or_dead=False):
        """
        建立裸拱 + 嵌补段，计算自重下主拱控制点竖向位移（及应力）影响 dxg

        单次建模 + 单次分析：load_up_or_dead 控制施加自重（dead）或上部荷载（up）。
        """
        # 主拱控制点
        arch_points = self.ArchPoint.groupby('位置1').get_group(positionC1)
        N1 = arch_points.shape[0]
        dzg_Matrix = np.zeros((N1, 1), dtype=float)

        # 建立裸拱 + 嵌补段模型
        self.BridgeBuilder.initialize_fresh()
        self.BridgeBuilder.build_stage(OnlyBareArches, reset=True)
        self.BridgeBuilder.build_stage(EmbeddedSegment, reset=False)

        # 施加单元自重（BridgeBuilder '仅荷载' 模式）
        self.BridgeBuilder.set_load_mode('仅荷载')
        self.BridgeBuilder._apply_loads()
        self.Bridge.FreeNodeCheck()

        # 施加固有节点荷载（自重 dead / 上部 up）
        if load_up_or_dead == False:
            self.Bridge.add_Inherent_node_load('dead')
        else:
            self.Bridge.add_Inherent_node_load('up')

        self.Bridge.Load_control()
        ops.analyze(1)

        # 提取主拱控制点竖向位移
        for i_row in range(N1):
            target_node_tag = int(arch_points.iloc[i_row, 1])
            dzg_Matrix[i_row, 0] = ops.nodeDisp(target_node_tag)[2]

        # 提取截面应力
        if self.stress_calc:
            group_stress = self.Arch_stress_data.groupby('位置5').get_group(positionC1)
            N3 = group_stress.shape[0]
            dzg_stress_Matrix = np.zeros((N3, self.N_shapePoint, 1), dtype=float)
            for i_row in range(N3):
                ele_iControl = int(group_stress.iloc[i_row, 1])
                N, Vy, Vz, T, My, Mz = ops.eleResponse(ele_iControl, 'forces')[:6]
                stress_info = self.SSA.calculate_edge_midpoint_stresses(N, Vy, Vz, My, Mz, T)
                dzg_stress_Matrix[i_row, 0, 0] = stress_info['top_edge_midpoint']['stress_z']
                dzg_stress_Matrix[i_row, 1, 0] = stress_info['bottom_edge_midpoint']['stress_z']

            return dzg_Matrix, dzg_stress_Matrix
        else:
            return dzg_Matrix
