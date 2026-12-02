# -*- coding: utf-8 -*-
"""扣塔影响矩阵提取与正装施工。

``TowerShapeControl`` 有两块职责，正好横跨阶段②和阶段④：

- ``DetachCalc``          —— 倒拆得到扣塔偏位矩阵 ``ImpactMatrix``、索力矩阵
  ``Cable_matrix`` 及其自重项（阶段②的输入）；
- ``Formal_construction`` —— 按给定无应力索力正装施工全过程，输出各阶段
  塔顶/拱肋位移与索力（阶段④的验证）。

依赖：``openseespy``。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

from .._opensees import ops
from ..model.bridge import CableStayedArchBridge
from ..model.section_stress import SectionStressAnalyzer as SSA


class TowerShapeControl():

    def __init__(self,
                    Bridge, BridgeBuilder,
                    addMat, addSec, fiberSecData,
                    ControlCableEle_data, TowerShape_data, DetachData, Arch_stress_data,
                    SimplifyAnalysis=True, section_shape="8边形", stress_calc=False,
                    file_secStress_path=None):
        self.Bridge = Bridge                # 桥梁建模模块（域逻辑）
        self.BridgeBuilder = BridgeBuilder  # 阶段化建模器（包裹同一个 Bridge）
        self.addMat = addMat
        self.addSec = addSec
        self.fiberSecData = fiberSecData
        self.cableEle   = ControlCableEle_data  # 控制拉索
        self.TowerShape = TowerShape_data       # 扣塔线形控制点
        self.DetachData = DetachData            # 扣索单元
        self.SimplifyAnalysis = SimplifyAnalysis
        self.stress_calc = stress_calc

        if stress_calc == True:
            self.Arch_stress_data = Arch_stress_data.iloc[::, ::]
            self.SSA = SSA(file_secStress_path)  # 截面应力分析器，路径经构造参数注入
            if section_shape == "8边形":
                self.N_shapePoint = 2
                # 角点编号规则：内外圈->in/out；四角从左上顺时针1~4；8边形每角两点，按离中心线远近分1/2(远1近2)
                self.point_str = ['1_out_1', '1_out_2', '2_out_1', '2_out_2', '3_out_1', '3_out_2', '4_out_1', '4_out_2',
                                  '1_in_1' , '1_in_2' , '2_in_1' , '2_in_2' , '3_in_1' , '3_in_2' , '4_in_1' , '4_in_2']
            elif section_shape == "4边形":
                self.N_shapePoint = 2
                # 角点编号规则：内外圈->in/out；四角从左上顺时针1~4；4边形每角只有1个点，无远近之分
                self.point_str = ['1_out', '2_out', '3_out', '4_out',
                                  '1_in' , '2_in' , '3_in' , '4_in']

    # ==================== 通用小工具 ====================

    def __getData(self, sequenceStr):
        """从字符串中获取它表达的数字（跟 Midas 选中单元/节点的信息一致）"""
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
        for idata in sequenceStr.split(' '):
            allData.extend(_parse(idata))
        return allData

    def __obtainTag_nodeAndele(self, eleTag):
        """获取单元列表对应的（去重）节点，及原单元号"""
        eleNode = []
        for e in eleTag:
            for nodex in ops.eleNodes(e):
                if nodex not in eleNode:
                    eleNode.append(nodex)
        return eleNode, eleTag

    def __ElementExistence(self, element_tag):
        """通过 eleResponse 判断单元是否存在（openseespy 对不存在的单元不会报错，返回空列表）"""
        return ops.eleResponse(element_tag, 'localForces') != []

    def __cableEpsInit(self, eleTag, eleInformation, force_ton=1.0):
        """索力(ton) → InitStrainMaterial 初应变 eps = T·g/(A·E)，A、E 按单元材料/截面自动取"""
        SecStr = eleInformation[eleTag][-1]
        MatStr = eleInformation[eleTag][-2]
        SecA = self.Bridge.secAll.sections[SecStr].get_A()
        MatE = self.Bridge.matAll.materials[MatStr].get_E()
        return force_ton * 9806.65 / (SecA * MatE)

    def __cableForceTon(self, ele_tag):
        """提取索单元轴力（ton），单元不存在时返回 0"""
        f = ops.eleResponse(int(ele_tag), 'localForces')
        return -1 * f[0] / 9806.65 if f != [] else 0.0

    def __stressAtEle(self, ele_tag):
        """提取单元截面上/下中点应力 (top, bottom)，单元不存在时返回 (0, 0)"""
        resp = ops.eleResponse(int(ele_tag), 'forces')
        if resp == []:
            return 0.0, 0.0
        N, Vy, Vz, T, My, Mz = resp[:6]
        info = self.SSA.calculate_edge_midpoint_stresses(N, Vy, Vz, My, Mz, T)
        return info['top_edge_midpoint']['stress_z'], info['bottom_edge_midpoint']['stress_z']

    def __updateCableForce(self, bridge, eleCable, cableEle_lenAndT, eleInformation, parameterTag_dic):
        """按 cableEle_lenAndT 给一组索单元更新索力对应的初应变（保留原 A/E 变量对称写法）"""
        for eleTagi in eleCable:
            T = cableEle_lenAndT[eleTagi][1]
            MatStr = eleInformation[eleTagi][1]
            SecStr = eleInformation[eleTagi][2]
            eleMatE = bridge.secAll.sections[SecStr].get_A()
            eleSecA = bridge.matAll.materials[MatStr].get_E()
            epsInitT = float(T) * 9806.65 / (eleSecA * eleMatE)
            ops.updateParameter(parameterTag_dic[eleTagi][0], epsInitT)

    # ==================== 倒拆与建模 ====================

    def __deal(self, Str_targetEle, location, RemoveEleLoad=None):
        """
        按 Str_targetEle 对模型的主要单元、刚臂、节点进行拆除（悬臂逆向拆除）

        思路：字符→必删主单元号→其节点→反向确定必删节点→与之相连的刚臂（两端都属于保留单元的刚臂不删）
             →删除主单元/刚臂→清理自由节点与孤立单元。返回 (主单元号, 刚臂号)，刚臂号基数为 999e6。
        """
        EleTag_targetEle = self.__getData(Str_targetEle)  # 要去除的主要单元号（不含刚臂）
        list_MainNode, list_MainEle = self.__obtainTag_nodeAndele(EleTag_targetEle)  # 含拉索与主结构

        # 去除主要单元（主拱 + 拉索）
        for i in list_MainEle:
            ops.remove('element', i)
            if RemoveEleLoad == True:
                ops.remove('loadPattern', i)

        # 当前模型中不含刚臂的主要单元对应的节点（刚臂号从 999e6 起）
        Current_MainEle = [e for e in ops.getEleTags() if not e >= 999e6]
        Current_MainEle_node, _ = self.__obtainTag_nodeAndele(Current_MainEle)

        # 由被删主单元的节点，找到相接的刚臂；两端都属于保留单元的刚臂不删
        RigidEleTag_BeRemove = []
        grouped_rigid = self.Bridge.rigidData.groupby('位置')
        for key, group in grouped_rigid:
            if location == key:
                for i_EleTag in list(group.iloc[::, 0]):
                    i_ele = ops.eleNodes(int(999e6 + i_EleTag))
                    if any(int(n) in list_MainNode for n in i_ele):
                        RigidEleTag_BeRemove.append(999e6 + i_EleTag)

        RigidEle_Remove = [e for e in RigidEleTag_BeRemove
                           if set(ops.eleNodes(int(e))).isdisjoint(set(Current_MainEle_node))]
        for i in RigidEle_Remove:
            ops.remove('element', int(i))

        # 清理自由节点
        currentEleTag = ops.getEleTags()
        eleNode = set()
        for e in currentEleTag:
            eleNode.update(ops.eleNodes(e)[:2])
        for n in [n for n in ops.getNodeTags() if n not in eleNode]:
            ops.remove('node', n)

        # 清理孤立单元（其所有节点都只连接它自己）
        node_to_eles, ele_to_nodes = {}, {}
        for ele in currentEleTag:
            nodes = ops.eleNodes(ele)
            ele_to_nodes[ele] = nodes
            for node in nodes:
                node_to_eles.setdefault(node, []).append(ele)
        for ele, nodes in ele_to_nodes.items():
            if all(len(node_to_eles[node]) == 1 for node in nodes):
                ops.remove('element', int(ele))
                if RemoveEleLoad == True:
                    ops.remove('loadPattern', int(ele))

        self.Bridge.FreeNodeCheck()
        return list_MainEle, list(RigidEle_Remove)

    def __Modeling(self, MainTower, stage):
        """
        建单塔并倒拆至指定 stage，返回 (parameterTag_dic, nodeWeightDict, eleWeightDict, eleInformation,
        Formal_construction_information)。累积字典即未拆减的完整模型信息，stage 与倒拆过程一一对应。

        单塔重建统一走 BridgeBuilder（无荷载），等价于原 basicDefinition + add_node + add_element(单塔) +
        add_rigid + add_boundary。
        """
        self.BridgeBuilder.elePatternLoad = False
        self.BridgeBuilder.initialize_fresh()
        self.BridgeBuilder.set_load_mode('无荷载')
        self.BridgeBuilder.build_stage(MainTower, reset=True)
        self.Bridge.FreeNodeCheck()
        self.Bridge.Load_control()

        parameterTag_dic = dict(self.BridgeBuilder.accumulated_parameterTag_dic)
        nodeWeightDict   = dict(self.BridgeBuilder.accumulated_nodeWeightDict)
        eleWeightDict    = dict(self.BridgeBuilder.accumulated_eleWeightDict)
        eleInformation   = dict(self.BridgeBuilder.accumulated_eleInformation)

        Formal_construction_information = {}
        if stage != 0:
            for key, group in self.DetachData.groupby('位置'):
                if key != MainTower:
                    continue
                for i_stage in range(1, stage + 1):  # 多一步：由 for 取数规则与目标需求决定
                    target = group.iloc[i_stage, 1]
                    list_MainEleBeRemove, RigidEleTag_BeRemove = self.__deal(target, MainTower)

                    mainEle_BeRemove, CableEle_BeRemove = [], []
                    for i_ele in list_MainEleBeRemove:
                        matName = self.Bridge.matAll.materials[eleInformation[i_ele][1]].get_matName()
                        (CableEle_BeRemove if matName == 'Cable' else mainEle_BeRemove).append(i_ele)

                    # 倒拆的开始即正装的结束，故用 stage+1-i_stage 将各阶段与正装施工阶段对应
                    Formal_construction_information[stage + 1 - i_stage] = [
                        '{}阶段{}'.format(MainTower, stage + 1 - i_stage),
                        mainEle_BeRemove,      # 待拆除的拱肋节段单元
                        CableEle_BeRemove,     # 待拆除的拉索单元
                        RigidEleTag_BeRemove,  # 待拆除的刚臂单元
                    ]

        return parameterTag_dic, nodeWeightDict, eleWeightDict, eleInformation, Formal_construction_information

    # ==================== 扣背索影响矩阵提取 ====================

    def DetachCalc(self, MainTower):
        """
        提取各施工阶段（考虑拆减后）的扣背索影响矩阵。

        每个倒拆阶段 i 内的扣索影响矩阵采用「建一次无荷载基准模型 + 逐索清零上一根初应变」：
        线弹性 + 无外荷载下净初应变仅等于当前索，提取到的即该索影响列，与逐次重建一致；
        自重塔偏（仅荷载）仍单独建模。
        """
        grouped1 = self.DetachData.groupby('位置')
        grouped2 = self.TowerShape.groupby('位置4')
        grouped3 = self.cableEle.groupby('位置2')
        try:
            data1 = grouped1.get_group(MainTower)
            data2 = grouped2.get_group(MainTower)
            data3 = grouped3.get_group(MainTower)
            if self.stress_calc == True:
                data4 = self.Arch_stress_data.groupby('位置5').get_group(MainTower)
        except:
            print('出现了错误！！')
            raise RuntimeError("获取目标结构的数据存在错误！请重新检查！")

        N1 = data1.shape[0]  # 施工阶段数
        N2 = data2.shape[0]  # 塔身控制点
        N3 = data3.shape[0]  # 拉索
        N4 = data4.shape[0] if self.stress_calc == True else 0  # 主拱肋应力控制单元
        N_cableColumn = data3.shape[1] - 2  # 每根控制索对应的单元列数

        dxg_vector = np.zeros((N1, N2), dtype=float)
        cableForce_dxg_vector = np.zeros((N1, N3), dtype=float)  # 自重对索力的影响
        Cable_matrix = np.zeros((N1, N3, N3), dtype=float)       # 索力对索力的影响
        if self.stress_calc == True:
            cable_dxg_stress_matrix = np.zeros((N1, N4, self.N_shapePoint), dtype=float)  # 自重对主拱应力
            cable_stress_matrix = np.zeros((N1, N4, self.N_shapePoint, N3), dtype=float)

        def _extract_self_weight(i):
            """自重（仅荷载）下：塔偏、索力，及可选应力"""
            _, _, eleWeightDict, _, _ = self.__Modeling(MainTower, stage=i)
            self.Bridge.add_nodeLoad(eleWeightDict)
            self.Bridge.add_Inherent_node_load('dead')
            ops.analyze(1)
            ops.loadConst('-time', 0.0)
            for j in range(N2):
                dxg_vector[i, j] = ops.nodeDisp(int(data2.iloc[j, 0]))[0]

        simplify = self.SimplifyAnalysis == True
        ImpactMatrix = (np.zeros((N1, N2, N3), dtype=float) if simplify
                        else np.zeros((N1, N2, N3 * N_cableColumn), dtype=float))

        for i in tqdm(range(N1), desc='{} 的扣塔 考虑施工的影响矩阵提取'.format(MainTower),
                      bar_format='{l_bar}{bar} [{n_fmt}/{total_fmt}]'):
            # —— 自重塔偏线形 ——
            _extract_self_weight(i)
            if simplify:
                for j in range(N3):
                    cableForce_dxg_vector[i, j] = self.__cableForceTon(data3.iloc[j, 1])
                if self.stress_calc == True:
                    for j in range(N4):
                        cable_dxg_stress_matrix[i, j, 0], cable_dxg_stress_matrix[i, j, 1] = \
                            self.__stressAtEle(data4.iloc[j, 1])

            # —— 扣索影响矩阵：建一次基准模型，逐索清零上一根初应变 ——
            parameterTag_dic, _, _, eleInformation, _ = self.__Modeling(MainTower, stage=i)
            ops.analyze(1)  # 无荷载，参考态位移为零
            ops.loadConst('-time', 0.0)

            prev_param_tags = []
            for k in range(N3):
                for p_tag in prev_param_tags:
                    ops.updateParameter(p_tag, 0.0)
                prev_param_tags = []

                if not self.__ElementExistence(int(data3.iloc[k, 1])):
                    continue  # 索单元不存在：影响列保持 0（数组已零初始化）

                if simplify:
                    # 一次性施加本根索所有单元列后 analyze
                    for c in range(N_cableColumn):
                        ele = int(data3.iloc[k, c + 1])
                        p_tag = parameterTag_dic[ele][0]
                        ops.updateParameter(p_tag, self.__cableEpsInit(ele, eleInformation))
                        prev_param_tags.append(p_tag)
                    ops.analyze(1)
                    for j in range(N2):
                        ImpactMatrix[i, j, k] = ops.nodeDisp(int(data2.iloc[j, 0]))[0]
                    for j in range(N3):
                        Cable_matrix[i, j, k] = self.__cableForceTon(data3.iloc[j, 1])
                    if self.stress_calc == True:
                        for j in range(N4):
                            cable_stress_matrix[i, j, 0, k], cable_stress_matrix[i, j, 1, k] = \
                                self.__stressAtEle(data4.iloc[j, 1])
                else:
                    # 逐列 analyze（累加施加），保持原取数语义
                    for c in range(N_cableColumn):
                        ele = int(data3.iloc[k, c + 1])
                        p_tag = parameterTag_dic[ele][0]
                        ops.updateParameter(p_tag, self.__cableEpsInit(ele, eleInformation))
                        prev_param_tags.append(p_tag)
                        ops.analyze(1)
                        for j in range(N2):
                            ImpactMatrix[i, j, c + k * N_cableColumn] = ops.nodeDisp(int(data2.iloc[j, 0]))[0]

        if self.stress_calc == True:
            return ImpactMatrix, dxg_vector, Cable_matrix, cableForce_dxg_vector, cable_dxg_stress_matrix, cable_stress_matrix
        return ImpactMatrix, dxg_vector, Cable_matrix, cableForce_dxg_vector

    # ==================== 正装施工 ====================

    def __collectStageTables(self, cons_infor, ele_df, node_df, rigid_df, boundary_df, label,
                             cons_ele, cons_node, cons_rigid, cons_boundary):
        """
        将某侧塔各施工阶段的单元/节点/刚臂/边界信息追加到 cons_* 表中（左右塔共用）。

        阶段号即正向施工阶段（倒拆首项=正装尾项）；每阶段新增节点会带上 '{label}阶段{i}' 标志列，
        与模型中已存在的重复节点即为主结构位移修正的基点。
        """
        for i_stage in range(1, 1 + len(cons_infor)):
            stageInfor = cons_infor[i_stage]
            tag = '{}阶段{}'.format(label, i_stage)
            node_all = []

            # 主单元(1) 与 拉索单元(2)：处理完全一致，均入 cons_ele，取 ij 节点(列4/5)
            for grp_idx in (1, 2):
                for eleTag in stageInfor[grp_idx]:
                    row = ele_df.iloc[ele_df['单元编号'].eq(eleTag).idxmax()].tolist()
                    cons_ele.loc[len(cons_ele)] = row[:-1] + [tag]
                    node_all += [int(row[4]), int(row[5])]

            # 刚臂：入 cons_rigid，取 ij 节点(列1/2)
            for eleTag in stageInfor[3]:
                rt = int(eleTag) - 999e6
                row = rigid_df.iloc[rigid_df['刚臂编号'].eq(rt).idxmax()].tolist()
                cons_rigid.loc[len(cons_rigid)] = row[:-1] + [tag]
                node_all += list({int(row[1]), int(row[2])})

            # 当前阶段所有新增节点（去重）→ cons_node，并补对应边界
            for node_i in set(node_all):
                row = node_df.iloc[node_df['节点编号'].eq(node_i).idxmax()].tolist()
                cons_node.loc[len(cons_node)] = row[:-1] + [tag]
                if boundary_df['边界节点编号'].eq(node_i).any():
                    brow = boundary_df.iloc[boundary_df['边界节点编号'].eq(node_i).idxmax()].tolist()
                    cons_boundary.loc[len(cons_boundary)] = brow[:-1] + [tag]

    def Formal_construction(self, z_T, y_T, z_stage, y_stage=None):
        """正装施工模拟。z_T/y_T：左/右塔索力；z_stage/y_stage：左/右塔施工阶段数。"""
        node_data = self.Bridge.nodeData.iloc[::, ::]
        ele_data = self.Bridge.eleData.iloc[::, ::]
        rigid_data = self.Bridge.rigidData.iloc[::, ::]
        boundary_data = self.Bridge.boundaryData.iloc[::, ::]
        cableTag_data = self.cableEle

        def __ApplyOrRelease_sp(timeSeries_tag=None, luckyNumber=531858121, ApplyOrRelease=True):
            """施工阶段模拟：将当前所有自由节点强制约束回原点(sp=0) / 释放（单元出生机制）"""
            if ApplyOrRelease == True:
                nodes_target = set(ops.getNodeTags()) - set(ops.getFixedNodes())
                ops.pattern('Plain', luckyNumber, timeSeries_tag)
                for node in nodes_target:
                    ops.sp(node, 1, 0); ops.sp(node, 2, 0); ops.sp(node, 3, 0)
            else:
                ops.remove('loadPattern', luckyNumber)

        # —— Phase1：倒拆得到左右塔各施工阶段的单元信息 ——
        grouped1 = self.DetachData.groupby('位置')
        z_data = grouped1.get_group('左塔')
        _, _, _, _, z_Formal_cons_infor = self.__Modeling('左塔', z_data.shape[0] - 1)
        y_data = grouped1.get_group('右塔')
        _, _, _, _, y_Formal_cons_infor = self.__Modeling('右塔', y_data.shape[0] - 1)

        # —— Phase2：建左右塔（无荷载）读索长，配对各索的 [初长, 索力] ——
        self.BridgeBuilder.elePatternLoad = False
        self.BridgeBuilder.initialize_fresh()
        self.BridgeBuilder.set_load_mode('无荷载')
        self.BridgeBuilder.build_stage('左塔', reset=True)
        self.BridgeBuilder.build_stage('右塔', reset=False)
        eleInformation2 = dict(self.BridgeBuilder.accumulated_eleInformation)

        cableTag_data1 = cableTag_data.groupby('位置2')
        z_cableTag_data, y_cableTag_data = cableTag_data1.get_group('左塔'), cableTag_data1.get_group('右塔')
        cableEle_lenAndT = {}
        for T_vec, cab_df in ((z_T, z_cableTag_data), (y_T, y_cableTag_data)):
            for Row in range(cab_df.shape[0]):
                for Column in range(1, cab_df.shape[1] - 1):
                    eleTag = cab_df.iloc[Row, Column]
                    cableEle_lenAndT[eleTag] = [eleInformation2[eleTag][0], T_vec[Row, 0]]

        # —— Phase3：构建各施工阶段的节点/单元/刚臂/边界表（左右塔共用 helper）——
        cons_node_data     = pd.DataFrame(columns=node_data.columns)
        cons_ele_data      = pd.DataFrame(columns=ele_data.columns)
        cons_rigid_data    = pd.DataFrame(columns=rigid_data.columns)
        cons_boundary_data = pd.DataFrame(columns=boundary_data.columns)

        for label, cons_infor in (('左塔', z_Formal_cons_infor), ('右塔', y_Formal_cons_infor)):
            g = lambda df: df.groupby('位置').get_group(label).reset_index(drop=True)
            self.__collectStageTables(cons_infor, g(ele_data), g(node_data), g(rigid_data), g(boundary_data),
                                      label, cons_ele_data, cons_node_data, cons_rigid_data, cons_boundary_data)

        # —— Phase4：建左右塔（仅荷载 + elePatternLoad，荷载随单元附着以便倒拆连荷载一起删）后倒拆至阶段0 ——
        self.BridgeBuilder.elePatternLoad = True
        self.BridgeBuilder.initialize_fresh()
        self.BridgeBuilder.build_stage('左塔', reset=True)
        self.BridgeBuilder.build_stage('右塔', reset=False)
        self.Bridge.FreeNodeCheck()
        self.Bridge.Load_control()
        self.Bridge.add_Inherent_node_load('dead')
        ops.analyze(1)
        ops.loadConst('-time', 0.0)

        # 供 Phase5 施加索力、Phase7 续用的计数器
        parameterTag_dic2 = dict(self.BridgeBuilder.accumulated_parameterTag_dic)
        eleWeightDict2    = dict(self.BridgeBuilder.accumulated_eleWeightDict)
        eleInformation2   = dict(self.BridgeBuilder.accumulated_eleInformation)
        matFlag2        = self.BridgeBuilder.current_mat_flag
        i_parameter2    = self.BridgeBuilder.current_param_tag
        current_gT_tag2 = self.BridgeBuilder.current_gT_tag

        for key, group in grouped1:  # 左右塔均倒拆至阶段0
            if key in ('左塔', '右塔'):
                for i_stage in range(1, group.shape[0]):
                    self.__deal(group.iloc[i_stage, 1], key, RemoveEleLoad=True)

        # —— Phase5：施加施工阶段0的索力 ——
        for tag_ele in ops.getEleTags():
            if ops.eleType(tag_ele) == 'Truss':
                T = cableEle_lenAndT[tag_ele][1]
                MatStr = eleInformation2[tag_ele][1]
                SecStr = eleInformation2[tag_ele][2]
                eleMatE = self.Bridge.secAll.sections[SecStr].get_A()
                eleSecA = self.Bridge.matAll.materials[MatStr].get_E()
                epsInitT = float(T) * 9806.65 / (eleSecA * eleMatE)
                ops.updateParameter(parameterTag_dic2[tag_ele][0], epsInitT)
        self.Bridge.add_nodeLoad(eleWeightDict2, elePatternLoad=True)
        ops.analyze(1)
        ops.loadConst('-time', 0.0)

        # —— Phase6：实例化正装施工用的新 Bridge ——
        Bridge_FormalConstruction = CableStayedArchBridge(self.addMat, self.addSec,
                                                          cons_node_data, cons_ele_data, cons_rigid_data, cons_boundary_data, self.fiberSecData,
                                                          self.Bridge.Inherent_node_load_data,
                                                          g_factor=1.00,
                                                          EigenValueAnalysis=True)
        if y_stage == None:  # 左右塔施工阶段数不一致时
            y_stage = z_stage

        # —— Phase7：正装施工（sp 约束下逐阶段“单元出生”），左右塔同步生长 ——
        timeSeries = 3
        parameterTag_dic2 = {}; nodeWeightDict2 = {}; eleWeightDict2 = {}; eleInformation2 = {}; section_dict2 = {}
        nodeCAll2 = []
        for z_stagei in tqdm(range(z_stage + 1), desc='左塔正装施工', bar_format='{l_bar}{bar} [{n_fmt}/{total_fmt}]'):
            if z_stagei == 0:  # 0号阶段直接输出
                continue
            addNewTimeSeries = (z_stagei == 1)

            # 强制当前自由节点回原点（非常重要：让新单元在未变形几何上出生）
            # 
            # self.Bridge.show_bridge(Amplification_factor=1, ele_label=True)
            # print('施加 强制约束 前：',ops.nodeDisp(11966))
            # print('施加 强制约束 前：',ops.eleResponse(11261, 'localForces'))
            __ApplyOrRelease_sp(timeSeries_tag=2, ApplyOrRelease=True)
            ops.analyze(1)
            ops.loadConst('-time', 0.0)
            # print('施加 强制约束 后：',ops.nodeDisp(11966))
            # print('施加 强制约束 后：',ops.eleResponse(11261, 'localForces'))

            struct1 = '左塔阶段{}'.format(z_stagei)
            struct2 = '右塔阶段{}'.format(z_stagei)

            # 左塔正装 + 索力
            Bridge_FormalConstruction.add_node(struct1)
            (parameterTag_dic2, nodeWeightDict2, eleWeightDict2, eleInformation2, matFlag2, i_parameter2, section_dict2, current_gT_tag2) = Bridge_FormalConstruction.add_element(struct1, timeSeries, matFlag2, i_parameter2, parameterTag_dic2, nodeWeightDict2, eleWeightDict2, eleInformation2, section_dict2, current_gT_tag2, DemolitionStage=False, elePatternLoad=True, addNewTimeSeries=addNewTimeSeries)
            Bridge_FormalConstruction.add_rigid(struct1)
            Bridge_FormalConstruction.add_boundary(struct1)
            Bridge_FormalConstruction.FreeNodeCheck()
            self.__updateCableForce(Bridge_FormalConstruction, z_Formal_cons_infor[z_stagei][2],
                                    cableEle_lenAndT, eleInformation2, parameterTag_dic2)

            # 右塔正装 + 索力
            Bridge_FormalConstruction.add_node(struct2)
            (parameterTag_dic2, nodeWeightDict2, eleWeightDict2, eleInformation2, matFlag2, i_parameter2, section_dict2, current_gT_tag2) = Bridge_FormalConstruction.add_element(struct2, int(timeSeries+1), matFlag2, i_parameter2, parameterTag_dic2, nodeWeightDict2, eleWeightDict2, eleInformation2, section_dict2, current_gT_tag2, DemolitionStage=False, elePatternLoad=True, addNewTimeSeries=addNewTimeSeries)
            Bridge_FormalConstruction.add_rigid(struct2)
            Bridge_FormalConstruction.add_boundary(struct2)
            Bridge_FormalConstruction.FreeNodeCheck()
            Bridge_FormalConstruction.add_Inherent_node_load('dead')
            self.__updateCableForce(Bridge_FormalConstruction, y_Formal_cons_infor[z_stagei][2],
                                    cableEle_lenAndT, eleInformation2, parameterTag_dic2)
            
            # 释放强制荷载，整体受力，状态更新
            __ApplyOrRelease_sp(timeSeries_tag=2, ApplyOrRelease=False)
            ops.analyze(1)
            ops.loadConst('-time', 0.0)
            # if z_stagei>=8:
            #     # print('释放 强制约束 后：',ops.nodeDisp(12009))
            #     print('释放 强制约束 后：',ops.eleResponse(10907, 'localForces'))
            # if z_stagei == z_stage:
            #     self.Bridge.show_bridge(Amplification_factor=1)
        
        ops.analyze(1)
        ops.loadConst('-time', 0.0)
        # self.Bridge.show_bridge(Amplification_factor=1)
        print('最大悬臂(嵌补段激活前)：', ops.nodeDisp(13122))

        # —— Phase8：添加嵌补段（纤维截面，按真实 A/Iy/Iz/J 搭建）——
        # 为什么走 DemolitionStage=False：纤维梁单元创建时以「当前变形后几何」为零应变参考态，
        # 一出世就没有内力，主拱的累积应力不被扰动 —— 正是「嵌补段在变形后间隙无应力合龙」。
        # 对照 DemolitionStage=True（ElasticTimoshenkoBeam）按节点参考坐标算应变，单元一出世
        # 就带 (L_cur−L0)/L0 的轴向错位，analyze 时释放，把主拱“踢”一下（实测合龙瞬间
        # 12486 轴力 534 kN、拱顶节点水平位移被拉回 1.02 mm）。
        # 注意：此处【不要】再叠 epsInit=(L0−L_cur)/L0 —— 单元出生态应变本来就是 0，
        # 再叠反而注入 E·A·epsInit 的假轴力（实测会让合龙后嵌补段弯矩由 ~900 虚增到 ~2500 kN·m）。
        # ShearFiber=True：嵌补段改用 forceBeamColumn + section Aggregator(Vy,Vz)，
        # 补回 dispBeamColumn 丢掉的剪切柔度（嵌补段只有 1992mm，剪切柔度占比很大）。
        # 该单元在 Phase8 时序下同样「出生态零应力」（实测 localForces 全 0）。
        parameterTag_dic4 = {}; nodeWeightDict4 = {}; eleWeightDict4 = {}; eleInformation4 = {}; section_dict4 = {}
        # self.Bridge.add_node(position='嵌补段')
        self.Bridge.add_element('嵌补段', 4536364, matFlag2, i_parameter2,
                                parameterTag_dic4, nodeWeightDict4, eleWeightDict4, eleInformation4, section_dict4,
                                current_gT_tag2, elePatternLoad=True, DemolitionStage=False, ShearFiber=True)
        # 如需研究「在设计几何上合龙」的方案，才调用下面这行：
        # self.Bridge.applyEmbeddedSegmentEpsInit(parameterTag_dic4)
        # self.Bridge.add_rigid(position='嵌补段')
        # self.Bridge.add_boundary(position='嵌补段')
        # print('最大悬臂(嵌补段激活后，但还没analyze)：', ops.nodeDisp(13122))
        # print('嵌补段出生态 12486 内力：', ops.eleResponse(12486, 'localForces'))
        # self.Bridge.FreeNodeCheck()

        # 【必须保留】loadConst 后若不给 LoadControl 0.0，analyze(1) 会再施加一级荷载，
        # 把刚合龙的主拱"踢"一下 —— 实测合龙瞬间 12486 由 ≈0 变成 1363 kN、My 2.94e8 N·mm，
        # 拱顶被拉走 3.42mm（-23.739 -> -27.162）。
        # ops.integrator('LoadControl', 0.0)
        ops.analyze(1)
        ops.loadConst('-time', 0.0)
        print('合龙但还没拆索：', ops.nodeDisp(13122))
        # self.Bridge.show_bridge(Amplification_factor=1)
        # print('合龙瞬间 12486 内力(localForces)：', ops.eleResponse(12486, 'localForces'))
        # 10923 10925
        # print('释放 强制约束 后：',ops.eleResponse(10923, 'localForces'))
        # print('释放 强制约束 后：',ops.eleResponse(10925, 'localForces'))
        
        # —— Phase9：拆除扣索/背索并施加上部荷载 ——
        for key, group in self.cableEle.groupby('位置2'):
            if key in ('左塔', '右塔'):
                for i_columnCable in tqdm(range(group.shape[1] - 2), desc='{} 的扣索、背索单元移除'.format(key), bar_format='{l_bar}{bar} [{n_fmt}/{total_fmt}]'):
                    for i_rowCable in range(group.shape[0]):
                        calbleEleTag_i = int(group.iloc[i_rowCable, i_columnCable + 1])
                        ops.remove('element', calbleEleTag_i)
                        ops.remove('loadPattern', calbleEleTag_i)
        self.Bridge.add_Inherent_node_load('up', Inherent_node_load_number=1955147)
        ops.analyze(1)
        ops.loadConst('-time', 0.0)
        print('合龙拆索后：', ops.nodeDisp(13122))
        # self.Bridge.show_bridge(Amplification_factor=1)

        return z_Formal_cons_infor, y_Formal_cons_infor, nodeCAll2
