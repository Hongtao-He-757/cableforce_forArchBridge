# -*- coding: utf-8 -*-
"""主拱-扣塔一体化有限元模型（OpenSeesPy）。

``CableStayedArchBridge`` 负责按建模参数表搭建斜拉扣挂拱桥模型：
节点/单元/刚臂/边界/纤维截面/初应变/自重/施工阶段荷载，并提供
变形、单元响应、可视化数据等读取接口。

依赖：``openseespy``。可视化方法 ``show_bridge`` 需要可选的 ``pyvista``。
"""

from __future__ import annotations

import colorsys
import math
import random

import numpy as np

from .._opensees import ops


class CableStayedArchBridge():
    def __init__(self, matData, secData,
                 nodeData, eleData, rigidData, boundaryData, fiberSecData,
                 Inherent_node_load_data,  # 由赋值的方式输入数据的原因：后面很多代码需要改，这样的方式后面的代码就可以不变了
                 g_factor=1.0,
                 EigenValueAnalysis=None, variableCrossSection=False, verbose=False):
        # 要求输入的数据都是DataFrame数据格式
        self.matAll = matData  # matData为一个实例化的类对象，里面包含各材料信息
        self.secAll = secData  # secData为一个实例化的类对象，里面包含各截面信息
        
        self.nodeData = nodeData
        self.eleData = eleData
        self.rigidData = rigidData
        self.boundaryData = boundaryData
        self.fiberSecData = fiberSecData
        self.Inherent_node_load_data = Inherent_node_load_data

        # self.pattern_tag = pattern_tag  # 荷载标号
        self.EigenValueAnalysis = EigenValueAnalysis
        self.g_factor = g_factor
        self.verbose = verbose

        self._fiber_sec_cache = self._build_fiber_section_cache()

        # 刚臂单元参数
        self.RIGID_TAG_OFFSET = 999e6
        self.RIGID_STIFFNESS = 1e9
        self.RIGID_SECTION_AREA = 1e8

        # 可视化参数
        self.COLOR_SAT_MIN = 0.6
        self.COLOR_SAT_MAX = 1.0
        self.COLOR_LIGHT_MIN = 0.1
        self.COLOR_LIGHT_MAX = 0.5
        self.DEFORMATION_SCALE_FACTOR = 0.1

        # 节点荷载参数
        self.HALF_WEIGHT_FACTOR = 0.5   # 自重分配因子（均匀分配到两端节点）
        self.GRAVITY_CONSTANT = 9806    # 重力加速度常数（N-mm-kg-s 系统）
        self.LOAD_SIGN = -1             # 荷载符号（竖直向下为负）

    def _build_fiber_section_cache(self):
        """前置构建纤维截面参数缓存，避免重复搜索"""
        cache = {}
        for i in range(len(self.fiberSecData)):
            secTag = int(self.fiberSecData.iloc[i, 0])
            D = float(self.fiberSecData.iloc[i, 2].split('=')[-1])
            tw = float(self.fiberSecData.iloc[i, 3].split('=')[-1])
            cache[secTag] = (D, tw)
        return cache

    def _calculate_element_length(self, i_node, j_node):
        """计算单元长度和方向向量"""
        i_coords = ops.nodeCoord(i_node)
        j_coords = ops.nodeCoord(j_node)
        list_vector = [ic - jc for ic, jc in zip(i_coords, j_coords)]
        length = math.sqrt(sum((ic - jc)**2 for ic, jc in zip(i_coords, j_coords)))
        return length, list_vector

    def _vector_rotation_transformation(self, Rotation_axis, variable, int_theta):
        """使用 Rodriguez 公式实现向量旋转，与 MIDAS 保持一致"""
        Rotation_axis = np.array(Rotation_axis)
        variable = np.array(variable)
        theta = np.radians(-1 * int_theta)
        k = Rotation_axis / np.linalg.norm(Rotation_axis)

        K = np.array([
            [0, -k[2], k[1]],
            [k[2], 0, -k[0]],
            [-k[1], k[0], 0]
        ])

        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        R = cos_theta * np.eye(3) + sin_theta * K + (1 - cos_theta) * np.outer(k, k)

        v_rotated = np.dot(R, variable)
        v_rotated = [0 if abs(i) < 0.00001 else i for i in list(v_rotated)]
        return v_rotated

    def _determine_transform_flags(self, ele_xVector, eleTag=None):
        """确定坐标转换参数"""
        if ele_xVector[0] == 0 and ele_xVector[1] == 0:
            if ele_xVector[2] == 0 and eleTag:
                if self.verbose:
                    print(f'存在0长单元！单元为 {eleTag} (对该0长单元vecxz向量默认取全局x轴，如果有特殊需求请删除单元后更改)')
            return 2, np.array([1, 0, 0])
        else:
            return 1, np.array([0, 0, 1])

    # 嵌补段「带剪切」方案的 Aggregator 截面标签 = 纤维截面标签 + 该偏移
    # （纤维截面占用 eleSecTag 本身，Aggregator 另开一段标签空间避免撞号）
    SHEAR_AGG_TAG_BASE = 800000

    def _create_equivalent_fiber_section(self, secTag, StrainMatTag, G, J, A, Iy, Iz, ny=2, nz=2):
        """按真实截面特性 (A/Iy/Iz/J) 搭建「等效纤维截面」。

        为什么要按真实截面搭：`ElasticTimoshenkoBeam` 没有材料层，装不下初应变；只要走
        纤维截面，A/Iy/Iz/J 就必须与真实截面一致，否则嵌补段刚度（进而合龙后主拱受力）
        整体偏掉。原来的 `_create_circle_section` 正栽在这里——按 D=1400/tw=34 的圆环切出
        A≈1.46e5、Iz≈3.4e10，而真实截面 A=4.51e6、Iz=3.92e13（差 ~31 倍与 ~1150 倍）。

        做法：纤维按 ny×nz 均匀网格对称分布于 ±y0、±z0，单根面积 a = A/(ny·nz)。
            A  = Σa
            Iz = Σa·y_i² = A·y0²·(ny+1)/(3(ny-1))
            Iy = Σa·z_i² = A·z0²·(nz+1)/(3(nz-1))
        反解 y0、z0 即可让三个量都精确相等（Iyz=0 由对称性自动满足）；
        扭转刚度由 -GJ 直接给定，与纤维布置无关。

        注：dispBeamColumn 不传递剪切变形（本版 openseespy 中 fiber 截面的 -shear 选项
        实测静默失效），Avy/Avz 无法在此表达：本项目 L≈1992mm 的嵌补段，
        z 向柔度比真实 Timoshenko 单元小约 2.6 倍、y 向小约 29 倍。
        """
        a = A / (ny * nz)
        y0 = math.sqrt(3.0 * Iz * (ny - 1) / (A * (ny + 1))) if ny > 1 else 0.0
        z0 = math.sqrt(3.0 * Iy * (nz - 1) / (A * (nz + 1))) if nz > 1 else 0.0
        ys = [-y0 + 2 * y0 * i / (ny - 1) for i in range(ny)] if ny > 1 else [0.0]
        zs = [-z0 + 2 * z0 * j / (nz - 1) for j in range(nz)] if nz > 1 else [0.0]

        ops.section('Fiber', secTag, '-GJ', float(G) * float(J))
        for y in ys:
            for z in zs:
                ops.fiber(y, z, a, StrainMatTag)
        ops.beamIntegration('Lobatto', secTag, secTag, 4)
        return secTag

    def applyEmbeddedSegmentEpsInit(self, parameterTag_dic, eleTags=None, verbose=True):
        """嵌补段初应变 epsInit = (L0 − L_cur)/L0 —— **仅在需要人为预应变时调用**。

        L0    ：单元参考长度（节点参考坐标之差，即建单元时的应力自由长度）
        L_cur ：计入两端节点当前位移后的实际间隙（变形后间隙）

        适用场合：单元是在【未变形几何】上建立的（例如 ArchTheoryDataExtraction.C1Calc
        里先建裸拱+嵌补段、再做无荷载分析，参考态位移为零），此时单元自身应变为 0，
        用 epsInit 人为给一个初应变即可得到「单位合龙调整量」的影响矩阵。

        不要用在 Phase8：那里的纤维嵌补段是在已变形的最大悬臂几何上建立的，
        单元创建时就以该几何为零应变参考态（实测出生态轴力 ~1e-7 N），本身已经
        「无应力出生」；再叠 epsInit 反而注入 E·A·epsInit 的假轴力。

        返回 {eleTag: (L0, L_cur, epsInit)}，便于核对。
        """
        if eleTags is None:
            eleTags = list(parameterTag_dic.keys())

        info = {}
        for eleTag in eleTags:
            if eleTag not in parameterTag_dic:
                continue
            node_i, node_j = ops.eleNodes(eleTag)[:2]
            crds_i, crds_j = ops.nodeCoord(node_i), ops.nodeCoord(node_j)
            disp_i, disp_j = ops.nodeDisp(node_i), ops.nodeDisp(node_j)

            vector = [cj - ci for ci, cj in zip(crds_i, crds_j)]
            delta = [dj - di for di, dj in zip(disp_i[:3], disp_j[:3])]
            L0 = math.sqrt(sum(c * c for c in vector))
            L_cur = math.sqrt(sum((vector[k] + delta[k]) ** 2 for k in range(3)))

            epsInit = (L0 - L_cur) / L0
            ops.updateParameter(parameterTag_dic[eleTag][0], epsInit)
            info[eleTag] = (L0, L_cur, epsInit)
            if verbose:
                print('    嵌补段 {}: L0={:.4f} L_cur={:.4f} epsInit={:.6e}'.format(eleTag, L0, L_cur, epsInit))
        return info
        
        
    def basicDefinition(self):  # 定义基本建模空间
        ops.wipe()  # 清除以往计算数据
        # print('默认单位为：="N-mm-kg-s"')
        # print('已清除以往计算数据')
        # print('开始模型建立')
        ops.model('basic', '-ndm', 3, '-ndf', 6)  # 定义模型计算空间
        # print('模型空间: 3维6自由度')
        ops.geomTransf('Linear', 1, 0, 0, 1)
        ops.geomTransf('Linear', 2, 1, 0, 0)

    def add_node(self, position):
        grouped = self.nodeData.groupby('位置')
        try:
            iData = grouped.get_group(position)
        except KeyError:
            if self.verbose:
                print(f'在节点表中无 {position} 这一部分！当前有：{list(grouped.groups.keys())}')
            return

        existed_nodes = set(ops.getNodeTags())

        for i in range(len(iData)):
            nodeTag = int(iData.iloc[i, 0])
            if nodeTag not in existed_nodes:
                nodeCoordX = float(iData.iloc[i, 1])
                nodeCoordY = float(iData.iloc[i, 2])
                nodeCoordZ = float(iData.iloc[i, 3])
                ops.node(nodeTag, nodeCoordX, nodeCoordY, nodeCoordZ)
                existed_nodes.add(nodeTag)

    def add_element(self,
                    position, timeSeries_tag, mat_flag, parameter,
                    parameterTag_dic, nodeWeightDict, eleWeightDict, eleInformation, section_dict,
                    current_gT_tag=1000, elePatternLoad=False, DemolitionStage=False, addNewTimeSeries=True,
                    ShearFiber=False):
        """添加结构单元（梁、拉索、纤维截面等）"""
        if addNewTimeSeries:
            ops.timeSeries('Linear', timeSeries_tag)

        grouped = self.eleData.groupby('位置')
        try:
            iData = grouped.get_group(position)
        except KeyError:
            if self.verbose:
                print(f'在单元表中无 {position} 这一部分！当前有：{list(grouped.groups.keys())}')
            return parameterTag_dic, nodeWeightDict, eleWeightDict, eleInformation, mat_flag, parameter, section_dict, current_gT_tag

        matFlag = mat_flag

        for i in range(len(iData)):
            eleTag = int(iData.iloc[i, 0])
            eleMatTag = int(iData.iloc[i, 1])
            eleSecTag = int(iData.iloc[i, 2])
            eleMat = self.matAll.materials[f'mat_{eleMatTag}']
            eleSec = self.secAll.sections[f'sec_{eleSecTag}']
            angle = int(iData.iloc[i, 3])
            eleNode_I = int(iData.iloc[i, 4])
            eleNode_J = int(iData.iloc[i, 5])

            eleLength, ele_xVector = self._calculate_element_length(eleNode_I, eleNode_J)
            eleInformation[eleTag] = [eleLength, f'mat_{eleMatTag}', f'sec_{eleSecTag}']

            transFlag, vexz = self._determine_transform_flags(ele_xVector, eleTag)
            
            if position == '嵌补段' and DemolitionStage == False:
                current_vexz = self._vector_rotation_transformation(ele_xVector, vexz, angle)
                ops.geomTransf('Linear', current_gT_tag, current_vexz[0], current_vexz[1], current_vexz[2])
                if eleSecTag not in section_dict:
                    ops.uniaxialMaterial('Elastic', matFlag, eleMat.get_E())
                    ops.uniaxialMaterial('InitStrainMaterial', matFlag + 1, matFlag, 0)
                    self._create_equivalent_fiber_section(
                        eleSecTag, matFlag + 1, eleMat.get_G(), eleSec.get_Jx(),
                        eleSec.get_A(), eleSec.get_Iy(), eleSec.get_Iz())
                    section_dict[eleSecTag] = matFlag + 1
                    matFlag += 2
                    if ShearFiber:
                        # 剪切弹簧：刚度必须取 G·Av（不是 G）。实测短悬臂端部挠度
                        # 与解析值 P L^3/(3EI) + P L/(G Av) 完全吻合。
                        ops.uniaxialMaterial('Elastic', matFlag, eleMat.get_G() * eleSec.get_Avy())
                        ops.uniaxialMaterial('Elastic', matFlag + 1, eleMat.get_G() * eleSec.get_Avz())
                        # 【不要】加 'T'：纤维截面自带的 -GJ 已提供扭转刚度，Aggregator 的 T
                        # 是并联叠加，实测加了之后扭转角翻倍（5.86e-4 -> 1.17e-3）。
                        ops.section('Aggregator', eleSecTag + self.SHEAR_AGG_TAG_BASE,
                                    matFlag, 'Vy', matFlag + 1, 'Vz', '-section', eleSecTag)
                        ops.beamIntegration('Lobatto', eleSecTag + self.SHEAR_AGG_TAG_BASE,
                                            eleSecTag + self.SHEAR_AGG_TAG_BASE, 3)
                        matFlag += 2
                if ShearFiber:
                    # 剪切柔度只有 forceBeamColumn 真正用得上：
                    # dispBeamColumn 会【静默忽略】Aggregator 的 Vy/Vz（实测挠度与纯弯一模一样）。
                    ops.element('forceBeamColumn', eleTag, eleNode_I, eleNode_J,
                                current_gT_tag, eleSecTag + self.SHEAR_AGG_TAG_BASE)
                else:
                    ops.element('dispBeamColumn', eleTag, eleNode_I, eleNode_J, current_gT_tag, eleSecTag)
                    # epsInit 参数化只在「dispBeamColumn + 直接挂纤维截面」这一种组合下有效：
                    # Aggregator 会挡掉材料查找（实测报 no objects were able to identify
                    # parameter），forceBeamColumn 同样不支持。故 ShearFiber=True 时不建参数。
                    ops.parameter(parameter, 'element', eleTag, 'material', section_dict[eleSecTag], 'epsInit')
                    parameterTag_dic[eleTag] = [parameter, 0]
                    parameter += 1
                current_gT_tag += 1
            else:
                if eleMat.get_matName() == 'Cable':
                    ops.uniaxialMaterial('Elastic', matFlag, eleMat.get_E())
                    ops.uniaxialMaterial('InitStrainMaterial', matFlag + 1, matFlag, 0)
                    parameterTag_dic[eleTag] = [parameter, 0]
                    ops.element('Truss', eleTag, eleNode_I, eleNode_J, eleSec.get_A(), matFlag + 1)
                    ops.parameter(parameter, 'element', eleTag, 'material', 'epsInit')
                    # ops.parameter(parameter+100000, 'element', eleTag, 'material', matFlag, 'E')  # 后续拆索用
                    matFlag += 2
                    parameter += 1

                elif angle == 0:
                    ops.element("ElasticTimoshenkoBeam", eleTag, eleNode_I, eleNode_J, eleMat.get_E(), eleMat.get_G(),
                               eleSec.get_A(), eleSec.get_Jx(), eleSec.get_Iy(), eleSec.get_Iz(), eleSec.get_Avy(), eleSec.get_Avz(), transFlag)

                elif angle != 0:
                    current_vexz = self._vector_rotation_transformation(ele_xVector, vexz, angle)
                    ops.geomTransf('Linear', current_gT_tag, current_vexz[0], current_vexz[1], current_vexz[2])
                    ops.element("ElasticTimoshenkoBeam", eleTag, eleNode_I, eleNode_J, eleMat.get_E(), eleMat.get_G(),
                               eleSec.get_A(), eleSec.get_Jx(), eleSec.get_Iy(), eleSec.get_Iz(), eleSec.get_Avy(), eleSec.get_Avz(), current_gT_tag)
                    current_gT_tag += 1

            # if eleMat.get_matName() != 'Cable':
            # midas中没有添加索单元的自重及质量
            halfWeight = 0.5 * eleLength * eleMat.get_UnitWeight() * eleSec.get_A() * self.g_factor
            eleWeightDict[eleTag] = halfWeight * 2

            nodeWeightDict[eleNode_I] = nodeWeightDict.get(eleNode_I, 0) + halfWeight
            nodeWeightDict[eleNode_J] = nodeWeightDict.get(eleNode_J, 0) + halfWeight

            # if elePatternLoad and eleMat.get_matName() != 'Cable':
            if elePatternLoad:
                ops.pattern('Plain', eleTag, timeSeries_tag)
                ops.load(eleNode_I, 0, 0, -1 * halfWeight, 0, 0, 0)
                ops.load(eleNode_J, 0, 0, -1 * halfWeight, 0, 0, 0)

        # 返回6个参数
        # parameterTag_dic：包含索单元Parameter信息的字典，key为单元号，值为由对应的parameter号和初始应变组成
        # nodeWeightDict：包含节点质量对应的自重信息的字典，key为节点号，值为节点质量对应的自重（已经对节点质量进行了精确划分，不存在重复添加或者遗漏、覆盖）
        # eleWeightDict：包含单元质量对应的自重信息的字典，key为单元号，值为单元总质量对应的自重
        # eleInformation：单元细部信息的字典，key为单元号，值为列表，包含'单元号，对应的材料字符（如mat_1），对应的截面字符(如sec_1'
        # matFlag：为当前添加单元用到的最大的材料编号（这个材料编号已经被使用，在添加其他部分的时候，要再+1）
        # （造成材料号要+1的原因：在创建具有初始应力的材料时，要预先创建一个材料）
        # parameter：为当前用到的最大的parameter号（这个号在后面添加单元时可直接使用）
        return parameterTag_dic, nodeWeightDict, eleWeightDict, eleInformation, matFlag, parameter, section_dict, current_gT_tag

    def add_eleInitStrain(self, position, UmatFlag, MatTag_EmbeddedSegment, parameter, parameterTag_dic):
        '''
        这里通过Truss单元添加嵌补段初应变的方式，其有效性还有待进一步验证（拆索成拱后的效果）
        '''
        # 针对嵌补段进行初始应变添加的函数
        # 主要针对嵌补段的单元的添加
        # parameterTag_dic = {}  # 将是索的单元的编号及对应设置的ParameterTag数据保存
        grouped = self.eleData.groupby('位置')
        positionTag = grouped.groups.keys()
        ops.uniaxialMaterial('Elastic', UmatFlag, self.matAll.materials['mat_{}'.format(MatTag_EmbeddedSegment)].get_E())
        if position in positionTag:  # 判断输入的position参数是否在里面
            for key, group in grouped:  # 遍历各部分，根据对应的部分进行添加
                if position == key:
                    iData = group
                    for i in range(iData.shape[0]):
                        eleTag = int(iData.iloc[i, 0])
                        # eleMat = self.matAll.materials['mat_' + str(int(iData.iloc[i, 1]))]
                        eleSec = self.secAll.sections['sec_' + str(int(iData.iloc[i, 2]))]
                        eleNodei = int(iData.iloc[i, 4])
                        eleNodej = int(iData.iloc[i, 5])
                        ops.uniaxialMaterial('InitStrainMaterial', UmatFlag+1, UmatFlag, 0)
                        ops.element('Truss', eleTag, eleNodei, eleNodej, eleSec.get_A(), UmatFlag+1)
                        
                        ops.parameter(parameter, 'element', eleTag, 'material', 'epsInit')
                        parameterTag_dic[eleTag] = [parameter, 0]
                        UmatFlag += 1; parameter += 1
                        # print('    单元 {} 已存在！此处不进行重复添加。'.format(eleTag))
                    # print('当前添加的部分为：{} 初始应变单元，共有{}个初始应变单元，最大单元编号为{}。'.format(position, iData.shape[0], iData.iloc[:, 0].max()))
                    break
                else:
                    continue
        elif position not in positionTag:
            # print('当前添加的部分为：{} 初始应变单元。'.format(position))
            # print('    在单元表格中无 {} 这一部分！故无添加初始应变单元！'.format(position), '当前单元表格具有的position参数为：{}'.format(positionTag))
            pass
        return parameterTag_dic, UmatFlag+1, parameter
    
    def add_rigid(self, position):
        """添加刚臂单元"""
        grouped = self.rigidData.groupby('位置')
        try:
            iData = grouped.get_group(position)
        except KeyError:
            if self.verbose:
                print(f'在刚臂表中无 {position} 这一部分！当前有：{list(grouped.groups.keys())}')
            return

        existed_elements = set(ops.getEleTags())

        for i in range(iData.shape[0]):
            rigidTag = int(iData.iloc[i, 0]) + self.RIGID_TAG_OFFSET
            rigidNodei = int(iData.iloc[i, 1])
            rigidNodej = int(iData.iloc[i, 2])

            eleLength, ele_xVector = self._calculate_element_length(rigidNodei, rigidNodej)
            transFlag, _ = self._determine_transform_flags(ele_xVector, rigidTag)

            if rigidTag not in existed_elements:
                ops.element('elasticBeamColumn', int(rigidTag), rigidNodei, rigidNodej,
                           self.RIGID_SECTION_AREA, self.RIGID_STIFFNESS,
                           self.RIGID_STIFFNESS, self.RIGID_STIFFNESS,
                           self.RIGID_STIFFNESS, self.RIGID_STIFFNESS, transFlag)
    
    def add_boundary(self, position):
        """添加边界条件"""
        grouped = self.boundaryData.groupby('位置')
        try:
            iData = grouped.get_group(position)
        except KeyError:
            if self.verbose:
                print(f'在边界表中无 {position} 这一部分！当前有：{list(grouped.groups.keys())}')
            return

        fixed_nodes = set(ops.getFixedNodes())

        for i in range(iData.shape[0]):
            Tag = int(iData.iloc[i, 0])
            if Tag not in fixed_nodes:
                Dx = int(iData.iloc[i, 1])
                Dy = int(iData.iloc[i, 2])
                Dz = int(iData.iloc[i, 3])
                Rx = int(iData.iloc[i, 4])
                Ry = int(iData.iloc[i, 5])
                Rz = int(iData.iloc[i, 6])
                ops.fix(Tag, Dx, Dy, Dz, Rx, Ry, Rz)
                fixed_nodes.add(Tag)
            
    def FreeNodeCheck(self):
        """删除模型中未被单元使用的孤立节点"""
        currentNodeTag = ops.getNodeTags()
        currentEleTag = ops.getEleTags()

        # 优化 #3：集合推导式收集单元中的所有节点
        ele_node_set = {node for eleTag in currentEleTag for node in ops.eleNodes(eleTag)}

        # 优化 #1：集合差运算找出自由节点
        free_nodes = set(currentNodeTag) - ele_node_set
        for node in free_nodes:
            ops.remove('node', node)

    def add_nodeLoad(self, eleWeightDict, elePatternLoad=False, patternTag=1548900000):
        """添加节点荷载和质量"""
        current_ele_tags = set(ops.getEleTags())
        ops.pattern('Plain', patternTag, 1)
        valid_eles = current_ele_tags & set(eleWeightDict.keys())

        nodes_in_currentEle = {}
        for ele_i in valid_eles:
            eleNodes = ops.eleNodes(ele_i)
            # 优化 #1：使用参数化的常数
            halfEleWeight = self.HALF_WEIGHT_FACTOR * float(eleWeightDict[ele_i])
            for node_i in eleNodes:
                nodes_in_currentEle[node_i] = nodes_in_currentEle.get(node_i, 0) + halfEleWeight

        # 优化 #2：分离的荷载添加逻辑
        if not elePatternLoad:
            for node_i, nodei_load in nodes_in_currentEle.items():
                ops.load(node_i, 0, 0, self.LOAD_SIGN * nodei_load, 0, 0, 0)

        # 优化 #2：分离的质量添加逻辑
        if self.EigenValueAnalysis:
            for node_i, nodei_load in nodes_in_currentEle.items():
                nodeWeight = nodei_load / self.GRAVITY_CONSTANT
                ops.mass(node_i, nodeWeight, nodeWeight, nodeWeight, 0, 0, 0)

        return patternTag + 1

    def add_massInCurrentModel(self, eleWeightDict):
        """从单元自重计算节点质量"""
        eleInCurrentModel = ops.getEleTags()

        # 优化 #4：集合求交获取有效单元
        valid_eles = set(eleInCurrentModel) & set(eleWeightDict.keys())

        nodeMass = {}
        # 优化 #1：直接遍历替代 range
        for eleTag in valid_eles:
            eleNodeij = ops.eleNodes(eleTag)
            # 优化 #3：使用参数化常数
            halfEleWeight = self.HALF_WEIGHT_FACTOR * float(eleWeightDict[eleTag]) / self.GRAVITY_CONSTANT

            # 优化 #2：使用 dict.get() 简化
            for node in eleNodeij:
                nodeMass[node] = nodeMass.get(node, 0) + halfEleWeight

        # 优化 #5：消除多余转换
        for node, mass_value in nodeMass.items():
            ops.mass(node, mass_value, mass_value, mass_value, 0, 0, 0)
    
    def Load_control(self):
        ops.system('BandGeneral')  # 无变截面的时候
        ops.constraints('Transformation')
        ops.test('NormDispIncr', 1.0e-5, 40)
        ops.algorithm('Newton')
        ops.numberer('RCM')
        ops.integrator('LoadControl', 1)
        ops.analysis('Static')

    def add_Inherent_node_load(self, load_name, Inherent_node_load_number=1955145):
        """
        固有节点荷载：不包括模型中的临时荷载，而是当结构施工完后需常存的荷载，包括二期恒载、建模时施加的附加荷载
        思路：将之前囊括上一阶段的固有节点荷载的pattern去除，然后重新添加pattern，并通过节点是否存在于现有的模型，来重新添加至当前的模型
        （固有节点荷载一般是节点存在即添加，所以这里是通过节点是否存在来间接添加固有节点荷载）
        """
        # 优化 #1：Early return 检查空数据
        if self.Inherent_node_load_data.empty:
            if self.verbose:
                print('无固有节点荷载！！！')
            return

        grouped = self.Inherent_node_load_data.groupby('位置')
        load_names = grouped.groups.keys()

        # 优化 #2：消除冗余 elif
        if load_name not in load_names:
            if self.verbose:
                print('附加荷载里面没有 {} 的集合，请检查并核对！'.format(load_name))
            return

        # 优化 #3：Pattern 管理简化
        PatternTags = ops.getPatterns()
        if Inherent_node_load_number in PatternTags:
            ops.remove('loadPattern', Inherent_node_load_number)
        ops.pattern('Plain', Inherent_node_load_number, 1)

        nodeTags = ops.getNodeTags()
        Inherent_node_load = grouped.get_group(load_name)
        applied_part = Inherent_node_load[Inherent_node_load['节点'].isin(nodeTags)]

        # 优化 #6：Early return 展平嵌套
        if applied_part.empty:
            if self.verbose:
                print("当前阶段无 {} 节点荷载添加".format(load_name))
            return

        # 优化 #4：数据提取简化
        for i in range(len(applied_part)):
            node_i = int(applied_part.iloc[i, 0])
            load_i = float(applied_part.iloc[i, 3])
            ops.load(node_i, 0, 0, load_i, 0, 0, 0)

    def _generate_vivid_colors(self, elesType, randomSeed=46):
        """生成鲜艳颜色字典"""
        random.seed(randomSeed)
        colors = {}
        for i, ele_type in enumerate(elesType):
            hue = i / len(elesType)
            saturation = random.uniform(self.COLOR_SAT_MIN, self.COLOR_SAT_MAX)
            lightness = random.uniform(self.COLOR_LIGHT_MIN, self.COLOR_LIGHT_MAX)
            r, g, b = colorsys.hls_to_rgb(hue, lightness, saturation)
            r, g, b = int(r * 255), int(g * 255), int(b * 255)
            colors[ele_type] = "#{:02X}{:02X}{:02X}".format(r, g, b)
        return colors

    def _judge_is_analyze(self):
        """判断模型是否进行分析"""
        num_nodes = ops.getNodeTags()
        sample_size = min(20, len(num_nodes))
        selected_nodes = random.sample(num_nodes, sample_size)
        for node in selected_nodes:
            if any(ops.nodeDisp(node)[:3]):
                if self.verbose:
                    print("模型已经进行分析")
                return True
        if self.verbose:
            print("模型没有进行分析")
        return False

    def _obtain_deformation_parameters(self, nodeCoordlist_all, nodesTag_all):
        """
        计算变形参数：缩放因子和可视化范围（只获取 alpha，性能优化版本）

        参数：
        - nodeCoordlist_all：所有节点坐标列表
        - nodesTag_all：所有节点标签

        返回：
        - alpha：变形缩放因子
        - LimitRange：可视化范围
        """
        if not self._judge_is_analyze():
            if self.verbose:
                print("无位移！请检查！！！")
            return None, None

        # 计算几何范围
        nodeCoord_all = np.array(nodeCoordlist_all)
        minNodeCoord = np.min(nodeCoord_all, axis=0)
        maxNodeCoord = np.max(nodeCoord_all, axis=0)

        space = (maxNodeCoord - minNodeCoord) / 15
        minNodeCoord = minNodeCoord - 2 * space
        maxNodeCoord = maxNodeCoord + 2 * space
        LimitRange = [minNodeCoord[0], maxNodeCoord[0], minNodeCoord[1], maxNodeCoord[1], minNodeCoord[2], maxNodeCoord[2]]

        # 计算缩放因子
        deformation_all = np.array([ops.nodeDisp(nodei)[:3] for nodei in nodesTag_all])
        Euclidean_MaxDisplacement = np.max(np.sqrt(np.sum(np.square(deformation_all), axis=1)))
        alpha = (np.max(maxNodeCoord - minNodeCoord) / Euclidean_MaxDisplacement) * self.DEFORMATION_SCALE_FACTOR

        return alpha, LimitRange

    def _data_for_PyvistaView(self, randomSeed=46, amplification=None):
        """提取可视化所需的数据（点、按类型分组的单元、颜色、缩放因子）。

        参数
        ----
        randomSeed : int
            自动配色的随机种子，同一种子得到同一套颜色。
        amplification : float, optional
            变形缩放因子。``None`` 时按模型尺寸与最大位移自适应；
            给定数值则覆盖自适应结果（``show_bridge`` 的手动模式）。

        返回
        ----
        (points, all_data_for_model, colors, alpha)
            模型未分析（无位移）时返回四个 ``None``。
        """
        nodesTag_all = ops.getNodeTags()
        ElesTag_all = ops.getEleTags()
        fixed_nodes_set = set(ops.getFixedNodes())
        unfixed_nodes = [node for node in nodesTag_all if node not in fixed_nodes_set]

        elesType = ['rigid'] + sorted(set(ops.eleType(ele) for ele in ElesTag_all if ops.eleType(ele) != 'rigid'))
        all_DataForPyvista = {ele_type: [] for ele_type in elesType}

        colors = self._generate_vivid_colors(elesType, randomSeed)

        all_node_coords = {node: ops.nodeCoord(node) for node in nodesTag_all}
        nodeCoordDict_all = {node: i for i, node in enumerate(nodesTag_all)}
        nodeCoordlist_all = [all_node_coords[node] for node in nodesTag_all]
        nodeCoord_fixed = [all_node_coords[node] for node in nodesTag_all if node in fixed_nodes_set]
        nodeCoord_unfixed = [all_node_coords[node] for node in unfixed_nodes]

        for eleTag in ElesTag_all:
            eleType_current = ops.eleType(eleTag)
            ele_nodes = ops.eleNodes(eleTag)
            node_I, node_J = nodeCoordDict_all[ele_nodes[0]], nodeCoordDict_all[ele_nodes[1]]
            ele_data = [2, node_I, node_J]

            if eleTag >= self.RIGID_TAG_OFFSET:
                all_DataForPyvista['rigid'].append(ele_data)
            elif eleType_current in all_DataForPyvista:
                all_DataForPyvista[eleType_current].append(ele_data)
            else:
                raise ValueError(f"Unknown element type: {eleType_current}")

        # 优化：使用类方法获取 alpha 和 LimitRange
        alpha, LimitRange = self._obtain_deformation_parameters(nodeCoordlist_all, nodesTag_all)

        if alpha is None:
            return None, None, None, None

        if amplification is not None:   # 手动指定缩放因子
            alpha = float(amplification)

        # 计算可视化数据（使用已获得的 alpha）
        nodeCoord_all = np.array(nodeCoordlist_all)
        deformation_all = np.array([ops.nodeDisp(nodei)[:3] for nodei in nodesTag_all])
        Euclidean_scalars = np.sqrt(np.sum(np.square(deformation_all), axis=1))
        deformation_pointCoord = nodeCoord_all + deformation_all * alpha

        all_DataForPyvista["颜色缩放（全局）"] = Euclidean_scalars
        all_DataForPyvista["变形缩放后的节点坐标"] = deformation_pointCoord

        points_coord = {
            'all_nodes': nodeCoordlist_all,
            'fixed_nodes': nodeCoord_fixed,
            'unfixed_nodes': nodeCoord_unfixed,
            'node_tags': nodesTag_all,
        }

        return points_coord, all_DataForPyvista, colors, alpha


    def apply_cable_force(self, MainTower, Z_T, ControlCableEle_data, parameterTag_dic, eleInformation):
        # eleTruss_tag = ControlCableEle_data.groupby('位置2').get_group(MainTower)
        eleTruss_tag = ControlCableEle_data

        mapping = dict(zip(eleTruss_tag.iloc[:, 1:3].values.flatten(), eleTruss_tag.iloc[:, 0].repeat(2)))

        for eleTag, eleInf in eleInformation.items():
            eleMat = eleInf[1]
            eleMatName = self.matAll.materials[eleMat].name
            if eleMatName == "Cable":
                Cable_T = Z_T[int(mapping[eleTag]-1)][0]
                
                SecStr = eleInformation[eleTag][-1]
                MatStr = eleInformation[eleTag][-2]
                SecA = self.secAll.sections[SecStr].get_A()
                MatE = self.matAll.materials[MatStr].get_E()
                epsInit = Cable_T * 9806.65 / (SecA * MatE)
                
                ops.updateParameter(parameterTag_dic[eleTag][0], epsInit)
    
    def show_bridge(self, Amplification_factor=None, node_label=False,
                    outline=False, show_undeformed=False):
        """交互式显示当前模型（需要可选的 ``pyvista`` / ``vtk``）。

        参数
        ----
        Amplification_factor : float, optional
            变形缩放因子。``None``（默认）按模型尺寸与最大位移自适应；
            给定数值则按该系数放大位移。
        node_label : bool
            是否标注节点号（节点数很多时会很密）。
        outline : bool
            是否显示外包框与网格。
        show_undeformed : bool
            变形视图下是否叠加灰色未变形轮廓。

        依赖：``pip install pyvista vtk``（或 ``pip install -e .[viz]``）。
        """
        # 延迟导入：没有 pyvista 时也不影响建模与求解
        from ..viz.opensees_vis import PyvistaModelDisplay

        points, mesh_data, colors, alpha = self._data_for_PyvistaView(
            amplification=Amplification_factor)
        if points is None:
            if self.verbose:
                print("无法计算自适应变形缩放因子，模型可能未进行分析")
            return

        if self.verbose:
            print(f"变形缩放因子：{alpha:.2f}")

        with PyvistaModelDisplay(
                points, mesh_data, colors, alpha,
                point_size=8, line_width=3, theme="document",
                show_outline=outline, show_text=True,
                show_undeformed=show_undeformed,
                node_label=node_label) as displayer:
            displayer.show()
