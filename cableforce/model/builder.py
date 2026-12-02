# -*- coding: utf-8 -*-
"""分阶段建模驱动器 ``BridgeBuilder``。

把“裸拱 → 嵌补段 → 左塔 → 右塔”这类施工阶段序列封装成
``build_stage()/build_stages_sequence()``，并统一管理累积的单元自重、
初应变参数、节点质量与分析状态。下游 ``ArchTheoryDataExtraction`` 与
``TowerShapeControl`` 都建立在它之上。

依赖：``openseespy``。
"""

from __future__ import annotations

import numpy as np

from .._opensees import ops


class BridgeBuilder:
    def __init__(self, bridge_model, verbose=False, demolition_stage=False, elePatternLoad=False):
        """
        初始化 BridgeBuilder

        参数：
        - bridge_model：CableStayedArchBridge 实例
        - verbose：是否打印详细信息（默认 False）
        - demolition_stage：是否使用 Timoshenko 梁模式（仅影响嵌补段，默认 False）
        - elePatternLoad：是否在添加单元时直接应用荷载（默认 False）

        注意：模型初始化在首次调用 build_stage() 或 build_stages_sequence() 时执行
        """
        # 配置项（不随 reset 清零）
        self.bridge = bridge_model
        self.verbose = verbose
        self.demolition_stage = demolition_stage
        self.elePatternLoad = elePatternLoad

        self.is_model_initialized = False  # 模型是否已初始化

        # 建造 / 荷载 / 分析等累积状态（与 _initialize_model(reset=True) 共用同一套初值）
        self._reset_state()

    # ========== 状态管理 ==========

    def _reset_state(self):
        """
        重置所有建造 / 荷载 / 分析累积状态。

        由 __init__ 与 _initialize_model(reset=True) 共同调用，确保
        「首次构造」与「initialize_fresh() 重置」两条路径的初值永远一致——
        这是下游 ArchTheory / TowerShape 依赖的参数隔离语义的关键保障：
        新增任何 accumulated_* 字典时只需在此处补一行，二者自动同步。
        """
        # 阶段管理
        self.stages_built = []  # 已建造的阶段列表
        self.stage_info = {}    # 阶段信息字典 {stage_name: {ele_weight, param_tag, ...}}

        # 当前建造状态计数器
        self.current_mat_flag = 1
        self.current_param_tag = 1
        self.current_gT_tag = 1000

        # 荷载管理
        self.load_mode = '仅荷载'  # 无荷载 / 仅质量 / 仅荷载
        self.total_ele_weight_dict = {}  # 累积的单元自重
        self.stage_patterns = {}         # 阶段对应的荷载模式号

        # 跨阶段累积字典（用于保证当前模型的参数信息）
        self.accumulated_parameterTag_dic = {}  # 累积的初应应变参数
        self.accumulated_nodeWeightDict = {}    # 累积的节点自重
        self.accumulated_eleWeightDict = {}     # 累积的单元自重
        self.accumulated_eleInformation = {}    # 累积的单元信息
        self.accumulated_section_dict = {}      # 累积的截面信息
        self.accumulated_node_mass = {}         # 累积的节点质量（防止被覆盖）

        # 分析状态
        self.is_analyzed = False
        self.analysis_result = None

    # ========== 建模功能 ==========

    def _initialize_model(self, reset=False):
        """
        内部方法：初始化或更新模型空间

        参数：
        - reset：是否重置模型空间
            * True：清空旧模型，重新初始化分析空间，并重置所有累积状态
            * False：在已有模型上增建（模型已初始化时跳过初始化和状态重置）

        注意：
        - 首次调用时自动初始化，忽略 reset 参数
        - 模型已初始化且 reset=False 时，跳过初始化保持现有状态（继续增建）
        - 模型已初始化且 reset=True 时，清空模型并重置所有累积字典和计数器
        """
        # 若模型已初始化且不需要重置，则跳过初始化和状态重置（保留现有结构用于增建）
        if not reset and self.is_model_initialized:
            return

        # 清空旧模型
        if self.verbose:
            action = "重新初始化分析空间" if self.is_model_initialized else "初始化分析空间"
            print(f"[初始化] {action}...")

        self.bridge.basicDefinition()
        self.is_model_initialized = True

        # 当 reset=True 时，必须清零所有累积状态（参数隔离）
        if reset:
            if self.verbose:
                print("[初始化] 清空所有累积状态...")

            # 与 __init__ 共用同一套初值，杜绝两处维护不一致导致的状态残留
            self._reset_state()

        if self.verbose:
            print("[初始化] 模型空间初始化完成！\n")

    def initialize_fresh(self):
        """
        公开方法：强制清空并重新初始化模型空间

        用途：
        - 在同一 BridgeBuilder 实例中重新开始建模
        - 清空之前的所有建造历史、状态数据和分析结果
        - 重置所有编号计数器

        调用此方法后，可以从头开始构建新的独立模型

        注意：
        - 内部调用 _initialize_model(reset=True) 自动重置所有状态
        """
        if self.verbose:
            print("[重新初始化] 清空旧模型和所有历史数据...")

        # 清空 OpenSees 模型并自动重置所有累积状态
        self._initialize_model(reset=True)

        if self.verbose:
            print("[重新初始化] 完成！所有历史数据已清空\n")

    # ========== 建模功能 ==========

    def build_stage(self, stage_name, pattern_id=None, reset=False):
        """
        建造指定阶段

        参数：
        - stage_name：阶段名称（'仅裸拱'、'嵌补段'、'左塔'、'右塔' 等）
        - pattern_id：自定义荷载模式号（默认自动分配）
        - reset：是否重置模型空间（默认 False）
            * True：清空旧模型后新建
            * False：在已有模型上增建（默认，继续上一阶段）

        返回：
        - 阶段信息字典

        注意：
        - 首次调用自动初始化模型空间
        - reset=False（默认）：在已有模型上继续增建
        - reset=True：清空旧模型重新开始
        """
        # 初始化或重置模型空间（由 reset 参数控制）
        self._initialize_model(reset=reset)

        if self.verbose:
            print(f"[建造] 开始建造阶段: {stage_name}")

        # 自动分配荷载模式号
        if pattern_id is None:
            pattern_id = len(self.stages_built) + 1

        # 初始化该阶段的字典
        stage_info = {
            'name': stage_name,
            'pattern_id': pattern_id,
            'demolition': self.demolition_stage,
            'elePatternLoad': self.elePatternLoad,
            'parameterTag_dic': self.accumulated_parameterTag_dic.copy(),      # 继承累积参数
            'nodeWeightDict': self.accumulated_nodeWeightDict.copy(),          # 继承累积节点自重
            'eleWeightDict': self.accumulated_eleWeightDict.copy(),            # 继承累积单元自重
            'eleInformation': self.accumulated_eleInformation.copy(),          # 继承累积单元信息
            'section_dict': self.accumulated_section_dict.copy()               # 继承累积截面信息
        }

        # 添加节点
        self.bridge.add_node(position=stage_name)
        if self.verbose:
            print(f"  ✓ 节点添加完成")

        # 添加单元
        parameterTag_dic, nodeWeightDict, eleWeightDict, eleInformation, \
        matFlag, i_parameter, section_dict, gT_tag = \
            self.bridge.add_element(
                stage_name, pattern_id,
                self.current_mat_flag, self.current_param_tag,
                stage_info['parameterTag_dic'],
                stage_info['nodeWeightDict'],
                stage_info['eleWeightDict'],
                stage_info['eleInformation'],
                stage_info['section_dict'],
                self.current_gT_tag,
                elePatternLoad=self.elePatternLoad,
                DemolitionStage=self.demolition_stage
            )

        stage_info['parameterTag_dic'] = parameterTag_dic
        stage_info['nodeWeightDict'] = nodeWeightDict
        stage_info['eleWeightDict'] = eleWeightDict
        stage_info['eleInformation'] = eleInformation

        # 保存所有字典到全局累积状态（用于后续阶段和索力更新）
        self.accumulated_parameterTag_dic.update(parameterTag_dic)  # ← 累积，不是替换！
        self.accumulated_nodeWeightDict.update(nodeWeightDict)      # ← 累积，不是替换！
        self.accumulated_eleWeightDict.update(eleWeightDict)        # ← 累积，不是替换！
        self.accumulated_eleInformation.update(eleInformation)      # ← 累积，不是替换！
        self.accumulated_section_dict.update(stage_info['section_dict'])  # ← 累积，不是替换！

        # 更新全局计数器
        self.current_mat_flag = matFlag
        self.current_param_tag = i_parameter
        self.current_gT_tag = gT_tag

        if self.verbose:
            print(f"  ✓ 单元添加完成 ({len(eleWeightDict)} 个单元)")

        # 添加刚臂和边界条件
        self.bridge.add_rigid(position=stage_name)
        self.bridge.add_boundary(position=stage_name)
        if self.verbose:
            print(f"  ✓ 刚臂和边界条件完成")

        # 累积自重
        self.total_ele_weight_dict.update(eleWeightDict)

        # 记录阶段信息
        self.stages_built.append(stage_name)
        self.stage_info[stage_name] = stage_info
        self.stage_patterns[stage_name] = pattern_id

        if self.verbose:
            print(f"[完成] 阶段 {stage_name} 建造完成\n")

        return stage_info

    def build_stages_sequence(self, stage_sequence, reset=False):
        """
        批量建造多个阶段

        参数：
        - stage_sequence：阶段列表，如 ['仅裸拱', '嵌补段', '左塔', '右塔']
        - reset：是否重置模型空间（默认 False）
            * True：清空旧模型后新建
            * False：在已有模型上增建（默认，继续上一阶段）

        注意：
        - demolition_stage 和 elePatternLoad 使用初始化时设置的全局参数
        - 首次调用自动初始化模型空间
        - reset=False（默认）：第一阶段也在已有模型上增建；后续阶段自动继续增建
        - reset=True：第一阶段清空旧模型重新开始；后续阶段自动继续增建

        返回：
        - 最后一个阶段的信息字典（包含所有累积的数据）
        """
        result = None
        for i, stage in enumerate(stage_sequence):
            # 只在第一个阶段应用 reset 参数，后续阶段自动继续增建（reset=False）
            should_reset = reset if i == 0 else False
            result = self.build_stage(stage, reset=should_reset)

        return result

    # ========== 荷载模式控制 ==========

    def set_load_mode(self, mode):
        """
        设置荷载模式

        参数：
        - mode：'无荷载' / '仅质量' / '仅荷载' / '荷载+质量'

        模式说明：
        - '无荷载'：不添加任何荷载和质量（用于几何和约束检查）
        - '仅质量'：只添加质量矩阵，不添加节点荷载（用于动力分析）
        - '仅荷载'：只添加节点荷载，不添加质量矩阵（用于静力分析）
        - '荷载+质量'：既添加节点荷载又添加质量矩阵（用于非线性或耦合分析）
        """
        valid_modes = ['无荷载', '仅质量', '仅荷载', '荷载+质量']
        if mode not in valid_modes:
            raise ValueError(f"荷载模式必须是以下之一：{valid_modes}")

        self.load_mode = mode
        if self.verbose:
            print(f"[设置] 荷载模式已设置为: {mode}")

    def _apply_loads(self):
        """
        应用荷载和质量，根据 load_mode 控制添加行为
        """
        # 处理无荷载模式
        if self.load_mode == '无荷载':
            if self.verbose:
                print("[荷载] 无荷载模式：跳过所有荷载和质量")
            return

        if self.verbose:
            print(f"[荷载] 应用 {self.load_mode}...")

        # 检查是否需要调用 add_nodeLoad（第2套逻辑）
        need_add_nodeLoad = any(
            not stage_info.get('elePatternLoad', False)
            for stage_info in self.stage_info.values()
        )

        if not need_add_nodeLoad:
            return

        # 根据模式决定添加什么
        apply_load = self.load_mode in ['仅荷载', '荷载+质量']
        apply_mass = self.load_mode in ['仅质量', '荷载+质量']

        # 控制质量添加（通过修改 EigenValueAnalysis 标志）
        original_eigen = self.bridge.EigenValueAnalysis
        self.bridge.EigenValueAnalysis = apply_mass

        # 一次性添加所有单元的荷载和/或质量
        self.bridge.add_nodeLoad(
            self.accumulated_eleWeightDict,
            elePatternLoad=not apply_load,
            patternTag=1000000
        )

        # 恢复原始设置
        self.bridge.EigenValueAnalysis = original_eigen

        # 打印完成信息
        if self.verbose:
            if apply_load:
                print(f"  ✓ 节点荷载已添加")
            if apply_mass:
                print(f"  ✓ 节点质量已添加")

    # ========== 分析执行 ==========

    def run_analysis(self):
        """
        执行完整的分析流程

        流程：
        1. 删除孤立节点
        2. 配置求解器参数
        3. 应用荷载和质量
        4. 执行静力分析
        """
        if self.verbose:
            print("[分析] 开始执行分析流程...\n")

        # 删除孤立节点
        self.bridge.FreeNodeCheck()

        # 配置求解器
        self.bridge.Load_control()

        # 应用荷载
        self._apply_loads()

        # 执行静力分析
        ops.analyze(1)
        self.is_analyzed = True

        if self.verbose:
            print("[分析] 分析完成！\n")

    # ========== 辅助方法 ==========

    def get_stages_built(self):
        """获取已建造的阶段列表"""
        return self.stages_built.copy()

    def get_stage_info(self, stage_name):
        """获取指定阶段的详细信息"""
        return self.stage_info.get(stage_name, None)

    def summary(self):
        """
        打印建模过程的总结信息

        包括：已建造阶段、荷载模式、分析状态等
        """
        print("\n" + "="*60)
        print("【桥梁建模总结】")
        print("="*60)

        print(f"\n【已建造阶段】")
        for i, stage in enumerate(self.stages_built, 1):
            stage_info = self.stage_info[stage]
            n_ele = len(stage_info['eleWeightDict'])

            # 仅对嵌补段显示处理方式
            if '嵌补段' in stage:
                processing_mode = '（Timoshenko）' if stage_info['demolition'] else '（纤维截面）'
                print(f"  {i}. {stage:12s} {processing_mode:8s} | 单元数: {n_ele:3d}")
            else:
                print(f"  {i}. {stage:12s} | 单元数: {n_ele:3d}")

        print(f"\n【荷载配置】")
        print(f"  模式: {self.load_mode}")
        print(f"  累积单元数: {len(self.total_ele_weight_dict)}")
        print(f"  总自重: {sum(self.total_ele_weight_dict.values()):.2f}")

        print(f"\n【分析状态】")
        print(f"  已分析: {'是' if self.is_analyzed else '否'}")
        print(f"  当前材料编号: {self.current_mat_flag}")
        print(f"  当前参数编号: {self.current_param_tag}")

        print("\n" + "="*60 + "\n")

    # ========== 参数化分析方法 ==========

    def apply_parameter_update(self, element_tags, strain_values):
        """
        应用初应变参数更新（用于索力或强制变形）

        参数：
        - element_tags：单元标签列表
        - strain_values：对应的初应变值列表

        使用场景：
        - 索力计算：cable_force / (A * E) 转换为应变
        - 强制变形：位移 / 长度 转换为应变
        """
        if len(element_tags) != len(strain_values):
            raise ValueError(f"单元标签数({len(element_tags)}) 与应变值数({len(strain_values)}) 不匹配")

        for ele_tag, strain in zip(element_tags, strain_values):
            if ele_tag not in self.accumulated_parameterTag_dic:
                if self.verbose:
                    print(f"[警告] 单元 {ele_tag} 未在参数字典中找到，跳过")
                continue

            param_tag, param_info = self.accumulated_parameterTag_dic[ele_tag]
            ops.updateParameter(param_tag, strain)

            if self.verbose:
                print(f"  ✓ 单元 {ele_tag} 参数更新: {strain:.6e}")

    def parametric_analyze(self, param_iterations, param_function, extract_function):
        """
        参数化分析循环：对每个参数迭代运行分析并提取结果

        参数：
        - param_iterations：迭代列表（每项是 {element_tags, strain_values} 或其他格式）
        - param_function：参数处理函数 f(iteration) -> (element_tags, strain_values)
        - extract_function：结果提取函数 f() -> result_data，在 analyze 后调用

        返回：
        - 结果列表（每项对应一个迭代的提取结果）

        示例：
            def param_func(iteration):
                ele_tags = iteration['elements']
                strains = iteration['strains']
                return ele_tags, strains

            def extract_func():
                return ops.nodeDisp(node_id)[2]  # 提取Z位移

            results = builder.parametric_analyze(
                param_iterations=[...],
                param_function=param_func,
                extract_function=extract_func
            )
        """
        results = []

        for i, iteration in enumerate(param_iterations):
            # 解析参数
            ele_tags, strain_values = param_function(iteration)

            # 应用参数更新
            self.apply_parameter_update(ele_tags, strain_values)

            # 执行分析
            ops.analyze(1)
            if self.verbose:
                print(f"  [迭代 {i+1}/{len(param_iterations)}] 分析完成")

            # 提取结果
            result = extract_function()
            results.append(result)

            # 固化位移（为下一迭代做准备）
            ops.loadConst('-time', 0.0)

        return results

    def run_parametric_analysis(self, param_setup, load_mode='无荷载'):
        """
        一体化参数化分析：建造模型 → 初始分析 → 参数化循环 → 提取结果

        参数：
        - param_setup：参数化设置字典，包含：
            - 'stages'：阶段列表
            - 'param_iterations'：参数迭代列表
            - 'param_function'：参数处理函数
            - 'extract_function'：结果提取函数
        - load_mode：荷载模式（默认 '无荷载'，适用于影响矩阵）

        返回：
        - 参数化分析结果列表

        示例：见 ArchTheoryDataExtraction.C1Calc 的新实现
        """
        # 建造模型
        self.set_load_mode(load_mode)
        self.build_stages_sequence(param_setup['stages'])
        self.run_analysis()

        if self.verbose:
            print(f"[参数化分析] 初始模型建造完成，进入循环迭代\n")

        # 执行参数化循环
        results = self.parametric_analyze(
            param_setup['param_iterations'],
            param_setup['param_function'],
            param_setup['extract_function']
        )

        return results

    # ========== 快速建模方法 ==========

    def quick_build(self, stages, mode='仅荷载', run_analysis=False, print_summary=False, reset=False):
        """
        快速建模和分析方法

        一次性完成建造、设置荷载模式、执行分析和打印总结

        参数：
        - stages：阶段列表，如 ['仅裸拱', '嵌补段', '左塔', '右塔']
        - mode：荷载模式（'无荷载' / '仅质量' / '仅荷载' / '荷载+质量'，默认 '仅荷载'）
        - run_analysis：是否执行分析（默认 False）
        - print_summary：是否打印总结（默认 False）
        - reset：是否重置模型空间（默认 False）
            * True：清空旧模型后新建
            * False：在已有模型上增建（默认，继续上一阶段）

        注意：
        - demolition_stage 和 elePatternLoad 使用初始化时设置的全局参数

        返回：
        - 最后一个阶段的信息字典
        """
        # 建造所有阶段
        result = self.build_stages_sequence(stages, reset=reset)

        # 设置荷载模式
        self.set_load_mode(mode)

        # 执行分析（如果需要）
        if run_analysis:
            self.run_analysis()

        # 打印总结（如果需要）
        if print_summary:
            self.summary()

        return result
