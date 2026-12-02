# -*- coding: utf-8 -*-
import numpy as np

class SectionStressAnalyzer:
    def __init__(self, file_path=None):
        """
        初始化截面应力分析器
        
        参数:
        file_path: 包含节点坐标和截面特性的文本文件路径
        """
        # 如果提供了文件路径，则从文件导入数据
        if file_path:
            self._load_data_from_file(file_path)
        else:
            # 默认使用原有的硬编码值（仅作为后备）
            self._initialize_with_default_values()
        
        # 计算平均壁厚
        self.average_perimeter = (self.Peri_O + self.Peri_I) / 2  # 平均周长 mm
        self.wall_thickness = self.A / self.average_perimeter  # 平均壁厚 mm
        
        # 计算闭口截面的中心线面积（用于扭矩引起的剪应力计算）
        self.A_center = self._calculate_centerline_area()
    
    def _load_data_from_file(self, file_path):
        """
        从文本文件加载节点坐标和截面特性数据
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 清理行，移除空行和首尾空格
        lines = [line.strip() for line in lines if line.strip()]
        
        # 解析外圈节点坐标
        outer_start_idx = lines.index('外圈节点坐标：') + 1
        self.outer_nodes = []
        # 动态读取外圈节点，直到遇到下一个标记
        for i in range(outer_start_idx, len(lines)):
            if lines[i] in ['内圈节点坐标：', '该截面特性：']:
                break
            parts = lines[i].split()
            if len(parts) >= 2:
                self.outer_nodes.append([float(parts[0]), float(parts[1])])
        self.outer_nodes = np.array(self.outer_nodes)
        
        # 解析内圈节点坐标
        inner_start_idx = lines.index('内圈节点坐标：') + 1
        self.inner_nodes = []
        # 动态读取内圈节点，直到遇到下一个标记
        for i in range(inner_start_idx, len(lines)):
            if lines[i] == '该截面特性：':
                break
            parts = lines[i].split()
            if len(parts) >= 2:
                self.inner_nodes.append([float(parts[0]), float(parts[1])])
        self.inner_nodes = np.array(self.inner_nodes)
        
        # 解析截面特性
        section_start_idx = lines.index('该截面特性：') + 1
        section_data = {}
        for i in range(section_start_idx, len(lines)):
            parts = lines[i].split()
            if len(parts) >= 2:
                key = parts[0]
                value = float(parts[1])
                section_data[key] = value
        
        # 赋值截面特性
        self.A = section_data['面积']  # 面积 mm²
        self.Asy = section_data['Asy']  # Asy mm²
        self.Asz = section_data['Asz']  # Asz mm²
        self.Ixx = section_data['Ixx']  # Ixx mm⁴ (极惯性矩)
        self.Iyy = section_data['Iyy']  # Iyy mm⁴ (绕y轴的惯性矩)
        self.Izz = section_data['Izz']  # Izz mm⁴ (绕z轴的惯性矩)
        self.Cyp = section_data['Cyp']  # y正向边缘距离 mm
        self.Cym = section_data['Cym']  # y负向边缘距离 mm
        self.Czp = section_data['Czp']  # z正向边缘距离 mm
        self.Czm = section_data['Czm']  # z负向边缘距离 mm
        self.Qyb = section_data['Qyb']  # mm²
        self.Qzb = section_data['Qzb']  # mm²
        self.Peri_O = section_data['Peri:O']  # 外周长 mm
        self.Peri_I = section_data['Peri:I']  # 内周长 mm
        self.centroid_y = section_data['Cent:y']  # 形心y坐标
        self.centroid_z = section_data['Cent:z']  # 形心z坐标
    
    def _initialize_with_default_values(self):
        """
        使用默认的硬编码值初始化（仅作为后备）
        """
        # 外圈节点坐标
        self.outer_nodes = np.array([
            [-3500.0000000000000, 1600.0000000000000],
            [-3500.0000000000000, -1600.0000000000000],
            [-3100.0000000000000, -2000.0000000000000],
            [3100.0000000000000, -2000.0000000000000],
            [3500.0000000000000, -1600.0000000000000],
            [3500.0000000000000, 1600.0000000000000],
            [3100.0000000000000, 2000.0000000000000],
            [-3100.0000000000000, 2000.0000000000000]
        ])
        
        # 内圈节点坐标
        self.inner_nodes = np.array([
            [-3150.0000000000000, 1200.0000000000000],
            [-2750.0000000000000, 1600.0000000000000],
            [2750.0000000000000, 1600.0000000000000],
            [3150.0000000000000, 1200.0000000000000],
            [3150.0000000000000, -1200.0000000000000],
            [2750.0000000000000, -1600.0000000000000],
            [-2750.0000000000000, -1600.0000000000000],
            [-3150.0000000000000, -1200.0000000000000]
        ])
        
        # 截面特性值
        self.A = 7.84000e+06  # 面积 mm²
        self.Asy = 5.01148e+06  # Asy mm²
        self.Asz = 2.06806e+06  # Asz mm²
        self.Iyy = 1.97035e+13  # Iyy mm⁴ (绕y轴的惯性矩)
        self.Izz = 4.69392e+13  # Izz mm⁴ (绕z轴的惯性矩)
        self.Ixx = 4.61674e+13  # Ixx mm⁴ (极惯性矩)
        
        # 形心位置
        self.centroid_y = 0.0000  # 形心y坐标
        self.centroid_z = 0.0000  # 形心z坐标
        
        # 边缘距离
        self.Cyp = 3500.0000  # y正向边缘距离 mm
        self.Cym = 3500.0000  # y负向边缘距离 mm
        self.Czp = 2000.0000  # z正向边缘距离 mm
        self.Czm = 2000.0000  # z负向边缘距离 mm
        
        # 静矩
        self.Qyb = 8388571.4286  # mm²
        self.Qzb = 10710000.0000  # mm²
        
        # 周长
        self.Peri_O = 2.10627e+04  # 外周长 mm
        self.Peri_I = 1.80627e+04  # 内周长 mm
        
        # 计算平均壁厚
        self.average_perimeter = (self.Peri_O + self.Peri_I) / 2  # 平均周长 mm
        self.wall_thickness = self.A / self.average_perimeter  # 平均壁厚 mm
        
        # 计算闭口截面的中心线面积（用于扭矩引起的剪应力计算）
        self.A_center = self._calculate_centerline_area()
        
    def _calculate_centerline_area(self):
        """
        计算中心线面积（用于扭矩引起的剪应力计算）
        使用Shoelace公式计算多边形面积
        """
        # 创建中心线节点（内外圈平均）
        center_nodes = (self.outer_nodes + self.inner_nodes) / 2
        
        # 使用Shoelace公式计算面积
        x = center_nodes[:, 0]
        y = center_nodes[:, 1]
        
        area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        return area
    
    def calculate_normal_stress(self, N, My, Mz, y, z):
        """
        计算截面任意点的正应力σ_x
        
        参数:
        N: 轴力 (N)，拉为正，压为负
        My: 绕y轴的弯矩 (N·mm)
        Mz: 绕z轴的弯矩 (N·mm)
        y, z: 计算点的坐标 (mm)
        
        返回:
        sigma_x: 正应力 (MPa)，拉为正，压为负
        """
        # 计算点相对于形心的坐标
        y_rel = y - self.centroid_y
        z_rel = z - self.centroid_z
        
        # 计算正应力公式: σ_x = N/A + My*z/Iyy + Mz*y/Izz
        # 注意: 这里的My和Mz方向遵循右手法则
        sigma_x = (N / self.A) + (My * z_rel / self.Iyy) + (Mz * y_rel / self.Izz)
        
        # 注意：计算中单位已经是N/mm² (MPa)
        return sigma_x
    
    def calculate_shear_stress(self, Vy, Vz, T, y, z):
        """
        计算截面任意点的剪应力τ_xy和τ_xz
        
        参数:
        Vy: y方向剪力 (N)
        Vz: z方向剪力 (N)
        T: 扭矩 (N·mm)
        y, z: 计算点的坐标 (mm)
        
        返回:
        tau_xy, tau_xz: 剪应力分量 (MPa)
        """
        # 计算点相对于形心的坐标
        y_rel = y - self.centroid_y
        z_rel = z - self.centroid_z
        
        # ==================== 1. 剪力引起的剪应力 ====================
        # 简化处理：使用给定的静矩值
        # 实际工程中需要根据具体位置计算静矩Q
        
        # 剪力引起的剪应力 (简化公式)
        tau_xy_V = Vz * self.Qzb / (self.Izz * self.wall_thickness)
        tau_xz_V = Vy * self.Qyb / (self.Iyy * self.wall_thickness)
        
        # ==================== 2. 扭矩引起的剪应力 ====================
        # 闭口薄壁截面：τ_T = T/(2A_center*t)
        tau_T_magnitude = T / (2 * self.A_center * self.wall_thickness)
        
        # 计算扭矩引起的剪应力方向
        # 扭矩引起的剪应力沿壁厚方向，方向与壁切线方向一致
        r = np.sqrt(y_rel**2 + z_rel**2)
        
        if r > 0:
            # 扭矩引起的剪应力方向垂直于半径方向
            tau_xy_T = -tau_T_magnitude * z_rel / r  # τ_xy分量
            tau_xz_T = tau_T_magnitude * y_rel / r   # τ_xz分量
        else:
            tau_xy_T = 0
            tau_xz_T = 0
        
        # ==================== 3. 组合剪应力 ====================
        # 剪力引起的剪应力和扭矩引起的剪应力叠加
        tau_xy = tau_xy_V + tau_xy_T
        tau_xz = tau_xz_V + tau_xz_T
        
        # 注意：计算中单位已经是N/mm² (MPa)
        return tau_xy, tau_xz
    
    def calculate_principal_stresses(self, N, Vy, Vz, My, Mz, T, y, z):
        """
        计算截面任意点的主应力
        
        参数:
        N: 轴力 (N)，拉为正，压为负
        Vy: y方向剪力 (N)
        Vz: z方向剪力 (N)
        My: 绕y轴的弯矩 (N·mm)
        Mz: 绕z轴的弯矩 (N·mm)
        T: 扭矩 (N·mm)
        y: 计算点的y坐标 (mm)
        z: 计算点的z坐标 (mm)
        
        返回:
        sigma_1, sigma_2, sigma_3: 主应力 (MPa)
        """
        # 计算正应力
        sigma_x = self.calculate_normal_stress(N, My, Mz, y, z)
        
        # 计算剪应力
        tau_xy, tau_xz = self.calculate_shear_stress(Vy, Vz, T, y, z)
        
        # 计算合剪应力
        tau = np.sqrt(tau_xy**2 + tau_xz**2)
        
        # 对于薄壁截面，假设σ_y=σ_z=0，计算主应力
        # 根据平面应力状态公式
        sigma_avg = sigma_x / 2
        R = np.sqrt((sigma_x / 2)**2 + tau**2)
        
        # 计算主应力
        # 根据平面应力状态公式，主应力为：
        # σ₁,₂ = σ_avg ± R
        # 其中 σ_avg = σ_x / 2, R = √[(σ_x/2)² + τ²]
        sigma_1 = sigma_avg + R  # 最大主应力
        sigma_2 = sigma_avg - R  # 最小主应力
        sigma_3 = 0  # 平面应力状态，第三主应力为0
        return sigma_1, sigma_2, sigma_3
    
    def calculate_von_mises_stress(self, N, Vy, Vz, My, Mz, T, y, z):
        """
        计算截面任意点的等效应力（von Mises应力）
        
        参数:
        N: 轴力 (N)，拉为正，压为负
        Vy: y方向剪力 (N)
        Vz: z方向剪力 (N)
        My: 绕y轴的弯矩 (N·mm)
        Mz: 绕z轴的弯矩 (N·mm)
        T: 扭矩 (N·mm)
        y: 计算点的y坐标 (mm)
        z: 计算点的z坐标 (mm)
        
        返回:
        sigma_vm: von Mises等效应力 (MPa)
        """
        # 计算主应力
        sigma_1, sigma_2, sigma_3 = self.calculate_principal_stresses(N, Vy, Vz, My, Mz, T, y, z)
        
        # 计算von Mises应力
        sigma_vm = np.sqrt(0.5 * ((sigma_1 - sigma_2)**2 + 
                                   (sigma_2 - sigma_3)**2 + 
                                   (sigma_3 - sigma_1)**2))
        
        return sigma_vm
    
    def find_principal_stress(self, N, Vy, Vz, My, Mz, T, num_points=100, stress_type='max'):
        """
        寻找截面上的最大或最小主应力
        
        参数:
        N, Vy, Vz, My, Mz, T: 内力分量
        num_points: 沿周长方向取点数量
        stress_type: 'max' 表示寻找最大主应力，'min' 表示寻找最小主应力
        
        返回:
        stress_info: 主应力信息字典
        """
        # 1. 收集所有边缘节点（最外缘节点）
        # 外圈节点是最外缘节点，直接使用
        outer_edge_nodes = self.outer_nodes
        # 内圈节点也是边缘节点
        inner_edge_nodes = self.inner_nodes
        
        # 2. 在截面边缘均匀取点（补充节点）
        edge_points = []
        
        # 外圈边缘均匀取点
        for i in range(len(outer_edge_nodes)):
            start = outer_edge_nodes[i]
            end = outer_edge_nodes[(i + 1) % len(outer_edge_nodes)]
            
            # 计算每段需要取的点数
            points_per_segment = max(1, num_points // len(outer_edge_nodes))
            for j in range(points_per_segment):
                t = j / points_per_segment
                point = start + t * (end - start)
                edge_points.append(point)
        
        # 内圈边缘均匀取点
        for i in range(len(inner_edge_nodes)):
            start = inner_edge_nodes[i]
            end = inner_edge_nodes[(i + 1) % len(inner_edge_nodes)]
            
            # 计算每段需要取的点数
            points_per_segment = max(1, num_points // len(inner_edge_nodes))
            for j in range(points_per_segment):
                t = j / points_per_segment
                point = start + t * (end - start)
                edge_points.append(point)
        
        # 3. 合并所有需要计算的点（确保最外缘节点包含在内）
        # 将numpy数组转换为元组以便去重
        all_points = set()
        
        # 添加最外缘节点（外圈和内圈的实际节点）
        for point in outer_edge_nodes:
            all_points.add(tuple(point))
        for point in inner_edge_nodes:
            all_points.add(tuple(point))
        
        # 添加均匀取点的结果
        for point in edge_points:
            all_points.add(tuple(point))
        
        # 4. 计算所有点的主应力
        if stress_type == 'max':
            extreme_sigma = -1e9
            compare_func = lambda x, y: x > y
            stress_key = 'max_principal_stress'
        else:  # 'min'
            extreme_sigma = 1e9
            compare_func = lambda x, y: x < y
            stress_key = 'min_principal_stress'
        
        extreme_sigma_point = None
        stress_info = {}
        
        for y, z in all_points:
            # 计算主应力
            sigma_1, sigma_2, sigma_3 = self.calculate_principal_stresses(N, Vy, Vz, My, Mz, T, y, z)
            
            # 选择要比较的主应力
            if stress_type == 'max':
                current_sigma = sigma_1  # 最大主应力
            else:
                # 按照用户要求：对于一个点内的σ₁、σ₂、σ₃，只取绝对值大于0.000001的值来比较
                # 然后取里面的最小值，如果都小于0.000001，则取这三个值的最小值
                valid_stresses = [sig for sig in [sigma_1, sigma_2, sigma_3] if abs(sig) > 0.000001]
                if valid_stresses:
                    current_sigma = min(valid_stresses)
                else:
                    current_sigma = min(sigma_1, sigma_2, sigma_3)
            
            # 更新极端主应力
            if compare_func(current_sigma, extreme_sigma):
                extreme_sigma = current_sigma
                extreme_sigma_point = (y, z)
                
                # 保存详细信息
                sigma_x = self.calculate_normal_stress(N, My, Mz, y, z)
                tau_xy, tau_xz = self.calculate_shear_stress(Vy, Vz, T, y, z)
                sigma_vm = self.calculate_von_mises_stress(N, Vy, Vz, My, Mz, T, y, z)
                
                stress_info = {
                    stress_key: extreme_sigma,
                    'location': (y, z),
                    'sigma_x': sigma_x,
                    'tau_xy': tau_xy,
                    'tau_xz': tau_xz,
                    'principal_stresses': (sigma_1, sigma_2, sigma_3),
                    'von_mises_stress': sigma_vm
                }
        
        return stress_info
    
    def find_max_tensile_stress(self, N, Vy, Vz, My, Mz, T, num_points=100):
        """
        寻找截面上的最大拉应力（兼容旧版本）
        
        参数:
        N, Vy, Vz, My, Mz, T: 内力分量
        num_points: 沿周长方向取点数量
        
        返回:
        max_sigma_info: 最大拉应力信息字典
        """
        return self.find_principal_stress(N, Vy, Vz, My, Mz, T, num_points, stress_type='max')
    
    def _identify_corner_points(self, nodes, suffix=''):
        """
        智能识别角点（四边形或八边形）并添加相应标记
        
        参数:
        nodes: 节点坐标数组
        suffix: 角点名称后缀（如'_out'或'_in'）
        
        返回:
        corners: 识别出的角点字典
        """
        corners = {}
        ys = nodes[:, 0]
        zs = nodes[:, 1]
        
        # 计算理想角点坐标
        y_min, y_max = np.min(ys), np.max(ys)
        z_min, z_max = np.min(zs), np.max(zs)
        
        # 定义理想角点
        ideal_corners = {
            f'upLeft{suffix}': (y_min, z_max),
            f'upRight{suffix}': (y_max, z_max),
            f'downLeft{suffix}': (y_min, z_min),
            f'downRight{suffix}': (y_max, z_min)
        }
        
        # 识别角点（智能判断四边形或八边形）
        for corner_name, (ideal_y, ideal_z) in ideal_corners.items():
            # 找到距离理想角点最近的两个实际节点
            distances = np.sqrt((ys - ideal_y)**2 + (zs - ideal_z)**2)
            # 对距离进行排序，获取最近的两个点的索引
            closest_indices = np.argsort(distances)[:2]
            
            # 检查这两个点是否真的是两个不同的角点（八边形的情况）
            # 如果第二个点的距离远大于第一个点的距离，说明可能是四边形
            if distances[closest_indices[1]] > 2 * distances[closest_indices[0]]:
                # 四边形的情况：只保留最近的一个点
                closest_point = (ys[closest_indices[0]], zs[closest_indices[0]])
                corners[corner_name] = closest_point
            else:
                # 八边形的情况：保留两个点并根据到中心线的距离排序
                # 计算这两个点到中心线的距离
                points = [(ys[idx], zs[idx]) for idx in closest_indices]
                center_distances = [np.sqrt(y**2 + z**2) for y, z in points]
                
                # 根据距离中心线的远近排序，更远的为_1，更近的为_2
                if center_distances[0] > center_distances[1]:
                    farther_point = points[0]
                    closer_point = points[1]
                else:
                    farther_point = points[1]
                    closer_point = points[0]
                
                # 存储两个角点
                corners[corner_name] = farther_point  # 更远离中心线的点设为主要角点
                corners[f"{corner_name}_1"] = farther_point  # 明确标记为更远离中心线的点
                corners[f"{corner_name}_2"] = closer_point  # 明确标记为更近中心线的点
            
            # 简化名称映射（不带后缀）
            if suffix:
                simple_name = corner_name.replace(suffix, '')
                corners[simple_name] = corners[corner_name]
        
        return corners
    
    def get_corner_points(self):
        """
        识别截面的角点坐标并添加标记
        
        返回:
        corners: 包含角点坐标和标记的字典
        corner_mapping: 角点标记映射关系字典
        """
        corners = {}
        corner_mapping = {}
        
        # 使用统一方法识别外圈角点
        outer_corners = self._identify_corner_points(self.outer_nodes, '_out')
        corners.update(outer_corners)
        
        # 使用统一方法识别内圈角点（与外圈保持一致的智能判断逻辑）
        inner_corners = self._identify_corner_points(self.inner_nodes, '_in')
        corners.update(inner_corners)
        
        # 创建完整的角点标记映射关系
        base_corners = ['upLeft', 'upRight', 'downLeft', 'downRight']
        base_numbers = ['1', '2', '3', '4']
        
        for corner, num in zip(base_corners, base_numbers):
            # 基础映射
            corner_mapping.update({
                corner: num,
                num: corner
            })
            
            # 外圈映射（带_1/_2后缀支持）
            corner_mapping.update({
                f'{corner}_out': f'{num}_out',
                f'{num}_out': f'{corner}_out',
                f'{corner}_out_1': f'{num}_out_1',
                f'{corner}_out_2': f'{num}_out_2',
                f'{num}_out_1': f'{corner}_out_1',
                f'{num}_out_2': f'{corner}_out_2'
            })
            
            # 内圈映射（带_1/_2后缀支持）
            corner_mapping.update({
                f'{corner}_in': f'{num}_in',
                f'{num}_in': f'{corner}_in',
                f'{corner}_in_1': f'{num}_in_1',
                f'{corner}_in_2': f'{num}_in_2',
                f'{num}_in_1': f'{corner}_in_1',
                f'{num}_in_2': f'{corner}_in_2'
            })
        
        # 添加数字标记到corners字典（只添加实际存在的角点）
        for corner_name, num in corner_mapping.items():
            if corner_name in corners:
                corners[num] = corners[corner_name]
        
        return corners, corner_mapping
    
    def _get_corner_name(self, marker, corner_mapping):
        """
        将输入的标记（数字或字符串）转换为标准的角点名称
        
        参数:
        marker: 输入的标记（数字或字符串）
        corner_mapping: 角点标记映射关系字典
        
        返回:
        corner_name: 标准的角点名称字符串
        """
        # 处理字符串标记
        if isinstance(marker, str):
            # 标准化标记（处理大小写和空格）
            normalized_marker = marker.strip().lower()
            
            # 检查直接映射
            if normalized_marker in corner_mapping:
                return corner_mapping[normalized_marker]
            
            # 处理文字标记（如"upLeft", "upRight_out_1"等）
            # 处理不带后缀的标记（默认视为外圈）
            base_markers = {
                'upleft': 'upLeft',
                'upright': 'upRight',
                'downleft': 'downLeft',
                'downright': 'downRight'
            }
            
            if normalized_marker in base_markers:
                return base_markers[normalized_marker]
            
            # 处理带后缀的标记（包括带_1和_2的后缀）
            for full_name, short_name in base_markers.items():
                # 处理外圈标记
                if normalized_marker == f"{full_name}_out" or normalized_marker == f"{full_name}out":
                    return f"{short_name}_out"
                # 处理内圈标记
                elif normalized_marker == f"{full_name}_in" or normalized_marker == f"{full_name}in":
                    return f"{short_name}_in"
                # 处理带数字的标记
                elif normalized_marker == f"{full_name}_out_1" or normalized_marker == f"{full_name}out1":
                    return f"{short_name}_out_1"
                elif normalized_marker == f"{full_name}_out_2" or normalized_marker == f"{full_name}out2":
                    return f"{short_name}_out_2"
                elif normalized_marker == f"{full_name}_in_1" or normalized_marker == f"{full_name}in1":
                    return f"{short_name}_in_1"
                elif normalized_marker == f"{full_name}_in_2" or normalized_marker == f"{full_name}in2":
                    return f"{short_name}_in_2"
            
            # 处理数字标记字符串（如"1", "2_out", "1_out_1"等）
            if normalized_marker.isdigit():
                # 处理不带后缀的数字标记，默认指向外圈
                num = int(normalized_marker)
                if 1 <= num <= 4:
                    return corner_mapping[normalized_marker]
                else:
                    raise ValueError(f"无效的数字标记: {marker}，数字必须在1-4之间")
            
            # 处理带后缀的数字标记（字符串形式）
            parts = normalized_marker.split('_')
            
            if len(parts) == 2:
                # 带一个后缀，如"1_out", "2_in"
                num_part, suffix = parts
                
                if num_part.isdigit() and 1 <= int(num_part) <= 4:
                    # 验证后缀
                    if suffix in ['out', 'in']:
                        return corner_mapping[normalized_marker]
                    else:
                        raise ValueError(f"无效的后缀: {suffix}，仅支持 'out' 或 'in'")
                else:
                    # 如果不是有效的数字标记，继续处理其他可能
                    pass
            elif len(parts) == 3:
                # 带两个后缀，如"1_out_1", "2_out_2", "1_in_1", "2_in_2"
                num_part, suffix1, suffix2 = parts
                
                if num_part.isdigit() and 1 <= int(num_part) <= 4:
                    # 验证后缀
                    if (suffix1 in ['out', 'in']) and suffix2 in ['1', '2']:
                        return corner_mapping[normalized_marker]
                    else:
                        raise ValueError(f"无效的后缀组合: {suffix1}_{suffix2}，仅支持 'out_1', 'out_2', 'in_1' 或 'in_2'")
                else:
                    # 如果不是有效的数字标记，继续处理其他可能
                    pass
            
            error_msg = "无效的字符串标记: {0}，请使用以下格式之一:\n- 不带后缀: upLeft, upRight, downLeft, downRight\n- 带外圈后缀: upLeft_out, upRight_out, downLeft_out, downRight_out或1_out, 2_out, 3_out, 4_out\n- 带内圈后缀: upLeft_in, upRight_in, downLeft_in, downRight_in或1_in, 2_in, 3_in, 4_in\n- 带数字后缀: upLeft_out_1, upRight_out_2等或1_out_1, 2_out_2等（支持内圈和外圈）".format(marker)
            raise ValueError(error_msg)
        
        # 处理数字标记
        elif isinstance(marker, int):
            # 如果是数字，转换为字符串处理
            marker_str = str(marker)
            
            # 检查直接映射
            if marker_str in corner_mapping:
                return corner_mapping[marker_str]
            
            # 处理不带后缀的数字（默认视为外圈）
            if 1 <= marker <= 4:
                return corner_mapping[marker_str]
            
            raise ValueError(f"无效的数字标记: {marker}，数字必须在1-4之间")
        
        # 处理其他类型
        else:
            raise TypeError(f"标记类型无效: {type(marker)}，请使用数字或字符串")
    
    def calculate_corner_stresses(self, N, Vy, Vz, My, Mz, T, stress_type='min'):
        """
        计算截面内外圈八个角点的主应力
        
        参数:
        N, Vy, Vz, My, Mz, T: 内力分量
        stress_type: 'max' 或 'min'，表示计算最大或最小主应力
        
        返回:
        corner_stresses: 包含各角点主应力信息的字典
        corner_mapping: 角点标记映射关系字典
        """
        # 获取角点和映射关系
        corners, corner_mapping = self.get_corner_points()
        
        corner_stresses = {}
        
        # 计算所有角点的应力：外圈四个（每个角点可能有两个点），内圈四个
        all_corner_names = [
            # 外圈角点（带_out后缀）
            'upLeft_out', 'upRight_out', 'downLeft_out', 'downRight_out',
            # 外圈角点的两个子点（支持八边形）
            'upLeft_out_1', 'upRight_out_1', 'downLeft_out_1', 'downRight_out_1',
            'upLeft_out_2', 'upRight_out_2', 'downLeft_out_2', 'downRight_out_2',
            # 外圈角点（不带后缀，保持向后兼容）
            'upLeft', 'upRight', 'downLeft', 'downRight',
            # 内圈角点（带_in后缀）
            'upLeft_in', 'upRight_in', 'downLeft_in', 'downRight_in',
            # 内圈角点的两个子点（支持八边形）
            'upLeft_in_1', 'upRight_in_1', 'downLeft_in_1', 'downRight_in_1',
            'upLeft_in_2', 'upRight_in_2', 'downLeft_in_2', 'downRight_in_2'
        ]
        
        # 去重并处理所有角点
        unique_corner_names = list(set(all_corner_names))
        
        for corner_name in unique_corner_names:
            if corner_name in corners:
                y, z = corners[corner_name]
                # 计算主应力
                sigma_1, sigma_2, sigma_3 = self.calculate_principal_stresses(N, Vy, Vz, My, Mz, T, y, z)
                
                # 计算正应力和剪应力
                sigma_x = self.calculate_normal_stress(N, My, Mz, y, z)
                tau_xy, tau_xz = self.calculate_shear_stress(Vy, Vz, T, y, z)
                sigma_vm = self.calculate_von_mises_stress(N, Vy, Vz, My, Mz, T, y, z)
                
                # 选择需要的主应力
                if stress_type == 'max':
                    current_sigma = sigma_1
                else:
                    # 平面应力状态，最小主应力在sigma_1和sigma_2中找
                    valid_stresses = [sig for sig in [sigma_1, sigma_2, sigma_3] if abs(sig) > 0.000001]
                    if valid_stresses:
                        current_sigma = min(valid_stresses)
                    else:
                        current_sigma = min(sigma_1, sigma_2, sigma_3)
                
                # 保存信息
                corner_stresses[corner_name] = {
                    'location': (y, z),
                    'sigma': current_sigma,
                    'sigma_1': sigma_1,
                    'sigma_2': sigma_2,
                    'sigma_3': sigma_3,
                    'sigma_x': sigma_x,
                    'tau_xy': tau_xy,
                    'tau_xz': tau_xz,
                    'von_mises': sigma_vm
                }
        
        # 添加数字标记到corner_stresses字典
        for corner_name, num in corner_mapping.items():
            if isinstance(corner_name, str) and corner_name in corner_stresses:
                corner_stresses[num] = corner_stresses[corner_name]
        
        return corner_stresses, corner_mapping
    
    def get_specific_corner_stress(self, N, Vy, Vz, My, Mz, T, marker, stress_type='min'):
        """
        根据输入的标记（数字或字符串）获取特定角点的主应力
        
        参数:
        N, Vy, Vz, My, Mz, T: 内力分量
        marker: 角点标记，可以是：
            - 数字（1-4）或字符串（upLeft, upRight, downLeft, downRight）：默认获取外圈角点
            - 带外圈后缀的数字或字符串（1_out-4_out, upLeft_out-downRight_out）：获取外圈角点
            - 带内圈后缀的数字或字符串（1_in-4_in, upLeft_in-downRight_in）：获取内圈角点
        stress_type: 'max' 或 'min'，表示获取最大或最小主应力
        
        返回:
        stress_info: 特定角点的主应力信息字典，包含corner_name键
        """
        # 获取所有角点的应力和映射关系
        corner_stresses, corner_mapping = self.calculate_corner_stresses(N, Vy, Vz, My, Mz, T, stress_type)
        
        # 获取标准的角点名称
        corner_name = self._get_corner_name(marker, corner_mapping)
        
        # 确保角点名称存在
        if corner_name not in corner_stresses:
            raise ValueError(f"无法找到角点: {corner_name}，请检查标记是否正确")
        
        # 获取角点应力信息
        stress_info = corner_stresses[corner_name].copy()
        # 添加corner_name到返回结果中
        stress_info['corner_name'] = corner_name
        
        return stress_info
    
    def get_midpoint_stresses(self, N, Vy, Vz, My, Mz, T):
        """
        计算截面顶部和底部边线中点的应力

        参数:
        N, Vy, Vz, My, Mz, T: 内力分量

        返回:
        midpoint_stresses: 包含顶部和底部中点应力信息的字典
        """
        # 获取外圈节点的z坐标极值
        outer_nodes_list = [tuple(point) for point in self.outer_nodes]
        z_values = [p[1] for p in outer_nodes_list]
        z_max = max(z_values)
        z_min = min(z_values)

        # 顶部和底部中点坐标（y=0为形心位置）
        top_point = (0, z_max)      # 顶部边线中点
        bottom_point = (0, z_min)   # 底部边线中点

        midpoint_stresses = {}

        # 计算顶部中点应力
        y_top, z_top = top_point
        sigma_x_top = self.calculate_normal_stress(N, My, Mz, y_top, z_top)
        tau_xy_top, tau_xz_top = self.calculate_shear_stress(Vy, Vz, T, y_top, z_top)
        sigma_1_top, sigma_2_top, sigma_3_top = self.calculate_principal_stresses(N, Vy, Vz, My, Mz, T, y_top, z_top)
        sigma_vm_top = self.calculate_von_mises_stress(N, Vy, Vz, My, Mz, T, y_top, z_top)

        midpoint_stresses['top'] = {
            'location': top_point,
            'sigma_x': sigma_x_top,
            'tau_xy': tau_xy_top,
            'tau_xz': tau_xz_top,
            'sigma_1': sigma_1_top,
            'sigma_2': sigma_2_top,
            'sigma_3': sigma_3_top,
            'von_mises': sigma_vm_top
        }

        # 计算底部中点应力
        y_bottom, z_bottom = bottom_point
        sigma_x_bottom = self.calculate_normal_stress(N, My, Mz, y_bottom, z_bottom)
        tau_xy_bottom, tau_xz_bottom = self.calculate_shear_stress(Vy, Vz, T, y_bottom, z_bottom)
        sigma_1_bottom, sigma_2_bottom, sigma_3_bottom = self.calculate_principal_stresses(N, Vy, Vz, My, Mz, T, y_bottom, z_bottom)
        sigma_vm_bottom = self.calculate_von_mises_stress(N, Vy, Vz, My, Mz, T, y_bottom, z_bottom)

        midpoint_stresses['bottom'] = {
            'location': bottom_point,
            'sigma_x': sigma_x_bottom,
            'tau_xy': tau_xy_bottom,
            'tau_xz': tau_xz_bottom,
            'sigma_1': sigma_1_bottom,
            'sigma_2': sigma_2_bottom,
            'sigma_3': sigma_3_bottom,
            'von_mises': sigma_vm_bottom
        }

        return midpoint_stresses

    def calculate_edge_midpoint_stresses(self, N, Vy, Vz, My, Mz, T, stress_type='all'):
        """
        计算截面顶部和底部边线中点的应力

        假设截面关于y轴对称，计算点为y=0处z最大和z最小的位置

        计算正应力（轴力 + 弯曲）：
        1. z轴方向（N 与 My）：σ = N/A + My·z_rel/Iyy
           上缘 z_rel = +Czp，下缘 z_rel = -Czm
        2. y轴方向（Mz）：stress_y（y=0 处中点的 Mz 项，通常为 0）

        参数:
        N, Vy, Vz, My, Mz, T: 内力分量
        stress_type: 应力类型 'all' 返回所有信息

        返回:
        edge_stresses: 包含顶部和底部边线中点应力信息的字典
        """
        # 获取外圈节点的z坐标范围
        outer_zs = self.outer_nodes[:, 1]

        z_max = np.max(outer_zs)  # 顶部z坐标
        z_min = np.min(outer_zs)  # 底部z坐标

        # 由于截面关于y轴对称，中点位置为y=0
        top_midpoint_y = 0.0
        top_midpoint_z = z_max
        bottom_midpoint_y = 0.0
        bottom_midpoint_z = z_min

        # ==================== z轴方向应力（轴力N + My弯矩） ====================
        # 顶部中点（z = z_max，距形心 +Czp）与底部中点（z = z_min，距形心 -Czm）
        # σ = N/A + My·z_rel/Iyy —— 拱圈以受压为主，N/A 是量级最大的一项，不可省略
        N_over_A = N / self.A
        top_stress_z    = N_over_A + My * self.Czp / self.Iyy
        bottom_stress_z = N_over_A - My * self.Czm / self.Iyy

        # ==================== y轴方向应力（Mz弯矩在中点处的贡献） ====================
        # 上下缘中点均位于 y = 0，y_rel = 0 - centroid_y，与 z 位置无关
        # 主拱截面形心 centroid_y = 0，故该项为 0（非零形心截面才参与）
        stress_y = -Mz * self.centroid_y / self.Izz

        # 组织返回数据
        edge_stresses = {
            'top_edge_midpoint': {
                'location': (top_midpoint_y, top_midpoint_z),
                'stress_z': top_stress_z,
                'stress_y': stress_y
            },
            'bottom_edge_midpoint': {
                'location': (bottom_midpoint_y, bottom_midpoint_z),
                'stress_z': bottom_stress_z,
                'stress_y': stress_y
            }
        }

        return edge_stresses

    def analyze_stress_distribution(self, N, Vy, Vz, My, Mz, T, show_details=True):
        """
        分析截面应力分布并输出结果

        参数:
        N, Vy, Vz, My, Mz, T: 内力分量
        show_details: 是否显示详细信息
        """

        # 寻找最大主应力（保持向后兼容）
        max_stress_info = self.find_principal_stress(N, Vy, Vz, My, Mz, T, stress_type='max')

        if show_details==True:
            print("=" * 60)
            print("截面应力分析结果")
            print("=" * 60)
            
            # 显示内力信息
            print(f"内力输入:")
            print(f"  轴力 N = {N:.2e} N")
            print(f"  剪力 Vy = {Vy:.2e} N, Vz = {Vz:.2e} N")
            print(f"  弯矩 My = {My:.2e} N·mm, Mz = {Mz:.2e} N·mm")
            print(f"  扭矩 T = {T:.2e} N·mm")
            print()
            
            # 显示截面特性
            print(f"截面特性:")
            print(f"  面积 A = {self.A:.2e} mm²")
            print(f"  惯性矩 Iyy = {self.Iyy:.2e} mm⁴, Izz = {self.Izz:.2e} mm⁴")
            print(f"  形心位置: ({self.centroid_y}, {self.centroid_z}) mm")
            print(f"  平均壁厚 t = {self.wall_thickness:.2f} mm")
            print()
            
        
            print(f"最大主应力分析:")
            print(f"  最大主应力: {max_stress_info['max_principal_stress']:.2f} MPa")
            print(f"  位置: ({max_stress_info['location'][0]:.1f}, {max_stress_info['location'][1]:.1f}) mm")
            print(f"  正应力分量 σ_x: {max_stress_info['sigma_x']:.2f} MPa")
            print(f"  剪应力分量 τ_xy: {max_stress_info['tau_xy']:.2f} MPa, τ_xz: {max_stress_info['tau_xz']:.2f} MPa")
            print(f"  主应力: σ₁={max_stress_info['principal_stresses'][0]:.2f}, "
                f"σ₂={max_stress_info['principal_stresses'][1]:.2f}, "
                f"σ₃={max_stress_info['principal_stresses'][2]:.2f} MPa")
            print(f"  von Mises等效应力: {max_stress_info['von_mises_stress']:.2f} MPa")
            print()
        
        # 计算关键点的应力
        if show_details:
            print("关键点应力分析:")
            # 根据从文件加载的节点数据动态生成关键点
            key_points = {}
            
            # 外圈节点（外角）
            outer_nodes_list = [tuple(point) for point in self.outer_nodes]
            if len(outer_nodes_list) >= 4:
                # 找到y和z的极值
                min_y = min(p[0] for p in outer_nodes_list)
                max_y = max(p[0] for p in outer_nodes_list)
                min_z = min(p[1] for p in outer_nodes_list)
                max_z = max(p[1] for p in outer_nodes_list)
                
                # 左上外角：最接近y最小，z最大的点
                upper_left_outer = min(outer_nodes_list, key=lambda p: abs(p[0]-min_y) + abs(p[1]-max_z))
                # 左下外角：最接近y最小，z最小的点
                lower_left_outer = min(outer_nodes_list, key=lambda p: abs(p[0]-min_y) + abs(p[1]-min_z))
                # 右上外角：最接近y最大，z最大的点
                upper_right_outer = min(outer_nodes_list, key=lambda p: abs(p[0]-max_y) + abs(p[1]-max_z))
                # 右下外角：最接近y最大，z最小的点
                lower_right_outer = min(outer_nodes_list, key=lambda p: abs(p[0]-max_y) + abs(p[1]-min_z))
                
                key_points['左上外角'] = upper_left_outer
                key_points['左下外角'] = lower_left_outer
                key_points['右上外角'] = upper_right_outer
                key_points['右下外角'] = lower_right_outer
            
            # 内圈节点（内角）
            inner_nodes_list = [tuple(point) for point in self.inner_nodes]
            if len(inner_nodes_list) >= 4:
                # 找到y和z的极值
                min_y = min(p[0] for p in inner_nodes_list)
                max_y = max(p[0] for p in inner_nodes_list)
                min_z = min(p[1] for p in inner_nodes_list)
                max_z = max(p[1] for p in inner_nodes_list)
                
                # 左上内角：最接近y最小，z最大的点
                upper_left_inner = min(inner_nodes_list, key=lambda p: abs(p[0]-min_y) + abs(p[1]-max_z))
                # 左下内角：最接近y最小，z最小的点
                lower_left_inner = min(inner_nodes_list, key=lambda p: abs(p[0]-min_y) + abs(p[1]-min_z))
                # 右上内角：最接近y最大，z最大的点
                upper_right_inner = min(inner_nodes_list, key=lambda p: abs(p[0]-max_y) + abs(p[1]-max_z))
                # 右下内角：最接近y最大，z最小的点
                lower_right_inner = min(inner_nodes_list, key=lambda p: abs(p[0]-max_y) + abs(p[1]-min_z))
                
                key_points['左上内角'] = upper_left_inner
                key_points['左下内角'] = lower_left_inner
                key_points['右上内角'] = upper_right_inner
                key_points['右下内角'] = lower_right_inner
            
            for name, (y, z) in key_points.items():
                sigma_x = self.calculate_normal_stress(N, My, Mz, y, z)
                sigma_1, sigma_2, sigma_3 = self.calculate_principal_stresses(N, Vy, Vz, My, Mz, T, y, z)
                
                print(f"  {name}:")
                print(f"    位置: ({y:.0f}, {z:.0f}) mm")
                print(f"    正应力 σ_x: {sigma_x:.2f} MPa")
                print(f"    主应力: σ₁={sigma_1:.2f}, σ₂={sigma_2:.2f}, σ₃={sigma_3:.2f} MPa")
        
        # print("=" * 60)
        
        return max_stress_info


# ==================== 使用示例 ====================
# def main():
#     """
#     主函数：演示如何使用截面应力分析器
#     """
#     # 从文件加载数据创建截面应力分析器
#     file_path = "内外圈节点坐标及其截面特性值.txt"
#     analyzer = SectionStressAnalyzer(file_path)
    
#     # 示例内力值
#     N = 1000000    # 轴力 N (拉为正)
#     Vy = 50000     # y方向剪力 N
#     Vz = 30000     # z方向剪力 N
#     My = 2e8       # 绕y轴弯矩 N·mm
#     Mz = 1e8       # 绕z轴弯矩 N·mm
#     T = 5e7        # 扭矩 N·mm
    
#     # 分析应力分布
#     max_stress_info = analyzer.analyze_stress_distribution(N, Vy, Vz, My, Mz, T, show_details=False)
    
#     print("\n使用示例:")
#     print("1. 计算特定点的应力:")
#     y_point, z_point = 3500, 1600  # 右上外角
#     sigma_x = analyzer.calculate_normal_stress(N, My, Mz, y_point, z_point)
#     sigma_1, sigma_2, sigma_3 = analyzer.calculate_principal_stresses(N, Vy, Vz, My, Mz, T, y_point, z_point)
#     print(f"   点({y_point}, {z_point}):")
#     print(f"     正应力 σ_x = {sigma_x:.2f} MPa")
#     print(f"     最大主应力 σ₁ = {sigma_1:.2f} MPa")
    
#     print("\n2. 计算von Mises应力:")
#     sigma_vm = analyzer.calculate_von_mises_stress(N, Vy, Vz, My, Mz, T, y_point, z_point)
#     print(f"   点({y_point}, {z_point})的von Mises应力 = {sigma_vm:.2f} MPa")


# ==================== 矩形截面测试 ====================
def test_rectangular_section(show_details=False):
    """
    测试矩形空心截面的应力分析功能
    """
    # print("=" * 60)
    
    # print("矩形空心截面应力分析测试")
    # print("=" * 60)
    
    # 从文件加载矩形空心截面数据
    # file_path = "矩形空心截面节点及其特性.txt"
    file_path = "内外圈节点坐标及其截面特性值.txt"
    analyzer = SectionStressAnalyzer(file_path)
    
    # 示例内力值（包含压力）
    N = -1000000    # 轴力 N (压为负)
    Vy = 50000     # y方向剪力 N
    Vz = 30000     # z方向剪力 N
    My = 2e8       # 绕y轴弯矩 N·mm
    Mz = 1e8       # 绕z轴弯矩 N·mm
    T = 5e7        # 扭矩 N·mm
    list1 = [-4068713.2553459546, 1.3969838619232178e-08, 727661.8843206064, 1121377511.806984, -5779407974.792393, -6103069883.01843]
    # list1 = [37191287.09253085, -0.009020831974473537, 1022495.4751125798, 125.70310540213632, 8727382102.035034, 417.76160236946816]
    N, Vy, Vz,T,My,Mz  = list1
    # N = 41714415.98652035
    # Vy = 0.009020831974479365
    # Vz = -783596.0058889193
    # T = 174.98485982458715
    # My = -6712378123.086914
    # Mz = -150.83003539422225
    # N = 1000000    # 轴力 N (拉为正)
    # Vy = 50000     # y方向剪力 N
    # Vz = 30000     # z方向剪力 N
    # My = 2e8       # 绕y轴弯矩 N·mm
    # Mz = 1e8       # 绕z轴弯矩 N·mm
    # T = 5e7        # 扭矩 N·mm
    
    # 分析应力分布
    max_stress_info = analyzer.analyze_stress_distribution(N, Vy, Vz, My, Mz, T, show_details=show_details)
    
    # print("\n矩形截面特定点应力测试:")
    # # y_point, z_point = 200, 100  # 矩形右上外角
    # y_point, z_point = 3500, 1600  # 右上外角
    # sigma_x = analyzer.calculate_normal_stress(N, My, Mz, y_point, z_point)
    # sigma_1, sigma_2, sigma_3 = analyzer.calculate_principal_stresses(N, Vy, Vz, My, Mz, T, y_point, z_point)
    # sigma_vm = analyzer.calculate_von_mises_stress(N, Vy, Vz, My, Mz, T, y_point, z_point)
    # print(f"点({y_point}, {z_point}):")
    # print(f"  正应力 σ_x = {sigma_x:.2f} MPa")
    # print(f"  最大主应力 σ₁ = {sigma_1:.2f} MPa")
    # print(f"  von Mises应力 = {sigma_vm:.2f} MPa")
    
    # 验证边缘点计算功能
    print("\n矩形截面边缘点应力验证:")
    min_stress = analyzer.find_principal_stress(N, Vy, Vz, My, Mz, T, num_points=20, stress_type='min')
    print(f"最小主应力位置: ({min_stress['location'][0]:.0f}, {min_stress['location'][1]:.0f}) mm")
    print(f"最小主应力值: {min_stress['min_principal_stress']:.5f} MPa")
    
    # 输出各角点的最小应力值
    print("\n截面角点最小应力分析:")
    
    # 获取并输出角点坐标（包括内外圈）
    corners, corner_mapping = analyzer.get_corner_points()
    print("\n所有角点坐标:")
    for corner_name in sorted(corners.keys()):
        if corner_name in corner_mapping:
            y, z = corners[corner_name]
            print(f"{corner_name} (数字标记: {corner_mapping[corner_name]}): 坐标 ({y:.0f}, {z:.0f}) mm")
    
    # 计算各角点的最小主应力
    corner_stresses, corner_mapping = analyzer.calculate_corner_stresses(N, Vy, Vz, My, Mz, T, stress_type='min')
    
    # 输出所有角点的最小应力
    print("\n所有角点的最小主应力:")
    for corner_name in sorted(corner_stresses.keys()):
        if corner_name in corner_mapping:
            sigma = corner_stresses[corner_name]['sigma']
            num_marker = corner_mapping[corner_name]
            print(f"{corner_name} (数字标记: {num_marker}): {sigma:.5f} MPa")
    
    # 测试新功能：使用数字标记获取特定角点的应力（包括内外圈和八边形的带编号点）
    print("\n数字标记测试（包括内外圈和八边形的带编号点）:")
    test_markers = [1, 2, 3, 4, '1_out', '2_out', '3_out', '4_out', '1_in', '2_in', '3_in', '4_in', 
                  '1_out_1', '2_out_1', '3_out_1', '4_out_1', '1_out_2', '2_out_2', '3_out_2', '4_out_2']
    for marker in test_markers:
        try:
            stress_info = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, marker, stress_type='min')
            corner_name = stress_info['corner_name']
            print(f"数字标记 {marker} ({corner_name}) 最小主应力: {stress_info['sigma']:.5f} MPa")
        except KeyError as e:
            # 如果角点不存在（例如在矩形截面的情况下），跳过该测试
            print(f"数字标记 {marker} 对应角点不存在（适用于八边形截面）")
    
    # 测试字符串标记获取特定角点的应力（包括内外圈和八边形的带编号点）
    print("\n字符串标记测试（包括内外圈和八边形的带编号点）:")
    test_strings = ['upLeft', 'upRight', 'downLeft', 'downRight', 
                   'upLeft_out', 'upRight_out', 'downLeft_out', 'downRight_out', 
                   'upLeft_in', 'upRight_in', 'downLeft_in', 'downRight_in', 
                   'upLeft_out_1', 'upRight_out_1', 'downLeft_out_1', 'downRight_out_1', 
                   'upLeft_out_2', 'upRight_out_2', 'downLeft_out_2', 'downRight_out_2']
    for marker in test_strings:
        try:
            stress_info = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, marker, stress_type='min')
            print(f"字符串标记 {marker} 最小主应力: {stress_info['sigma']:.5f} MPa")
        except KeyError as e:
            # 如果角点不存在（例如在矩形截面的情况下），跳过该测试
            print(f"字符串标记 {marker} 对应角点不存在（适用于八边形截面）")
    
    # 重点关注的角点（内外圈和八边形的带编号点）
    print("\n重点关注角点（内外圈和八边形的带编号点）:")
    # 使用字符串标记
    upLeft_out_stress = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, 'upLeft_out', stress_type='min')
    upRight_out_stress = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, 'upRight_out', stress_type='min')
    downLeft_out_stress = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, 'downLeft_out', stress_type='min')
    downRight_out_stress = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, 'downRight_out', stress_type='min')
    
    upLeft_in_stress = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, 'upLeft_in', stress_type='min')
    upRight_in_stress = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, 'upRight_in', stress_type='min')
    downLeft_in_stress = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, 'downLeft_in', stress_type='min')
    downRight_in_stress = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, 'downRight_in', stress_type='min')
    
    print(f"外圈左上(upLeft_out)角点最小主应力: {upLeft_out_stress['sigma']:.5f} MPa")
    print(f"外圈右上(upRight_out)角点最小主应力: {upRight_out_stress['sigma']:.5f} MPa")
    print(f"外圈左下(downLeft_out)角点最小主应力: {downLeft_out_stress['sigma']:.5f} MPa")
    print(f"外圈右下(downRight_out)角点最小主应力: {downRight_out_stress['sigma']:.5f} MPa")
    
    print(f"内圈左上(upLeft_in)角点最小主应力: {upLeft_in_stress['sigma']:.5f} MPa")
    print(f"内圈右上(upRight_in)角点最小主应力: {upRight_in_stress['sigma']:.5f} MPa")
    print(f"内圈左下(downLeft_in)角点最小主应力: {downLeft_in_stress['sigma']:.5f} MPa")
    print(f"内圈右下(downRight_in)角点最小主应力: {downRight_in_stress['sigma']:.5f} MPa")
    
    # 测试八边形的带编号点
    print("\n八边形角点测试（带编号点）:")
    octagon_markers = ['upLeft_out_1', 'upRight_out_1', 'downLeft_out_1', 'downRight_out_1',
                     'upLeft_out_2', 'upRight_out_2', 'downLeft_out_2', 'downRight_out_2']
    for marker in octagon_markers:
        try:
            stress_info = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, marker, stress_type='min')
            print(f"{marker} 最小主应力: {stress_info['sigma']:.5f} MPa")
        except KeyError as e:
            # 如果角点不存在（例如在矩形截面的情况下），跳过该测试
            print(f"{marker} 对应角点不存在（适用于八边形截面）")
    
    # 使用数字标记再次输出（包括内外圈）
    print("\n使用数字标记输出（包括内外圈）:")
    print(f"1_out(upLeft_out)角点最小主应力: {analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, '1_out')['sigma']:.5f} MPa")
    print(f"2_out(upRight_out)角点最小主应力: {analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, '2_out')['sigma']:.5f} MPa")
    print(f"3_out(downLeft_out)角点最小主应力: {analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, '3_out')['sigma']:.5f} MPa")
    print(f"4_out(downRight_out)角点最小主应力: {analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, '4_out')['sigma']:.5f} MPa")
    
    print(f"1_in(upLeft_in)角点最小主应力: {analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, '1_in')['sigma']:.5f} MPa")
    print(f"2_in(upRight_in)角点最小主应力: {analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, '2_in')['sigma']:.5f} MPa")
    print(f"3_in(downLeft_in)角点最小主应力: {analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, '3_in')['sigma']:.5f} MPa")
    print(f"4_in(downRight_in)角点最小主应力: {analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, '4_in')['sigma']:.5f} MPa")
    
    # 找出角点中的最小应力
    print("\n角点应力比较:")
    corner_sigma_values = {
        '外圈左上(1_out)': upLeft_out_stress['sigma'],
        '外圈右上(2_out)': upRight_out_stress['sigma'],
        '外圈左下(3_out)': downLeft_out_stress['sigma'],
        '外圈右下(4_out)': downRight_out_stress['sigma'],
        '内圈左上(1_in)': upLeft_in_stress['sigma'],
        '内圈右上(2_in)': upRight_in_stress['sigma'],
        '内圈左下(3_in)': downLeft_in_stress['sigma'],
        '内圈右下(4_in)': downRight_in_stress['sigma']
    }
    
    for corner, sigma in corner_sigma_values.items():
        print(f"{corner}: {sigma:.5f} MPa")
    
    min_corner = min(corner_sigma_values, key=corner_sigma_values.get)
    min_sigma = corner_sigma_values[min_corner]
    print(f"\n所有角点中的最小应力: {min_sigma:.5f} MPa")
    print(f"位置: {min_corner}")
    
    # 验证默认标记（不带内外圈）是否指向外圈
    print("\n默认标记验证:")
    upLeft_default = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, 'upLeft')['sigma']
    upLeft_out = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, 'upLeft_out')['sigma']
    print(f"upLeft默认是否指向外圈: {'是' if abs(upLeft_default - upLeft_out) < 1e-6 else '否'}")
    
    # 说明：两个函数的计算逻辑完全一致，但查找范围不同
    # find_principal_stress: 在整个截面所有边缘点中寻找最小主应力
    # get_specific_corner_stress: 只计算指定角点的应力值
    # 如果观察到不同结果，是因为find_principal_stress可能找到了截面其他位置的更小应力点
    
    # print("\n矩形空心截面测试完成！")
    # print("=" * 60)


def test_quadrilateral_section(show_details=False):
    """测试四边形截面的情况"""
    file_path = '四边形节点坐标.txt'
    analyzer = SectionStressAnalyzer(file_path)
    
    # 设置内力值（与矩形截面测试相同）
    N = -10000000.0  # N (10MN)
    My = -10000000000.0  # N·mm
    Mz = 0.0  # N·mm
    Vy = 0.0  # N
    Vz = 0.0  # N
    T = 0.0  # N·mm
    
    print("\n" + "="*60)
    print("四边形截面应力分析测试")
    print("="*60)
    
    # 计算所有节点的应力
    all_stresses = analyzer.analyze_stress_distribution(N, Vy, Vz, My, Mz, T, show_details=False)
    
    # 获取并输出角点坐标及应力
    corners, corner_mapping = analyzer.get_corner_points()
    print("\n所有角点坐标:")
    for corner_name in sorted(corners.keys()):
        y, z = corners[corner_name]
        sigma_1, sigma_2, sigma_3 = analyzer.calculate_principal_stresses(N, Vy, Vz, My, Mz, T, y, z)
        min_stress = min(sigma_1, sigma_2, sigma_3)
        print(f"{corner_name}: ({y:.0f}, {z:.0f}) mm, 最小主应力: {min_stress:.5f} MPa")
    
    # 测试数字标记（四边形应该只有12个标记，不包括带_1/_2的）
    print("\n" + "="*30)
    print("四边形数字标记测试")
    print("="*30)
    test_markers = [1, 2, 3, 4, "1_out", "2_out", "3_out", "4_out", "1_in", "2_in", "3_in", "4_in"]
    for marker in test_markers:
        try:
            stress_info = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, marker, stress_type='min')
            print(f"数字标记 {marker} 对应的应力: {stress_info['sigma']:.5f} MPa")
        except ValueError as e:
            print(f"数字标记 {marker} 测试失败: {e}")
    
    # 测试字符串标记（四边形应该只有12个标记，不包括带_1/_2的）
    print("\n" + "="*30)
    print("四边形字符串标记测试")
    print("="*30)
    test_names = ['upLeft', 'upRight', 'downLeft', 'downRight', 
                  'upLeft_out', 'upRight_out', 'downLeft_out', 'downRight_out',
                  'upLeft_in', 'upRight_in', 'downLeft_in', 'downRight_in']
    for name in test_names:
        try:
            stress_info = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, name, stress_type='min')
            print(f"字符串标记 '{name}' 对应的应力: {stress_info['sigma']:.5f} MPa")
        except ValueError as e:
            print(f"字符串标记 '{name}' 测试失败: {e}")
    
    # 测试带_1/_2后缀的标记（四边形应该不存在这些标记）
    print("\n" + "="*30)
    print("四边形带_1/_2后缀标记测试（应该失败）")
    print("="*30)
    test_suffixed_names = ['upLeft_out_1', 'upRight_out_1', 'downLeft_out_1', 'downRight_out_1',
                          'upLeft_out_2', 'upRight_out_2', 'downLeft_out_2', 'downRight_out_2']
    for name in test_suffixed_names:
        try:
            stress_info = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, name, stress_type='min')
            print(f"字符串标记 '{name}' 对应的应力: {stress_info['sigma']:.5f} MPa")
        except ValueError as e:
            print(f"字符串标记 '{name}' 测试失败（预期行为）: {e}")
    
    # 查找最小应力
    stress_info = analyzer.find_principal_stress(N, Vy, Vz, My, Mz, T, stress_type='min')
    print(f"\n所有节点中的最小应力: {stress_info['min_principal_stress']:.5f} MPa")
    print(f"位置: {stress_info['location']}")


def test_octagon_section(show_details=False):
    """
    测试八边形截面的角点标记行为（验证内圈_1/_2后缀标记）
    """
    print("\n" + "="*80)
    print("测试八边形截面的角点标记行为")
    print("="*80)
    
    # 创建截面分析器
    analyzer = SectionStressAnalyzer()
    
    # 替换默认的内圈和外圈节点，使用更接近八边形的数据
    # 外圈节点（八边形，在每个角落有两个接近的点）
    analyzer.outer_nodes = np.array([
        [-1.0, 1.0], [-0.9, 1.1], [0.9, 1.1], [1.0, 1.0],
        [1.0, -1.0], [0.9, -1.1], [-0.9, -1.1], [-1.0, -1.0],
        [-1.0, 1.0], [-0.9, 1.1], [0.9, 1.1], [1.0, 1.0],
        [1.0, -1.0], [0.9, -1.1], [-0.9, -1.1], [-1.0, -1.0]
    ])
    # 内圈节点（八边形，在每个角落有两个接近的点）
    analyzer.inner_nodes = np.array([
        [-0.5, 0.5], [-0.45, 0.55], [0.45, 0.55], [0.5, 0.5],
        [0.5, -0.5], [0.45, -0.55], [-0.45, -0.55], [-0.5, -0.5],
        [-0.5, 0.5], [-0.45, 0.55], [0.45, 0.55], [0.5, 0.5],
        [0.5, -0.5], [0.45, -0.55], [-0.45, -0.55], [-0.5, -0.5]
    ])
    
    # 测试内力
    N = -1e6  # 轴向力 (N)
    Vy = 0.0  # y方向剪力 (N)
    Vz = 0.0  # z方向剪力 (N)
    My = 0.0  # y方向弯矩 (N·mm)
    Mz = -1e10  # z方向弯矩 (N·mm)
    T = 0.0  # 扭矩 (N·mm)
    
    # 先获取角点，看看是否正确识别了八边形的_1/_2后缀标记
    corners, corner_mapping = analyzer.get_corner_points()
    print("\n识别到的角点:")
    for corner, (y, z) in corners.items():
        if '_in_' in corner:
            print(f"{corner}: ({y}, {z})")
    
    # 测试内圈带_1/_2后缀的标记
    print("\n" + "="*30)
    print("内圈带_1/_2后缀标记测试")
    print("="*30)
    
    # 测试字符串格式的内圈标记
    inner_string_markers = ['upLeft_in_1', 'upRight_in_1', 'downLeft_in_1', 'downRight_in_1',
                          'upLeft_in_2', 'upRight_in_2', 'downLeft_in_2', 'downRight_in_2']
    
    for name in inner_string_markers:
        try:
            # 检查标记是否存在于corners字典中
            if name in corners:
                stress_info = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, name, stress_type='min')
                print(f"字符串标记 '{name}' 对应的应力: {stress_info['sigma']:.5f} MPa")
            else:
                print(f"字符串标记 '{name}' 不存在（可能不是八边形截面）")
        except Exception as e:
            print(f"字符串标记 '{name}' 测试失败: {e}")
    
    # 测试数字格式的内圈标记
    inner_number_markers = ['1_in_1', '2_in_1', '3_in_1', '4_in_1',
                          '1_in_2', '2_in_2', '3_in_2', '4_in_2']
    
    print("\n" + "="*30)
    print("内圈数字格式带_1/_2后缀标记测试")
    print("="*30)
    
    for name in inner_number_markers:
        try:
            # 检查标记是否存在于corners字典中
            if name in corners:
                stress_info = analyzer.get_specific_corner_stress(N, Vy, Vz, My, Mz, T, name, stress_type='min')
                print(f"数字标记 '{name}' 对应的应力: {stress_info['sigma']:.5f} MPa")
            else:
                print(f"数字标记 '{name}' 不存在（可能不是八边形截面）")
        except Exception as e:
            print(f"数字标记 '{name}' 测试失败: {e}")


def test_edge_midpoint_stresses():
    """
    测试截面顶部和底部边线中点的应力计算

    计算方向：
    1. z轴方向应力（使用My弯矩）：在z_max(Czp)和z_min(-Czm)处取绝对值较大者
    2. y轴方向应力（使用Mz弯矩）：在y_max(Cyp)和y_min(-Cym)处取绝对值较大者
    """
    print("\n" + "="*80)
    print("截面顶部和底部边线中点应力计算测试")
    print("="*80)

    # 从文件加载截面数据
    file_path = "内外圈节点坐标及其截面特性值.txt"
    analyzer = SectionStressAnalyzer(file_path)

    # 示例内力值
    N = -4068713.2553459546
    Vy = 1.3969838619232178e-08
    Vz = 727661.8843206064
    T = 1121377511.806984
    My = -5779407974.792393
    Mz = -6103069883.01843

    # 计算边线中点的应力
    edge_stresses = analyzer.calculate_edge_midpoint_stresses(N, Vy, Vz, My, Mz, T)

    # 输出截面特性信息
    print(f"\n【截面特性】")
    print(f"  Cyp (y正向边缘距离) = {analyzer.Cyp:.2f} mm")
    print(f"  Cym (y负向边缘距离) = {analyzer.Cym:.2f} mm")
    print(f"  Czp (z正向边缘距离) = {analyzer.Czp:.2f} mm")
    print(f"  Czm (z负向边缘距离) = {analyzer.Czm:.2f} mm")
    print(f"  Iyy (y轴惯性矩) = {analyzer.Iyy:.2e} mm⁴")
    print(f"  Izz (z轴惯性矩) = {analyzer.Izz:.2e} mm⁴")

    # 输出内力信息
    print(f"\n【内力输入】")
    print(f"  弯矩 My = {My:.6e} N·mm")
    print(f"  弯矩 Mz = {Mz:.6e} N·mm")

    # 输出顶部中点应力
    print("\n" + "="*80)
    print("【顶部边线中点应力】")
    print("="*80)
    top_data = edge_stresses['top_edge_midpoint']
    print(f"位置: y = {top_data['location'][0]:.1f} mm, z = {top_data['location'][1]:.1f} mm")
    print(f"\nz轴方向应力 (使用My弯矩):")
    print(f"  σ_z = {top_data['stress_z']:.6f} MPa")
    print(f"y轴方向应力 (使用Mz弯矩):")
    print(f"  σ_y = {top_data['stress_y']:.6f} MPa")

    # 输出底部中点应力
    print("\n" + "="*80)
    print("【底部边线中点应力】")
    print("="*80)
    bottom_data = edge_stresses['bottom_edge_midpoint']
    print(f"位置: y = {bottom_data['location'][0]:.1f} mm, z = {bottom_data['location'][1]:.1f} mm")
    print(f"\nz轴方向应力 (使用My弯矩):")
    print(f"  σ_z = {bottom_data['stress_z']:.6f} MPa")
    print(f"y轴方向应力 (使用Mz弯矩):")
    print(f"  σ_y = {bottom_data['stress_y']:.6f} MPa")

    # 对比分析
    print("\n" + "="*80)
    print("【对比分析】")
    print("="*80)
    print(f"\n顶部vs底部对比:")
    print(f"  z轴方向应力差: {abs(top_data['stress_z'] - bottom_data['stress_z']):.6f} MPa")
    print(f"  y轴方向应力差: {abs(top_data['stress_y'] - bottom_data['stress_y']):.6f} MPa")

    print("\n" + "="*80)


if __name__ == "__main__":
    # main()
    # test_rectangular_section(show_details=False)
    # test_quadrilateral_section(show_details=False)
    # test_octagon_section(show_details=True)
    test_edge_midpoint_stresses()


# file_path = "内外圈节点坐标及其截面特性值.txt"
# analyzer = SectionStressAnalyzer(file_path)

# # 示例内力值（与原示例相同）
# N = 1000000    # 轴力 N (拉为正)
# Vy = 50000     # y方向剪力 N
# Vz = 30000     # z方向剪力 N
# My = 2e8       # 绕y轴弯矩 N·mm
# Mz = 1e8       # 绕z轴弯矩 N·mm
# T = 5e7        # 扭矩 N·mm

# # 分析应力分布
# max_stress_info = analyzer.analyze_stress_distribution(N, Vy, Vz, My, Mz, T, show_details=False)

# # 验证边缘点计算功能
# print("\n矩形截面边缘点应力验证:")
# max_stress = analyzer.find_max_tensile_stress(N, Vy, Vz, My, Mz, T, num_points=20)
# # print(f"最大拉应力位置: ({max_stress['location'][0]:.0f}, {max_stress['location'][1]:.0f}) mm")
# print(f"最大拉应力值: {max_stress['max_tensile_stress']:.2f} MPa")
