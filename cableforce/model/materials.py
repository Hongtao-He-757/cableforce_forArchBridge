# -*- coding: utf-8 -*-
class Material:
    def __init__(self, name, E, PoissonRatio, UnitWeight, alpha,unit_system="N-mm-kg-s"):
        self.name = name
        self.E = E  # 弹性模量默认单位 N/mm²
        self.v = PoissonRatio  # 泊松比
        self.UnitWeight = UnitWeight  # 容重 N/mm3
        self.alpha = alpha  # 线膨胀系数
        self.unit_system = unit_system # 默认采用'N-mm-kg-s'为单位制

    def get_matName(self):
        return self.name

    def get_E(self):  # 弹性模量
        if self.unit_system == "N-mm-kg-s":
            return self.E
        elif self.unit_system == "kN-m-t-s":
            return self.E / 1e3  # 转换为 kN/m²
        else:
            raise ValueError("Unknown unit system")

    def get_G(self):
        if self.unit_system == "N-mm-kg-s":
            return self.E / 2 / (1 + self.v)
        elif self.unit_system == "kN-m-t-s":
            return self.E / 2 / (1 + self.v) / 1e3  # 转换为 kN/m²
        else:
            raise ValueError("Unknown unit system")

    def get_v(self):  # 泊松比
            return self.v

    def get_UnitWeight(self):  # 容重
        if self.unit_system == "N-mm-kg-s":
            return (self.UnitWeight)
        elif self.unit_system == "kN-m-t-s":
            return (self.UnitWeight * 1e6)  # 转换为 kN/m³
        else:
            raise ValueError("Unknown unit system")
    
    def get_alpha(self):  # 线膨胀系数
            return self.alpha

class C40(Material):

    def __init__(self):
        super().__init__("C40", 3.25e+04, 0.2, 2.6e-05/9.81, 1e-5)

class C55(Material):

    def __init__(self):
        super().__init__("C55", 3.60e+04, 0.2, 2.842e-05/9.81, 1e-5)

class Q235(Material):

    def __init__(self):
        super().__init__("Q235", 2.06e+05, 0.31, 7.85e-09/9.81, 1.2e-5)

class Q345(Material):

    def __init__(self):
        super().__init__("Q345", 2.06e+05, 0.31, 7.85e-09/9.81, 1.2e-5)

class Cable1860(Material):

    def __init__(self):
        super().__init__("Cable1860", 1.95e+05, 0.3, 7.855e-09/9.81, 1.2e-5)

"""==================================================================================================================="""
"""以下是为参数化截面创建的类"""

# 创建参数化截面
class Section:  # 默认采用的单位制为：N-mm-kg-s

    def __init__(self, A, Avy, Avz, Jx, Iy, Iz, changeFactor, unit_system="N-mm-kg-s"):
        self.A = float(A)       # 面积
        self.Avy = float(Avy)   # Y轴有效剪切面积
        self.Avz = float(Avz)   # Z轴有效剪切面积
        self.Jx = float(Jx)     # 极惯性矩
        self.Iy = float(Iy)     # Y轴惯性矩
        self.Iz = float(Iz)     # Z轴惯性矩
        self.changeFactor = changeFactor  # 变截面系数
        self.unit_system = unit_system

    def get_A(self):
        if self.unit_system == "N-mm-kg-s":
            return self.A
        elif self.unit_system == "kN-m-t-s":
            return self.A * 1e-6  # 转为m2
        
    def get_Avy(self):
        if self.unit_system == "N-mm-kg-s":
            return self.Avy
        elif self.unit_system == "kN-m-t-s":
            return self.Avy * 1e-6  # 转为m2
    
    def get_Avz(self):
        if self.unit_system == "N-mm-kg-s":
            return self.Avz
        elif self.unit_system == "kN-m-t-s":
            return self.Avz * 1e-6  # 转为m2
        
    def get_Jx(self):
        if self.unit_system == "N-mm-kg-s":
            return self.Jx
        elif self.unit_system == "kN-m-t-s":
            return self.Jx * 1e-12  # 转为m3
    
    def get_Iy(self):
        if self.unit_system == "N-mm-kg-s":
            return self.Iy
        elif self.unit_system == "kN-m-t-s":
            return self.Iy * 1e-12  # 转为m2

    def get_Iz(self):
        if self.unit_system == "N-mm-kg-s":
            return self.Iz
        elif self.unit_system == "kN-m-t-s":
            return self.Iz * 1e-12  # 转为m2

    def get_changeFactor(self):
        return self.changeFactor
    

    def ShowDetails(self):
        print("截面面积:", format(self.A, 'e'), "m²" if self.unit_system == "kN-m-kg-s" else "mm²")

        print("截面有效剪切面积:",  format(self.Avy, 'e'), "m²" if self.unit_system == "kN-m-kg-s" else "mm²")

        print("截面有效剪切面积:",  format(self.Avz, 'e'), "m²" if self.unit_system == "kN-m-kg-s" else "mm²")

        print("截面极惯性矩:",  format(self.Jx, 'e'), "m³" if self.unit_system == "kN-m-kg-s" else "mm³")

        print("截面惯性矩 Iy:",  format(self.Iy, 'e'), "m⁴" if self.unit_system == "kN-m-kg-s" else "mm⁴")

        print("截面惯性矩 Iz:",  format(self.Iz, 'e'), "m⁴" if self.unit_system == "kN-m-kg-s" else "mm⁴")

        print("变截面系数:",  self.changeFactor)

# # 示例
# mat_C40 = C40()
# # section = Section(material_c40, 1000, 50000, "kN-m-t-s")
# sec_1 = Section(mat_C40,18570000,12778500,6816480,74790100000000,27919500000000,134130000000000)

# # 获取并打印截面的各个属性
# sec_1.ShowDetails()
