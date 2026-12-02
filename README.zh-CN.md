# cableforce　v1.0.0

[English](README.md) | **中文**

[![CI](https://github.com/Hongtao-He-757/cableforce_forArchBridge/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Hongtao-He-757/cableforce_forArchBridge/actions/workflows/ci.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24754226.svg)](https://doi.org/10.5281/zenodo.24754226)
[![Python](https://img.shields.io/badge/python-3.9-blue.svg)](https://www.python.org/)

**斜拉扣挂拱桥索力优化与施工全过程验证**（斜拉扣挂拱桥 / 拱圈精确成拱控制）

从一张建模参数表出发，依次完成四件事：

> **① 建模** → **② 影响矩阵提取** → **③ 索力优化** → **④ 施工全过程验证**

> 本软件对应投往 *Advances in Engineering Software* 的方法与实现。

> **Demo data / 演示算例**：`cableforce/data/` 是缩减后的**合成演示算例**，只用于复现
> “建模 → 影响矩阵 → 索力优化 → 正装验证”的完整流程；它不是真实桥梁，**不用于控制效果
> 或设计值的精确验证**，也不对应论文中的实桥结果。实桥算例请使用自己的数据
> （设置 `CABLEFORCE_DATA_DIR`）。

> **Scope / 范围**：本仓库 demo 只验证“流程可运行”。实桥控制效果（线形、索力、应力）
> **不在 demo 中验证**；这部分将在论文中结合真实桥例与图表给出。demo 的任何输出都不得
> 作为设计或施工控制依据。

## 0. 30 秒上手

面向：桥梁施工控制 / 结构优化的研究者与工程实践者，以及需要跑通完整流程、准备换成自己
桥例的使用者。论文中的实桥数值需用真实桥例复现，本仓库 demo 不承担这个用途。

```bash
git clone https://github.com/Hongtao-He-757/cableforce_forArchBridge.git
cd cableforce_forArchBridge
pip install -e .[test]         # PyPI 尚未发布，先用源码安装
cableforce info                # 打印矩阵规模与秩
cableforce optimize --delta 30 --objective balance --arch 100  # demo 全流程
```

`cableforce info` 应打印（随包分发的 demo，**不需要 OpenSees**）：

```
rank(C1) = 2
k = 6（控制点数）, m = 12（索数）
```

`cableforce optimize --delta 30 --objective balance --arch 100` 会打印
`[solve] method=... | feasible=...` 和 12 根 `Z_T`。**demo 只用于验证流程**：
它可能因缩减模型而 `feasible=False`，也不对应论文中的实桥结果。

**只跑阶段③（索力优化）不需要 OpenSees**；跑阶段①/②/④ 再加
`pip install -e .[opensees,viz]`。不装包也能跑：`python -m cableforce.cli info`。

---

## 1. 索力求优的完整链路

### 阶段①　建模

| 项 | 内容 |
|---|---|
| 输入 | 建模参数 Excel（材料、截面、节点、单元、刚臂、边界、纤维截面、索力表、施工阶段表）+ 截面纤维数据 txt |
| 处理 | 读取清洗 → 建材料/截面对象 → 建 OpenSees 模型 → 按阶段序列装配 |
| 输出 | 可分阶段分析的 OpenSees 模型（节点、单元、初应变、自重、阶段荷载） |

### 阶段②　影响矩阵提取

由线性叠加原理，一次性提取后续优化所需的全部矩阵：

| 符号 | 维度 | 含义 |
|---|---|---|
| `C1` | k × 2 | 嵌补段初应变 → 主拱控制点竖向位移 |
| `C2` | 2 × m | 扣背索索力 → 嵌补段水平位移 |
| `dzg_dead` | k × 1 | 结构自重 → 主拱控制点位移 |
| `dxg_dead` | 2 × 1 | 结构自重 → 嵌补段位移 |
| `ImpactMatrix` | k × 6 × m | 索力 → 逐阶段扣塔偏位 |
| `Cable_matrix` | k × m × m | 索力 → 逐阶段实际索力 |
| `C1_stress_ImpactMatrix` 等 | … | 应力通道（与上表同构） |

> 随包 demo 为 **k = 6、m = 12**；代码不写死 k/m，换真实桥例后矩阵维度自动跟随。
> 论文实桥算例（不随包分发）的数值与图表见论文。

由此得到**成拱误差的线性预测式**，这是阶段③约束与阶段④检验的共同基础：

```
dz(T) = A · T + b,        A = C1 @ C2,      b = C1 @ dxg_dead      (k×m, k)
```

### 阶段③　索力优化

四类物理约束（均作用于全部施工阶段）：

```
主拱线形   |A·T + b|                    ≤ δ_arch
扣塔偏位   |ImpactMatrix·T + dxg_vector| ≤ δ_tower
索力       10 ≤ Cable_matrix·T + b       ≤ U = fpk·A / K
主拱应力   cable_stress_matrix·T + b     ≤ σ_allow
```

求解分两种目标：

**floor（本方法核心）** —— 三层字典序凸优化：

```
层0   min  t          s.t.  |A·T + b| ≤ t          → 精度地板 eps
层1   min  s          s.t.  s ≥ 逐阶段实际索力        → 地板面上最省索力
层2   min  ‖Z_T‖²                                        → 唯一化
```

`eps` 是给定塔偏/应力/索力约束下**线形误差的物理下限**；它与塔偏限值的关系是论文方法
的一部分，具体实桥结果见论文。本仓库 demo 只演示求解流程，不对应这组数值。

**balance** —— 分层（min-max → 字典序 → 2-范数）+ 两段罚，四类目标均衡。

### 阶段④　施工全过程验证

| 项 | 内容 |
|---|---|
| 正装 | 按 `Z_T` 逐阶段张拉、浇筑、拆索，直到合龙 |
| 量测 | 取 k 个主拱控制点的竖向位移 `dz_forward`（demo k = 6） |
| 闭环误差 | `max│dz_forward − (A·T + b)│` ← **这才是验证指标** |
| 恒等式自检 | `‖W·dz‖`，`W` 为 `C1` 左零空间（`k − r` 条），量为 0 属正常，**不算验证** |
| 输出 | 4 列索力表：索单元号 / 扣索位置 / 索力 / 正装施工阶段 |

> demo 只验证正装与 `forward_check` 的接线，不评价实桥控制效果；实桥效果见论文。

---

## 2. 文件如何对应这四个阶段

```
待发布v1/
├── cableforce/
│   ├── config.py                    常量、默认目标、数据路径
│   ├── _opensees.py                 OpenSeesPy 导入垫片（缺依赖时给安装提示）
│   │
│   ├── model/                       ← 阶段① 建模
│   │   ├── loader.py                ModelDataLoader：读建模参数 Excel
│   │   ├── materials.py             Material / Section（C40/C55/Q235/Q345/Cable1860）
│   │   ├── section_stress.py        SectionStressAnalyzer：任意截面应力分布
│   │   ├── bridge.py                CableStayedArchBridge：OpenSees 模型
│   │   └── builder.py               BridgeBuilder：分阶段建模驱动器
│   │
│   ├── influence/                   ← 阶段② 影响矩阵
│   │   ├── arch.py                  ArchTheoryDataExtraction：C1 / C2 / dzg / dxg
│   │   └── tower.py                 TowerShapeControl：DetachCalc（倒拆矩阵）
│   │                                ↳ 同时提供 Formal_construction（阶段④ 正装）
│   │
│   ├── optimize/                    ← 阶段③ 索力优化（唯一不依赖 OpenSees）
│   │   ├── constraint.py            LinearConstraint、四类约束组装
│   │   ├── solver.py                CableForceOptimizer：三层字典序凸优化
│   │   ├── floor.py                 solve_floor / sweep_tower_limit
│   │   ├── safety.py                CableForceSafetyLimit / CableForceSafetyCheck
│   │   └── process.py               CalcAllProcess / CalcFloorProcess / ProcessContext
│   │
│   ├── verify/                      ← 阶段④ 验证与输出
│   │   ├── forward.py               forward_check：闭环误差与恒等式残差
│   │   └── table.py                 CableForceTable：4 列索力表
│   │
│   ├── viz/opensees_vis.py          PyvistaModelDisplay：模型渲染（可选，需 pyvista）
│   ├── cli.py                       命令行入口
│   │
│   └── data/                        示例算例（随包分发，详见 data/README.md）
│       ├── example_bridge_model.xlsx        建模参数
│       ├── example_bridge_matrices.npz      影响矩阵
│       └── section/main_arch_octagon.txt    截面纤维
│
├── examples/
│   ├── 01_build_model_and_matrices.py    阶段①②（需 OpenSees）
│   ├── 02_optimize_from_matrices.py      阶段③（只需 npz，秒级）
│   ├── 03_verify_construction.py         阶段④（需 OpenSees）
│   └── 04_visualize_model.py             模型渲染（需 OpenSees + pyvista）
│
├── tests/test_smoke.py               流程冒烟测试（4 个用例；不校验具体数值）
│
├── .github/workflows/ci.yml          GitHub Actions：3.9 装包 → pytest → 流程冒烟
├── pyproject.toml                    PEP 621 打包配置（依赖 / extras / package-data）
├── requirements.txt                  「全量」依赖清单（含可选依赖）
├── MANIFEST.in                       sdist 内容清单
├── .gitignore  .gitattributes        忽略规则 / 换行与二进制声明
├── LICENSE                           GPL-3.0-or-later 全文
├── NOTICE                            版权与许可声明
├── CHANGELOG.md  CONTRIBUTING.md     版本记录 / 贡献指南
├── CITATION.cff                      引用元数据（CFF 1.2.0）
├── README.md                         English README（GitHub 首页 / PyPI 长描述）
└── README.zh-CN.md                   中文 README（本文件）
```

**一处需要说明的设计**：`TowerShapeControl` 同时提供 `DetachCalc`（阶段② 的倒拆矩阵）
和 `Formal_construction`（阶段④ 的正装施工）。两者本就共用同一套阶段模型与索力更新逻辑，
强行拆到两个文件反而会重复代码，因此保留在 `influence/tower.py` 一处。

---

## 3. 安装

**已验证环境**：Python **3.9.21**（conda 环境 `python39-opensees`），
numpy / pandas / scipy / cvxpy 1.6.5 / openseespy / pyvista 0.45.2 / vtk 9.4.2。
阶段③（核心）在 3.9 验证；3.10+ 预期可用但尚未纳入 CI。阶段①/②/④ 依赖
`openseespy`，请优先使用 3.9 环境。

```bash
# 1) demo / 阶段③（不需要 OpenSees）
pip install -e .[test]

# 2) 完整流程（阶段①②④ + 可视化）
pip install -e .[opensees,viz,test]

# 3) 只装运行依赖、不安装本项目（仅阅读源码时）
pip install numpy pandas scipy cvxpy openpyxl tqdm
```

以上命令都在仓库根目录执行。`openseespy` 的轮子对 Python 版本较敏感，
若安装失败，优先改用 Python 3.9。`requirements.txt` 是"全量"清单
（含 openseespy / pyvista / vtk / pytest）；只想跑 demo/阶段③时用
`pip install -e .[test]` 即可。

---

## 4. 运行

### 4.1 命令行

```bash
cableforce info                                                # 矩阵规模与秩
cableforce optimize --delta 30 --objective balance --arch 100  # demo 全流程
cableforce optimize --delta 30                                 # floor 模式（demo 可能不可行）
cableforce optimize --delta 30 --json                          # 机器可读输出
cableforce sweep --deltas 10 20 25 30 32                       # 塔偏限值扫描
```

未 `pip install -e .` 时可用 `python -m cableforce.cli ...`。

### 4.2 三个阶段的脚本

```bash
python examples/01_build_model_and_matrices.py     # 阶段①②（分钟级）
python examples/02_optimize_from_matrices.py --objective balance --arch 100 --save Z_T.npy
python examples/03_verify_construction.py --z Z_T.npy          # 阶段④
python examples/04_visualize_model.py --undeformed             # 模型渲染（可选）
```

### 4.3 Python API

```python
from cableforce.config import MATRIX_NPZ, MODEL_XLSX, SECTION_DIR, SECTION_TXT
from cableforce.model.loader import ModelDataLoader
from cableforce.optimize import ProcessContext, CalcAllProcess

loader = ModelDataLoader(excel_path=MODEL_XLSX,
                         sec_stress_folder=SECTION_DIR,
                         sec_stress_filename=SECTION_TXT)
ctx = ProcessContext.from_npz(MATRIX_NPZ, loader=loader)

Z_T, C1, C2, dxg, IM, dxv, info = CalcAllProcess(
    ctx, "左塔", 100, 30, 10, 5, flag=[1, 1, 1, 1])
print(info["method"], info["feasible"], Z_T.shape)  # 流程演示，不核对具体数值
```

### 4.4 模型渲染（可选）

渲染器与建模解耦：`CableStayedArchBridge` 负责把模型整理成
「点 / 按类型分组的单元 / 颜色 / 缩放因子」，`PyvistaModelDisplay` 只负责画。

```python
# 一步到位
bridge.show_bridge(Amplification_factor=None, outline=True, show_undeformed=True)

# 或者自己拿到数据再渲染
from cableforce.viz.opensees_vis import PyvistaModelDisplay

points, mesh_data, colors, alpha = bridge._data_for_PyvistaView()
with PyvistaModelDisplay(points, mesh_data, colors, alpha,
                         point_size=8, line_width=3,
                         show_text=True, node_label=False) as view:
    view.show()          # 窗口内：a 存视角 / b 恢复 / m 截图
```

- 支座节点浅蓝、自由节点红色，其余按单元类型着色（桁架 `#FFD400`，梁 `#2E6BE6`）；
- 变形视图下坐标由 `_data_for_PyvistaView` 按 `alpha` 放大；
- 需要 `pyvista` + `vtk`：`pip install -e .[viz]`。

---

## 5. 数据说明

数据在 `cableforce/data/`，**随包分发**，`pip install` 后 `cableforce info` 即可直接运行。
它们是**缩减后的合成演示算例**（与真实桥梁无关），只用于复现“建模 → 影响矩阵 → 索力优化
→ 正装验证”的完整流程；**不用于控制效果或设计值的精确验证**，也不用于复现论文数值。
详见 `cableforce/data/README.md`。

| 文件 | 内容 |
|---|---|
| `example_bridge_model.xlsx` | 材料/截面/节点/单元/索力/施工阶段等全部建模输入 |
| `example_bridge_matrices.npz` | 阶段②导出的 14 个数组：8 个几何/索力矩阵 + 6 个应力通道矩阵 |
| `section/main_arch_octagon.txt` | **合成**八边形空心截面的纤维划分（demo 用，非真实桥），供应力计算用 |

demo 规模为 **k = 6（控制点）、m = 12（索）**，`rank(C1) = 2`；论文实桥算例不随包分发，
两者不要混用数值。

14 个数组均由同一套 demo 模型导出；**应力控制以该 `.npz` 内的矩阵为准**，
不要与论文实桥算例混用。
其中 `dzg_dead`、`dzg_stress_ImpactMatrix` 一并导出备查、优化器不直接消费，
`ProcessContext.from_npz` 实际装载 12 个（见 `optimize/process.py` 的 `MATRIX_KEYS`）。

换自己的算例不必改源码：设置环境变量 `CABLEFORCE_DATA_DIR` 指向你的数据目录即可
（`cableforce info` / `optimize` / `sweep` 与示例脚本都会跟随）。

---

## 6. 运行 demo：验证全流程

demo 的目的不是复现论文中的控制效果，而是让人用一条命令跑通阶段③，
并用 `tests/` 检查流程是否通。以默认参数为例：
```bash
python examples/02_optimize_from_matrices.py --delta 30 --objective balance --arch 100
```

应得到：

- 12 根 `Z_T`（demo m = 12），全部为有限值；
- `info` 中包含 `method` / `feasible` / `norm` 等字段；
- 不保证 `feasible=True`：缩减 demo 的索力容量有限，默认 K=2.5 下可能报不可行；
  这属于预期，不代表代码错误。

`examples/03_verify_construction.py --z Z_T.npy` 会继续跑正装与 `forward_check`；
它打印的控制点位移和闭环误差只用于确认链路跑通，**不作为控制效果评价**。

```bash
# 流程冒烟测试（4 个用例；不校验 eps 或任何具体数值）
python -m pytest -q
```

> 论文中的实桥控制效果与数值见论文；本仓库的合成 demo 不用于复现这些结果。
> 要得到自己的控制效果，请用真实桥例（设置 `CABLEFORCE_DATA_DIR`）。

---

## 7. 已知限制

1. 阶段①②④ 依赖 OpenSeesPy；阶段③ 完全独立。
2. `Z_T` 是**无应力参考力**，不是现场张拉力：默认只约束各阶段**实际索力**。
   若需按“张拉力”口径约束 `Z_T` 本身，用 `tension_cap=...`。
3. 影响矩阵是线性叠加结果，适用于线弹性施工阶段分析；材料非线性显著时需重新标定。
4. 仓库自带的算例是**缩减后的合成 demo**（见 `cableforce/data/README.md`），
   只用于跑通流程与冒烟测试；它不代表任何实际桥梁，也**不用于控制效果或设计值的精确验证**。
   实桥控制效果必须用真实桥例（设置 `CABLEFORCE_DATA_DIR`）。

> **实桥算例与控制效果**：本仓库不包含真实桥例。实桥的线形/索力/应力控制效果与验证图
> 见论文（投稿中）；公开 demo 只用于流程演示，不作为控制效果依据。

---

## 8. 许可与引用

- 许可证：**GNU General Public License v3.0 or later**（GPL-3.0-or-later），全文见 `LICENSE`。
- Copyright (C) 2026 Hongtao He &lt;htao_he@163.com&gt;
- 引用方式见 `CITATION.cff`；配套论文正在投稿 *Advances in Engineering Software*，
  录用后会在此补充卷期与 DOI。

> GPLv3 是**传染性（copyleft）**许可证：基于本代码的衍生作品若对外分发，
> 也必须以 GPLv3 开源。如果希望被闭源商业软件调用，请改用 LGPL 或另行授权。
