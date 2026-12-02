# 示例数据说明

本目录的数据是**缩减后的合成演示算例**：与真实桥梁无关，只用于复现
「建模 → 影响矩阵 → 索力优化 → 正装流程」的完整链路，以及 `tests/` 的冒烟测试。
它**不用于控制效果、设计值或论文数值的精确验证**；实桥控制效果见论文，或使用自己的真实桥例。
数据中出现的截面/材料命名仅沿用建模阶段的内部命名，不代表任何实际工程。

| 文件 | 内容 | 用途 |
|---|---|---|
| `example_bridge_model.xlsx` | 材料、截面、节点、单元、刚臂、边界、纤维截面、索力表、施工阶段表 | 阶段① 建模输入；`cableforce.model.loader.ModelDataLoader` 读取 |
| `example_bridge_matrices.npz` | 14 个数组：8 个几何/索力矩阵 + 6 个应力通道矩阵 | 阶段③ 索力优化的直接输入；`ProcessContext.from_npz` 装载其中 12 个 |
| `section/main_arch_octagon.txt` | **合成**八边形空心截面的纤维划分（demo 用，非真实桥） | 截面应力计算 `SectionStressAnalyzer` 使用 |

## 数据口径

- 规模：`k = 6`（主拱控制点）、`m = 12`（扣背索）、`n_g = 2`（嵌补段自由度），
  `rank(C1) = 2`，因此存在 `k − r = 4` 条线性恒等式。
- 论文实桥算例不随包分发；本 demo 与论文数值不要混用。
- 14 个数组均由同一套 demo 模型导出（`example_bridge_model.xlsx`）；
  做应力控制时以 `.npz` 内的矩阵为准，不要与论文实桥算例混用。
- `dzg_dead` 与 `dzg_stress_ImpactMatrix` 一并导出备查，优化器不直接消费。
- 文件内容（如 Excel 的工作表名）沿用建模阶段的内部命名，仅为保持与生成脚本一致，
  与文件名无关。

## 使用自己的算例

无需改动源码，两种方式二选一：

```python
# 方式一：调用时显式传路径
from cableforce.optimize import ProcessContext
ctx = ProcessContext.from_npz("/path/to/your_matrices.npz", loader=None)
```

```bash
# 方式二：设置环境变量，所有默认路径随之改变
set CABLEFORCE_DATA_DIR=D:\my_cases\bridge_A          # Windows
export CABLEFORCE_DATA_DIR=/home/me/cases/bridge_A    # Linux / macOS
```

`cableforce info` / `cableforce optimize` / `cableforce sweep` 与 `examples/` 下的脚本
都会跟随该环境变量。

## 许可

示例数据随代码一同以 GPL-3.0-or-later 发布，可自由用于研究与教学；
若用于论文或工程报告，请注明来源。
