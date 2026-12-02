# Changelog

本文件记录本项目的所有重要变更。
格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [SemVer](https://semver.org/lang/zh-CN/)。

## Unreleased

## 1.0.0 - 2026-12-02

首次公开发布，对应投稿 *Advances in Engineering Software* 的软件实现。

### Added

- **阶段① 建模**：`model.loader.ModelDataLoader` 读取建模参数表；
  `model.bridge.CableStayedArchBridge` 建立 OpenSees 模型；
  `model.builder.BridgeBuilder` 按施工阶段装配；
  `model.materials` / `model.section_stress` 提供材料、截面与应力计算。
- **阶段② 影响矩阵**：`influence.arch.ArchTheoryDataExtraction` 提取
  C1 / C2 / dzg / dxg 及其应力矩阵；`influence.tower.TowerShapeControl.DetachCalc`
  得到扣塔偏位与逐阶段索力矩阵。
- **阶段③ 索力优化**：`optimize.constraint` 把四类约束统一为 `LinearConstraint`；
  `optimize.solver.CableForceOptimizer` 实现三层字典序凸优化
  （`balance` 与 `floor` 两种目标）；`optimize.floor` 提供
  `solve_floor` / `sweep_tower_limit`；`optimize.safety` 计算逐索索力上限；
  `optimize.process` 给出 `CalcAllProcess` / `CalcFloorProcess` 顶层入口。
- **阶段④ 验证与输出**：`influence.tower.TowerShapeControl.Formal_construction`
  正装施工全过程；`verify.forward.forward_check` 做闭环误差检验；
  `verify.table.CableForceTable` 输出 4 列索力表。
- **可视化（可选）**：`viz.opensees_vis.PyvistaModelDisplay`，按单元类型着色、
  支座/自由节点区分、支持变形轮廓与截图快捷键。
- 命令行入口：`cableforce info | optimize | sweep`。
- 示例脚本 `examples/01–04`，覆盖四个阶段与模型渲染。
- 随包分发的合成 demo（`cableforce/data/`），支持 `CABLEFORCE_DATA_DIR` 覆盖。
- 流程冒烟测试 `tests/test_smoke.py`：矩阵维度、约束组装、balance 求解、forward_check 接线，
  不校验具体数值。

### Changed

- 随包算例改为**缩减后的合成 demo**（k = 6, m = 12），只用于复现完整流程，
  不代表真实桥梁，也不用于控制效果或论文数值的精确验证；论文实桥算例不随公开包分发。
- `tests/test_smoke.py` 改为**流程冒烟测试**（4 个用例），移除 `eps` 数值断言；
  CI 同步改为流程冒烟，不再比较具体 `eps`。

### Fixed

- `TowerShapeControl.Formal_construction` 误用全局 `Bridge`（`NameError`），改为
  `self.Bridge.Inherent_node_load_data`；`examples/03` 改为从建模表读取控制点与
  最后一个施工阶段，适配 demo 的 6 控制点 / 5 阶段。
- `cableforce optimize` 与 `examples/02` 在 floor 不可行时不再因缺少 `eps` 抛 `KeyError`；
  `--json` 模式下求解日志改走 stderr，stdout 保持纯 JSON。
- `examples/01` 的 `--out` 默认改为当前目录 `matrix_from_example.npz`，避免覆盖随包 demo 数据。

### Notes

- 随包数据为合成 demo，只用于流程演示；实桥控制效果与图表见论文，不在 demo 中验证。
- 阶段①/②/④ 需要 OpenSeesPy；阶段③ 只依赖 numpy / scipy / cvxpy，可单独运行。
