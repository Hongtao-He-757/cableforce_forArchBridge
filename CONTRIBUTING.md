# 贡献指南

感谢关注 `cableforce`。本项目是学术型工程软件，欢迎以 Issue 形式反馈问题，
也接受小型、聚焦的 Pull Request。

## 1. 环境

| 项 | 要求 |
|---|---|
| Python | **3.9**（当前唯一完整验证过的版本；`openseespy` 的轮子对版本较敏感） |
| 核心依赖 | numpy / pandas / scipy / cvxpy / openpyxl / tqdm |
| 可选：有限元 | `openseespy`（阶段①②④ 需要） |
| 可选：渲染 | `pyvista` + `vtk` |

```bash
git clone <repo-url>
cd cableforce_forArchBridge
python -m venv .venv && . .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e .[test]                          # 只跑阶段③
# 需要完整流程时： pip install -e .[opensees,viz,test]
```

## 2. 跑测试

改动后至少保证下面两条通过：

```bash
pytest -q                     # 4 个流程用例；demo 不校验具体数值
python -m cableforce.cli info # 冒烟：能读到包内 demo 数据
```

**不要给 demo 加 `eps` / `max|dz|` / 索力等硬编码数值断言**。`cableforce/data/` 是缩减后的
合成算例，只用于验证流程；论文实桥数值请用真实桥例单独做回归，并放在不随公开 demo 发布的
测试里。如果算法改动导致流程行为变化，请在 PR 描述里说明原因。

## 3. 代码约定

- 一律 **UTF-8 + LF**，Python 文件首行 `# -*- coding: utf-8 -*-`。
- 公开函数/类要有 docstring，参数用 `参数 / 返回` 分段（与现有模块保持一致）。
- 新增模块请放进对应的阶段子包：`model` / `influence` / `optimize` / `verify`。
- **不要**在代码里写死绝对路径；数据路径统一走 `cableforce.config`。
- **不要**把 `openseespy` 的 import 提到包顶层——它必须是可选依赖，
  缺失时不能让 `import cableforce` 失败。
- 提交前请删除 `__pycache__/`、`build/`、`*.egg-info/`（`.gitignore` 已覆盖）。

## 4. 提交与 PR

提交信息建议用 Conventional Commits 简写：

```
feat(optimize): 支持逐索 tension_cap 上限
fix(cli): gap 显示单位由比例改为百分比
docs(readme): 补充 Python 版本矩阵
test: 增加约束组装的边界用例
```

PR 请包含：**改动动机**、**影响范围**、**如何验证**（贴命令与输出）。
涉及数值结果变化的改动，请附修改前后的对比表。

## 5. 数据

仓库内的 `cableforce/data/` 是**修改后的示意算例**，用于演示与回归测试。

- **不要**提交真实工程数据、实测索力、甲方图纸或任何受限资料；
- 需要新算例时，请在 PR 中说明来源与可公开性，并更新 `cableforce/data/README.md`。

## 6. 许可

本项目以 **GPL-3.0-or-later** 发布。提交 PR 即表示你同意将自己的贡献
以同一许可证授权（inbound = outbound）。请勿引入与本许可证不兼容的第三方代码；
若必须引用，请在 PR 中注明来源与许可证，并新增 `THIRD_PARTY_NOTICES.md` 条目。

## 7. 报告问题

请附上：

1. 复现命令与完整报错栈；
2. `python -c "import cableforce; print(cableforce.__version__)"` 的输出；
3. 操作系统、Python 版本、`numpy/scipy/cvxpy` 版本；
4. 若与数值有关，附上 `cableforce optimize --delta <值> --json` 的输出。
