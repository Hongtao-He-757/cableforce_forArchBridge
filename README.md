# cableforce　v1.0.0

[中文](https://github.com/Hongtao-He-757/cableforce_forArchBridge/blob/main/README.zh-CN.md) | **English**

[![CI](https://github.com/Hongtao-He-757/cableforce_forArchBridge/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Hongtao-He-757/cableforce_forArchBridge/actions/workflows/ci.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24754226.svg)](https://doi.org/10.5281/zenodo.24754226)
[![Python](https://img.shields.io/badge/python-3.9-blue.svg)](https://www.python.org/)

**Cable-force optimization and construction-process verification for cable-stayed
(cantilever-erection) arch bridges.**

The package walks through four stages:

> **① modeling** → **② influence-matrix extraction** → **③ cable-force optimization**
> → **④ erection-process replay**

> The method and implementation correspond to a paper submitted to
> *Advances in Engineering Software*.

> **Scope.** The bundled `cableforce/data/` is a **reduced synthetic demo**, not a
> real bridge. It exists only to make the four-stage workflow runnable end to end.
> It is **not** used for control-effect validation, design values, or reproducing
> the paper's numbers. Real-bridge control effects are presented in the paper with
> the actual bridge case; the demo output must not be used as a design or
> construction-control basis.

## 0. Quick start (demo)

Audience: researchers and engineers in bridge construction control / structural
optimization, and anyone who wants a runnable example before plugging in their own
bridge case.

```bash
git clone https://github.com/Hongtao-He-757/cableforce_forArchBridge.git
cd cableforce_forArchBridge
pip install -e .[test]         # not on PyPI yet; install from source
cableforce info                # matrix sizes and rank
cableforce optimize --delta 30 --objective balance --arch 100
```

`cableforce info` prints (the bundled demo does **not** need OpenSees):

```
rank(C1) = 2
k = 6 (control points), m = 12 (cables)
```

`cableforce optimize ...` prints a `[solve]` line and 12 values of `Z_T`.
The demo may report `feasible=False`: the reduced case is not a design case, and
the demo is only meant to exercise the workflow. It is **not** expected to match
the paper's `eps`, `max|dz|`, or cable-force values.

Stage ③ (optimization) does **not** need OpenSees. For stages ①/②/④ add:

```bash
pip install -e .[opensees,viz]
```

You can also run without installing: `python -m cableforce.cli info`.

## 1. What each stage does

### Stage ① — modeling

| Item | Content |
|---|---|
| Input | Modeling workbook (materials, sections, nodes, elements, rigid links, boundaries, fiber sections, cable table, construction-stage table) + section-fiber text |
| Processing | clean/read → build material/section objects → build the OpenSees model → assemble by stage |
| Output | a staged OpenSees model (nodes, elements, initial strain, self-weight, stage loads) |

### Stage ② — influence matrices

| Symbol | Shape | Meaning |
|---|---|---|
| `C1` | k × 2 | closure-segment initial strain → vertical displacement at arch control points |
| `C2` | 2 × m | cable force → horizontal displacement of the closure segment |
| `dzg_dead` | k × 1 | self-weight → arch control-point displacement |
| `dxg_dead` | 2 × 1 | self-weight → closure-segment displacement |
| `ImpactMatrix` | k × 6 × m | cable force → per-stage tower deviation |
| `Cable_matrix` | k × m × m | cable force → per-stage actual cable force |
| stress channels | … | same structure as above |

The linear prediction used by stage ③ and checked in stage ④ is

```
dz(T) = A · T + b,    A = C1 @ C2,    b = C1 @ dxg_dead
```

The bundled demo has k = 6, m = 12. The code does not hard-code k/m; real cases
are selected with `CABLEFORCE_DATA_DIR` or explicit paths.

### Stage ③ — cable-force optimization

Four constraint families, applied over all construction stages:

```
arch shape      |A·T + b|                       ≤ δ_arch
tower deviation |ImpactMatrix·T + dxg_vector|   ≤ δ_tower
cable force     10 ≤ Cable_matrix·T + b         ≤ U = fpk·A / K
arch stress     cable_stress_matrix·T + b       ≤ σ_allow
```

Two objectives:

- **floor** — a three-layer lexicographic convex program:
  `min t` (accuracy floor `eps`) → `min s` (minimum cable force on that floor)
  → `min ‖Z_T‖²` (uniqueness).
- **balance** — layered min-max → lexicographic → 2-norm with a two-tier penalty.

### Stage ④ — erection-process replay

| Item | Content |
|---|---|
| Forward construction | tension, cast, and remove cables stage by stage until closure |
| Measurement | vertical displacement of the k arch control points, `dz_forward` |
| Closed-loop error | `max│dz_forward − (A·T + b)│` — the actual consistency check |
| Identity check | `‖W·dz‖` with `W` the left null space of `C1`; should be ~0 and is **not** a validation by itself |
| Output | 4-column cable-force table: element id / cable position / force / construction stage |

> In the demo this stage only checks that the replay and `forward_check` plumbing
> run. It does **not** evaluate real-bridge control effects.

## 2. Install

Tested with Python **3.9.21** (conda env `python39-opensees`), with numpy,
pandas, scipy, cvxpy 1.6.5, openseespy, pyvista 0.45.2, vtk 9.4.2.
Stage ③ is verified on 3.9; 3.10+ is expected to work but is not in CI yet.
Stages ①/②/④ need `openseespy`; prefer a Python 3.9 environment for them.

```bash
# 1) demo / stage ③ only (no OpenSees)
pip install -e .[test]

# 2) full workflow (stages ①/②/④ + optional visualization)
pip install -e .[opensees,viz,test]

# 3) runtime dependencies only (if you just want to read the source)
pip install numpy pandas scipy cvxpy openpyxl tqdm
```

`openseespy` wheels are sensitive to the Python version; if installation fails,
try Python 3.9 first. `requirements.txt` is the full list (including the optional
OpenSees / pyvista / vtk / pytest packages).

## 3. Usage

### 3.1 Command line

```bash
cableforce info                                                # matrix sizes and rank
cableforce optimize --delta 30 --objective balance --arch 100  # demo workflow
cableforce optimize --delta 30                                 # floor mode
cableforce optimize --delta 30 --json                          # machine-readable
cableforce sweep --deltas 10 20 25 30 32                       # tower-limit sweep
```

Without installing, use `python -m cableforce.cli ...`.

### 3.2 Scripts

```bash
python examples/01_build_model_and_matrices.py     # stages ①/② (minutes, needs OpenSees)
python examples/02_optimize_from_matrices.py --objective balance --arch 100 --save Z_T.npy
python examples/03_verify_construction.py --z Z_T.npy          # stage ④ (needs OpenSees)
python examples/04_visualize_model.py --undeformed             # optional rendering
```

`examples/03` derives the control-point ids and the last construction stage from
the workbook, so it follows the demo / real case instead of hard-coded ids.

### 3.3 Python API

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
print(info["method"], info["feasible"], Z_T.shape)
```

## 4. Demo data and your own case

The demo files live in `cableforce/data/` and are installed with the package:

| File | Content |
|---|---|
| `example_bridge_model.xlsx` | modeling input: materials, sections, nodes, elements, cables, stages |
| `example_bridge_matrices.npz` | 14 stage-② arrays (8 geometry/cable-force + 6 stress channels) |
| `section/main_arch_octagon.txt` | **synthetic** hollow-octagon fiber layout (demo only, not a real bridge) |

The demo is a **synthetic, reduced case** (k = 6, m = 12). It is not a real bridge,
does not reproduce the paper's values, and must not be used for control-effect
validation.

To use your own case, no source changes are required:

```python
from cableforce.optimize import ProcessContext
ctx = ProcessContext.from_npz("/path/to/your_matrices.npz", loader=None)
```

```bash
# Windows
set CABLEFORCE_DATA_DIR=D:\my_cases\bridge_A
# Linux / macOS
export CABLEFORCE_DATA_DIR=/home/me/cases/bridge_A
```

`cableforce info` / `optimize` / `sweep` and the examples follow the variable.

## 5. Tests

```bash
python -m pytest -q
```

`tests/test_smoke.py` contains **four process tests**:

1. matrix dimensions of the demo npz;
2. assembly of the four constraint blocks;
3. the documented `balance` call returns a finite `Z_T` of shape `(m, 1)`;
4. `forward_check` closes the loop for a synthetic `dz`.

They deliberately contain **no `eps` / `max|dz|` / cable-force assertion**: the
demo is a workflow example, not a numerical validation case. For a real-bridge
regression, keep a separate test suite with your own case and reference values.

## 6. Known limitations

1. Stages ①/②/④ need OpenSeesPy; stage ③ is independent.
2. `Z_T` is an **unstressed reference force**, not the field tensioning force.
   By default only the actual stage cable forces are constrained; use
   `tension_cap=...` to constrain `Z_T` itself.
3. Influence matrices assume linear superposition (linear-elastic staged
   analysis). Significant material nonlinearity requires recalibration.
4. The bundled case is a synthetic demo; it is not a real bridge and is not used
   for control-effect or design-value validation. Use a real bridge case
   (`CABLEFORCE_DATA_DIR`) for that purpose.

## 7. License and citation

- License: **GNU General Public License v3.0 or later** (GPL-3.0-or-later).
  See `LICENSE`.
- Copyright (C) 2026 Hongtao He &lt;htao_he@163.com&gt;
- Citation metadata: `CITATION.cff`. The accompanying paper is under review at
  *Advances in Engineering Software*; volume/DOI will be added after acceptance.

> GPLv3 is a copyleft license: distributed derivative works must also be released
> under GPLv3. If you need to call this code from a closed-source product,
> consider LGPL or a separate commercial license.
