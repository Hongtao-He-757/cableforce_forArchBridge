# Contributing

Thanks for your interest in `cableforce`. This is an academic engineering software
project. Issues are welcome, and small, focused pull requests are accepted.

## 1. Environment

| Item | Requirement |
|---|---|
| Python | **3.9** (the only fully validated version; `openseespy` wheels are version-sensitive) |
| Core dependencies | numpy / pandas / scipy / cvxpy / openpyxl / tqdm |
| Optional: finite element | `openseespy` (needed by stages ①②④) |
| Optional: rendering | `pyvista` + `vtk` |

```bash
git clone <repo-url>
cd cableforce_forArchBridge
python -m venv .venv && . .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e .[test]                          # demo / stage ③ only
# full workflow: pip install -e .[opensees,viz,test]
```

Python 3.10+ is expected to work for stage ③, but CI currently runs Python 3.9.
Use a Python 3.9 environment for stages ①/②/④.

## 2. Run the tests

After a change, at least these two commands should pass:

```bash
pytest -q                     # 4 process smoke tests; the demo has no fixed numerical reference
python -m cableforce.cli info # smoke: the bundled demo data can be read
```

**Do not add hard-coded numerical assertions** (`eps`, `max|dz|`, cable force, etc.)
to the demo. `cableforce/data/` is a reduced synthetic case used only to verify the
workflow. Real-bridge regression values belong in a separate test suite using your
own case, and should not be published with the public demo. If an algorithm change
alters the workflow behavior, explain why in the pull request.

## 3. Code conventions

- Use **UTF-8 + LF**; every Python file starts with `# -*- coding: utf-8 -*-`.
- Public functions/classes need docstrings; use `Parameters / Returns` sections.
- Put new modules in the corresponding stage subpackage: `model` / `influence` /
  `optimize` / `verify`.
- Do **not** hard-code absolute paths; use `cableforce.config` for data paths.
- Do **not** import `openseespy` at package top level. It must remain an optional
  dependency, so `import cableforce` works without it.
- Remove `__pycache__/`, `build/`, and `*.egg-info/` before committing
  (`.gitignore` already covers them).

## 4. Commits and pull requests

Conventional Commits are recommended:

```text
feat(optimize): support per-cable tension_cap
fix(cli): report gap as a percentage
docs(readme): add Python version matrix
test: add a constraint-assembly edge case
```

A pull request should include: **motivation**, **scope**, and **how to verify**
(commands and output). Changes that affect numerical results should include a
before/after comparison table.

## 5. Data

`cableforce/data/` is a **reduced synthetic demo** used for workflow checks and
smoke tests.

- Do **not** submit real engineering data, measured cable forces, client drawings,
  or any restricted material.
- For a new demo case, explain its origin and publicability in the pull request,
  and update `cableforce/data/README.md`.

## 6. License

This project is released under **GPL-3.0-or-later**. By submitting a pull request
you agree to license your contribution under the same terms (inbound = outbound).
Do not introduce third-party code that is incompatible with this license. If a
third-party component is unavoidable, note its source and license in the pull
request and add an entry to `THIRD_PARTY_NOTICES.md`.

## 7. Reporting issues

Please include:

1. the reproduction command and the full traceback;
2. the output of `python -c "import cableforce; print(cableforce.__version__)"`;
3. operating system, Python version, and `numpy` / `scipy` / `cvxpy` versions;
4. for numerical issues, the output of
   `cableforce optimize --delta <value> --json`.
