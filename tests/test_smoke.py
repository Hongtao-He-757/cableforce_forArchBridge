# -*- coding: utf-8 -*-
"""Demo smoke tests: check the *process*, not a specific numerical result.

The bundled ``cableforce/data/`` is a reduced synthetic demo case used to
exercise the pipeline

    建模 → 影响矩阵 → 索力优化 → 正装闭环验证

It is **not** a real bridge case and is **not** meant to reproduce the
paper's control-effect numbers.  Therefore these tests assert shapes,
finiteness and plumbing only; they deliberately contain no ``eps`` (or
``max|dz|`` / cable-force) reference value.

    pytest -q
    # or directly:
    python tests/test_smoke.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cableforce.config import MATRIX_NPZ, MODEL_XLSX, SECTION_DIR, SECTION_TXT


def _load_ctx():
    """Load the bundled demo workbook + matrices (stage ③, no OpenSees)."""
    from cableforce.model.loader import ModelDataLoader
    from cableforce.optimize.process import ProcessContext

    loader = ModelDataLoader(
        excel_path=MODEL_XLSX,
        sec_stress_folder=SECTION_DIR,
        sec_stress_filename=SECTION_TXT,
        verbose=False,
    )
    return ProcessContext.from_npz(MATRIX_NPZ, loader=loader)


def test_matrix_shapes():
    """The demo npz is internally consistent for its actual k / m."""
    with np.load(MATRIX_NPZ) as d:
        k = d["C1"].shape[0]
        m = d["C2"].shape[1]
        assert d["C1"].shape == (k, 2)
        assert d["C2"].shape == (2, m)
        assert d["Cable_matrix"].shape == (k, m, m)
        assert d["ImpactMatrix"].shape == (k, 6, m)
        assert d["dxg_dead"].shape == (2, 1)


def test_constraint_assembly():
    """Four constraint blocks assemble for the demo's actual cable count."""
    from cableforce.optimize.constraint import _assemble_constraints

    with np.load(MATRIX_NPZ) as d:
        m = d["C2"].shape[1]
        blocks, N, _still = _assemble_constraints(
            d["C1"], d["C2"], d["dxg_dead"], 5.0,
            ImpactMatrix=d["ImpactMatrix"],
            dxg_vector=d["dxg_vector"],
            target_Kouta=30.0,
            Cable_matrix=d["Cable_matrix"],
            cableForce_dxg_vector=d["cableForce_dxg_vector"],
            target_cableForce=10.0,
        )

    cats = [b.category for b in blocks]
    assert "arch" in cats
    assert "tower" in cats
    assert N == m
    assert all(b.A.shape[1] == N for b in blocks)


def test_balance_process():
    """The documented demo run returns a usable ``Z_T`` (process check only).

    The demo may report ``feasible=False`` with the default safety factor
    because the reduced case is not a design case.  That is acceptable
    here; the test only guarantees that the stage-③ plumbing runs and
    returns finite values of the right shape.
    """
    pytest.importorskip("cvxpy")

    from cableforce.optimize.process import CalcAllProcess

    ctx = _load_ctx()
    T, C1, C2, dxg, IM, dxv, info = CalcAllProcess(
        ctx, "左塔", 100, 30, 10, 5, flag=[1, 1, 1, 1]
    )

    m = ctx.C2.shape[1]
    assert T.shape == (m, 1)
    assert np.isfinite(T).all()
    assert info["N"] == m
    assert isinstance(info["method"], str)
    assert "feasible" in info
    # No eps / max|dz| / cable-force assertion: the demo is not a
    # validation case and must not be pinned to paper numbers.


def test_forward_check_plumbing():
    """``forward_check`` closes the loop for a synthetic dz.

    This exercises the stage-④ verification function without OpenSees by
    feeding it the linear prediction ``A·T + b`` itself.
    """
    from cableforce.optimize.process import CalcAllProcess
    from cableforce.verify.forward import forward_check

    pytest.importorskip("cvxpy")

    ctx = _load_ctx()
    T, *_ = CalcAllProcess(
        ctx, "左塔", 100, 30, 10, 5, flag=[1, 1, 1, 1]
    )

    pred = ctx.C1 @ ctx.C2 @ np.asarray(T, dtype=float).ravel() \
        + np.ravel(ctx.C1 @ ctx.dxg_dead)
    res = forward_check(pred, T, {
        "C1": ctx.C1, "C2": ctx.C2, "dxg_dead": ctx.dxg_dead,
    })

    assert res["k"] == ctx.C1.shape[0]
    assert res["max_abs_err"] < 1e-8
    assert np.isfinite(res["identity"])
    assert res["rank_C1"] == 2


if __name__ == "__main__":
    for fn in (
        test_matrix_shapes,
        test_constraint_assembly,
        test_balance_process,
        test_forward_check_plumbing,
    ):
        print(f"[run] {fn.__name__}")
        fn()
    print("全部通过（流程冒烟，无数值断言）")
