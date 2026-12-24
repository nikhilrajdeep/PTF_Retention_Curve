"""
IVG (improved van Genuchten) ensembles: the torch-free engine must reproduce the
PyTorch code of the training notebook (tests/ivg_reference.py).

    pytest -q tests/test_ivg.py               (needs torch + scikit-learn)
"""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
BUNDLE = ROOT / "models" / "ptf_model_bundle"

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

import ivg_reference as ref                     # noqa: E402
from ptf_engine import core                     # noqa: E402
from test_engine import random_soils            # noqa: E402

INPUT_SETS = ("SSC", "SSCBD", "SSCOC", "SSCBDOC")
PF = core.pf_grid(-2.0, 7.0, 0.05)


@pytest.mark.parametrize("input_set", INPUT_SETS)
def test_members_match_torch(input_set):
    run = BUNDLE / core.run_key("IVG", input_set)
    en = core.Ensemble.load(BUNDLE, "IVG", input_set)
    assert en.n_members == 10
    assert en.features == ref.load_members(run)[0]
    X = random_soils(en.features)
    th_t, lk_t, par_t = ref.predict_members(run, X, PF)
    th_n, lk_n, par_n = en.predict_members(X, PF, PF)
    assert np.abs(th_t - th_n).max() < 1e-5
    for name in ("theta_r", "theta_s", "alpha", "n", "log10_ksat", "tau"):
        assert np.abs(par_t[name] - par_n[name]).max() < 1e-5
    # Below 1e-15 cm/d K is the round-off of a sum that has reached zero.
    vis = lk_t > -15
    assert np.abs(lk_t - lk_n)[vis].max() < 1e-3


@pytest.mark.parametrize("input_set", INPUT_SETS)
@pytest.mark.parametrize("use_numba", [True, False])
def test_area_path_matches_torch(input_set, use_numba):
    if use_numba and not core.HAS_NUMBA:
        pytest.skip("numba not installed")
    en = core.Ensemble.load(BUNDLE, "IVG", input_set)
    X = random_soils(en.features, n=300, seed=1)
    counts = np.random.default_rng(2).integers(1, 6, len(X))
    pf = PF[PF <= 5.0]                      # wetter than the round-off zone above
    run = BUNDLE / core.run_key("IVG", input_set)
    th_t, lk_t, par_t = ref.predict_members(run, X, pf)
    pts_t = ref.predict_members(run, X, [2.0, 4.2])[0]
    w = counts / counts.sum()

    out = en.predict_area(X, counts, pf, [2.0, 4.2], use_numba=use_numba)
    assert np.abs(out["curve_theta"] - np.einsum("mnp,n->mp", th_t, w)).max() < 1e-5
    assert np.abs(out["curve_log10k"] - np.einsum("mnp,n->mp", lk_t, w)).max() < 1e-3
    assert np.abs(out["points_mean"] - pts_t.mean(0)).max() < 1e-5
    assert np.abs(out["log10ks_mean"] - par_t["log10_ksat"].mean(0)).max() < 1e-5


@pytest.mark.parametrize("input_set", INPUT_SETS)
def test_curves_are_physical(input_set):
    en = core.Ensemble.load(BUNDLE, "IVG", input_set)
    X = random_soils(en.features, n=300, seed=3)
    th, lk, p = en.predict_members(X, PF, PF)
    assert (p["theta_r"] <= p["theta_s"] / 20 * (1 + 1e-6)).all()
    assert np.diff(th, axis=2).max() < 1e-6      # theta never rises with suction
    assert np.diff(lk, axis=2).max() < 1e-5      # neither does K
    assert (lk <= p["log10_ksat"][:, :, None] + 1e-5).all()
