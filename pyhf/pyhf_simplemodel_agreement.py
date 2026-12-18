"""F20: measure pyhs3 vs pyhf logpdf agreement on the simplemodel test fixtures.

Mirrors tests/test_histfactory.py::test_simplemodel_{uncorrelated,correlated}_pyhf
but prints the actual differences instead of asserting pytest.approx defaults.
Run: pixi run pyhf-agreement   (fixtures copied from pyhs3 tests/test_histfactory)
"""

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pyhf

import pyhs3

D = Path(__file__).resolve().parent / "simplemodel"


def load(name):
    return json.loads((D / name).read_text())


def obs(ws):
    for d in ws.data.root:
        if d.name == "obsData_singlechannel":
            return np.array(d.contents)
    raise RuntimeError


print("pyhf", pyhf.__version__, "pyhs3", pyhs3.__version__)
for kind in ["uncorrelated", "correlated"]:
    wpf = pyhf.Workspace(load(f"simplemodel_{kind}-background_hifa.json"))
    mpf = wpf.model()
    dpf = wpf.data(mpf)
    wph = pyhs3.Workspace(**load(f"simplemodel_{kind}-background_hs3.json"))
    mph = wph.model(0)
    o = obs(wph)
    print(f"== {kind}: pyhf par_names={mpf.config.par_names}")
    maxabs = maxrel = 0.0
    if kind == "uncorrelated":
        grid = [[i, j, k] for i in [0.1, 1.0] for j in [0.1, 1.0] for k in [0.1, 1.0]]
    else:
        grid = [[i, j] for i in [0.1, 1.0] for j in [-1.0, 0.0, 1.0]]
    for pars in grid:
        if kind == "uncorrelated":
            ph = {"model_singlechannel_observed": o, "mu": np.array(pars[0]),
                  "uncorr_bkguncrt_0": np.array(pars[1]),
                  "uncorr_bkguncrt_1": np.array(pars[2]), "Lumi": np.array(1.0)}
            pf = pars
        else:
            ph = {"model_singlechannel_observed": o, "mu": np.array(pars[0]),
                  "alpha_correlated_bkg_uncertainty": np.array(pars[1]),
                  "Lumi": np.array(1.0)}
            pf = [pars[1], pars[0]]
        a = float(np.asarray(mpf.logpdf(pf, dpf)).ravel()[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b = float(mph.logpdf("model_singlechannel", **ph))
        d = abs(a - b)
        maxabs = max(maxabs, d)
        maxrel = max(maxrel, d / abs(a))
        print(f"pars={pars} pyhf_logpdf={a:.15g} pyhs3_logpdf={b:.15g} absdiff={d:.3e}")
    print(f"max |dlogpdf|={maxabs:.3e}  max rel={maxrel:.3e}")
