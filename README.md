# pyhs3-paper-validation

[![DOI](https://zenodo.org/badge/1501392014.svg)](https://zenodo.org/badge/latestdoi/1501392014)

Inputs, scripts, and results behind the validation section of the paper
describing [pyhs3](https://github.com/scipp-atlas/pyhs3) v0.5.0
([10.5281/zenodo.25366915](https://doi.org/10.5281/zenodo.25366915)), the
Python implementation of the HEP Statistics Serialization Standard (HS³),
version 0.2, and the pyhs3 v0.5.0 benchmarks tracked in
[scipp-atlas/pyhs3#456](https://github.com/scipp-atlas/pyhs3/issues/456).

## Contents

| Paper item | Data | Script |
|---|---|---|
| Fig. 2, HH→bbγγ profile scan | `scans/bbyy_nlls.json` | `figures/plot_validation_scans.py` |
| §5.3, agreement with pyhf | `pyhf/simplemodel/` | `pyhf/pyhf_simplemodel_agreement.py` |
| Benchmarks (not in the paper; [pyhs3#456](https://github.com/scipp-atlas/pyhs3/issues/456)) | `benchmarks/results/` | `benchmarks/run_section6.sh`, `benchmarks/run_hww_profiled.sh`, `benchmarks/run_side_now.sh` |

A comparison of the ATLAS VH→WW\* likelihood with xRooFit was in earlier
drafts of the paper and is in v1.0.0 of this repository; the paper no longer
includes it.

## Provenance

**VH→WW\*** (ATLAS, JHEP 08 (2025) 034), used by the benchmarks only. The
workspace is HEPData resource 3969484, DOI [10.17182/hepdata.157861.v1/r1](https://doi.org/10.17182/hepdata.157861.v1/r1), in HS³ 0.2.
Ten of its samples repeat 20 `normsys` modifier names, each with the same
parameter. `hww/dedup_hww_modifiers.py` renames the second occurrence and
keeps the parameter, because pyhs3 requires unique names.

**HH→bbγγ** (ATLAS, Phys. Lett. B 876 (2026) 140280). The workspace is HEPData
resource 4345316, DOI [10.17182/hepdata.160696.v2/r1](https://doi.org/10.17182/hepdata.160696.v2/r1).

- `scans/bbyy_nlls.json` is a verbatim copy of `bbyy_nlls.json` from
  [scipp-atlas/workspace-scripts@cb1e41e](https://github.com/scipp-atlas/workspace-scripts/tree/cb1e41e2ad8a690895db737c9f8b2a9005b4aff0).
  It was produced by `pyhs3_eval/eval_simple_muscan.py` in that repository,
  which evaluates pyhs3 at the conditional best-fit parameters of the quickFit
  scan `scans/WS-bbyy-non-resonant-non-param-isofix_muscan.json`.
- That scan used a local copy of the workspace that differs from the HEPData
  file only by an `nbins` key on the axes of the 18 unbinned datasets.
  Every value is identical.
- The absolute values differ by W ln n_ch = 1675.80 (see the paper, §3.4).

**pyhf** (§5.3). `pyhf/simplemodel/` holds the pyhf example models used in the
pyhs3 test suite. The comparison on the ATLAS SUSY-2018-31 likelihoods
(HEPData [10.17182/hepdata.89408.v3/r2](https://doi.org/10.17182/hepdata.89408.v3/r2))
is `tests/test_hifa_sbottom.py` in pyhs3 v0.5.0.

**Benchmarks** ([pyhs3#456](https://github.com/scipp-atlas/pyhs3/issues/456)). Measured on 2026-12-02 on the UChicago ATLAS
Analysis Facility, one core of an AMD EPYC 7402.

- The measurements used pyhs3 commit ba9d654. The only code change between
  that commit and v0.5.0 is a check on generic expressions before SymPy
  evaluates them (pyhs3 PR #451). It leaves every expression's result unchanged,
  adds about 0.1 ms per distinct expression, and does not touch the VH→WW*
  model, which has no expressions.
- `benchmarks/results/environment_ba9d654.txt` lists the full environment and
  the run conditions.
- `hww_c.pyspy.txt.gz` is the sampling profile of the VH→WW* C-backend compile.
- The toy models in `benchmarks/batching/` are generated workspaces with one
  and five categories.

## Running

Requires [pixi](https://pixi.sh).

```bash
pixi run fetch          # download the inputs and check their content hashes
pixi run figures        # Figure 2 into figures/
pixi run pyhf-agreement
bash benchmarks/run_section6.sh   # benchmarks; long-running, Linux (taskset)
```

The environment in `pixi.lock` pins pyhs3 0.5.0 with the versions used for the
measurements: Python 3.12.14, PyTensor 3.3.2, JAX 0.10.2, NumPy 2.5.3 and
iminuit 2.33.0.

## Releasing

```bash
pixi run -e release bump 1.0.1   # updates CITATION.cff and .zenodo.json, commits, tags v1.0.1, pushes
```

Then publish a GitHub release for the tag; Zenodo archives it.

## Citation

See `CITATION.cff`. Each release is archived on Zenodo.
