# pyhs3-paper-validation

[![DOI](https://zenodo.org/badge/1501392014.svg)](https://zenodo.org/badge/latestdoi/1501392014)

Inputs, scripts, and results behind the validation and performance sections of
the paper describing [pyhs3](https://github.com/scipp-atlas/pyhs3) v0.5.0
([10.5281/zenodo.25366915](https://doi.org/10.5281/zenodo.25366915)), the
Python implementation of the HEP Statistics Serialization Standard (HS³),
version 0.2.

## Contents

| Paper item | Data | Script |
|---|---|---|
| Fig. 2, VH→WW* profile scans | `scans/muWH_nlls.json`, `scans/muZH_nlls.json`, built from `hww/reference/` | `hww/make_scan_inputs.py`, `figures/plot_validation_scans.py` |
| §5.2, −2 ln L at the archived best fit | `hww/hww_archived_fit_point.json` | `hww/check_hww_archived_point.py` |
| Fig. 3, HH→bbγγ profile scan | `scans/bbyy_nlls.json` | `figures/plot_validation_scans.py` |
| §5.4, agreement with pyhf | `pyhf/simplemodel/` | `pyhf/pyhf_simplemodel_agreement.py` |
| Table 2 and §6 | `benchmarks/results/` | `benchmarks/run_section6.sh`, `benchmarks/run_hww_profiled.sh`, `benchmarks/run_side_now.sh` |

## Provenance

**VH→WW\*** (ATLAS, JHEP 08 (2025) 034). The workspace is HEPData resource
3969484, DOI [10.17182/hepdata.157861.v1/r1](https://doi.org/10.17182/hepdata.157861.v1/r1), in HS³ 0.2.

- Ten of its samples repeat 20 `normsys` modifier names, each with the same
  parameter. `hww/dedup_hww_modifiers.py` renames the second occurrence and
  keeps the parameter, because pyhs3 requires unique names.
- The profiles in `hww/reference/` come from the HS³ gallery bundle of
  2026-12-15
  ([Democratizing-Models gallery PR 17](https://github.com/Democratizing-Models/democratizing-models.github.io/pull/17)).
  Its README is kept as `hww/reference/BUNDLE_README.md`.
  - xRooFit v0.0.5, ROOT 6.43.01, Minuit2 strategy 2, tolerance 0.001, on
    ROOT's HS³ 0.3 re-export. The re-export merges each pair of repeated
    modifiers.
  - pyhs3 at commit 56527f28f with iminuit 2.32.0, Migrad strategy 1,
    tolerance 0.1.
  - Both start from the parameter set `SnSh_AllVars_Unconditional_obsData`.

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

**pyhf** (§5.4). `pyhf/simplemodel/` holds the pyhf example models used in the
pyhs3 test suite. The comparison on the ATLAS SUSY-2018-31 likelihoods
(HEPData [10.17182/hepdata.89408.v3/r2](https://doi.org/10.17182/hepdata.89408.v3/r2))
is `tests/test_hifa_sbottom.py` in pyhs3 v0.5.0.

**Benchmarks** (Table 2, §6). Measured on 2026-12-02 on the UChicago ATLAS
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
pixi run scan-inputs    # rebuild scans/mu{WH,ZH}_nlls.json from hww/reference/
pixi run figures        # Figures 2 and 3 into figures/
pixi run check-hww      # -2 ln L at the archived VH->WW* best-fit point
pixi run pyhf-agreement
bash benchmarks/run_section6.sh   # Table 2; long-running, Linux (taskset)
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
