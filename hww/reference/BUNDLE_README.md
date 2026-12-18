# ATLAS VH, H → WW* likelihood | HS3 gallery reproduction

This bundle reproduces the observed WH and ZH likelihood profiles and the post-fit yields in eight signal regions. The ATLAS measurement uses 14 analysis channels. Each backend evaluates signal-region yields at its own unconditional combined fit.

- `gallery-assets/` contains the two PNGs named for the [gallery PR](https://github.com/Democratizing-Models/democratizing-models.github.io/pull/17).
- `figures/` contains the combined plot and eight signal-region plots per backend in PDF and PNG.
- `reference/` contains the corresponding profile, fit and yield JSON.
- `workspaces/` contains the two exact inputs, with checksums in `SHA256SUMS`.

## Inputs and software

| Backend | Workspace | Reproduction build |
| --- | --- | --- |
| pyhs3 + iminuit | `workspaces/HWW_inclusive_hs3_02.json` | [pyhs3 56527f28f](https://github.com/scipp-atlas/pyhs3/commit/56527f28f50355d121b0e072af05ff315f2abc90), iminuit 2.32.0 |
| ROOT/xRooFit | `workspaces/HWW_inclusive_hs3_03.json` | ROOT 6.43.01 at [f8df20d869a](https://github.com/Phmonski/root_fork/commit/f8df20d869ab48debeb596d61440b8374b8e6535), xRooFit v0.0.5 |

The 0.2 input is the archived analysis copy of HEPData resource 3969484. The 0.3 file is ROOT's first export of that input. The pyhs3 runner uses the 0.2 file and the two historical compatibility adjustments. It renames duplicate modifier graph nodes while retaining their parameter references and adds the channel-level Barlow–Beeston lite terms. The archived iminuit fit uses Migrad with strategy 1, tolerance 0.1 and a call limit of 100,000. The xRooFit reproduction uses Minuit2 with strategy 2 and tolerance 0.001. Both use observed data and the starting point `SnSh_AllVars_Unconditional_obsData`.

The first export merged 20 pairs of duplicate `normsys` modifiers. The product of each pair agrees with the exported factor at the interpolation endpoints. The intermediate interpolation can change, so the two inputs can give slightly different likelihood profiles. The combined plot zeros the two profiles separately and computes residuals at shared scan coordinates.

## Render from saved results

Python 3.14 was used for this bundle. The render path requires NumPy, Matplotlib, and mplhep.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5 matplotlib==3.10.8 mplhep==1.1.2
sha256sum -c SHA256SUMS
PYHS3_PYTHON="$PWD/.venv/bin/python" ./run.sh render
```

The runner prints the new output directory. You can also pass a new path as the second argument. The combined figure uses the original Matplotlib layout with the latest xRooFit profile and the exact archived pyhs3 profile.

## Rerun the fits and figures

Install the complete Python environment. For xRooFit, use a ROOT build with PyROOT, RooFit and XRooFit, configured for the interpreter you pass as `XROOFIT_PYTHON`. The [validated ROOT source revision](https://github.com/Phmonski/root_fork/tree/f8df20d869ab48debeb596d61440b8374b8e6535) supports strict HS3 0.3. Enable RooFit and PyROOT when configuring the build with CMake, and source its `bin/thisroot.sh` before running the fit. The ROOT interpreter also needs NumPy.

```bash
.venv/bin/python -m pip install -r requirements.txt
source /path/to/root-build/bin/thisroot.sh
export XROOFIT_PYTHON=/path/to/python-used-by-root
export PYHS3_PYTHON="$PWD/.venv/bin/python"
"$XROOFIT_PYTHON" -c 'from ROOT.Experimental import XRooFit; print(XRooFit.xRooFit.GetVersion())'

./run.sh xroofit        # fresh xRooFit scan with the saved pyhs3 comparison
./run.sh pyhs3         # fresh pyhs3 scan with the saved xRooFit comparison
./run.sh full          # both scans, yields and all plots
./run.sh check-pyhs3   # evaluate the saved iminuit fit on the bundled 0.2 input
```

The full pyhs3 scan is a several-hour job. The archived run spent about 100 minutes compiling its likelihood. The saved-point check uses the Python evaluator and takes about a minute or two on the test machine. This bundle was checked by rendering from saved results, rerunning the xRooFit scan, reproducing the pyhs3 likelihood at its saved fit point, and recomputing the eight pyhs3 signal-region yields. The full pyhs3 minimization and scan are the archived results.

To regenerate the 0.3 workspace separately with PyROOT, run the serializer into a new file.

```bash
"$XROOFIT_PYTHON" scripts/serialize_workspace.py workspaces/HWW_inclusive_hs3_02.json \
  --export HWW_inclusive_hs3_03_reexport.json
```

## Sources

- ATLAS Collaboration, *Measurements of the production cross-sections of a Higgs boson in association with a vector boson and decaying into WW* with the ATLAS detector at √s = 13 TeV*, JHEP 08 (2025) 034. [Paper](https://arxiv.org/abs/2503.19420)
- [HEPData workspace resource 3969484](https://www.hepdata.net/record/resource/3969484?landing_page=true) · [Resource DOI](https://doi.org/10.17182/hepdata.157861.v1/r1)
- Burgard et al., *HS3: A Descriptive, Interoperable Serialization Standard for Statistical Models in High-Energy Physics*. [HS3 paper](https://arxiv.org/abs/2606.01760)

The original workflow records the workspace data as CC0 on HEPData. The data notice applies to the workspace data. The scripts retain their existing licensing status.
