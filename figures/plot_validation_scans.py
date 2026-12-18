#!/usr/bin/env python3
"""Draw the three validation figures of the paper from the per-point scan JSONs.

Inputs (``[ {mus, qf_nlls, pyhs3_nlls, ...} ]``, one record per file):
  muWH_nlls.json, muZH_nlls.json  reference = xRooFit, values are absolute -ln L
                                  (built from the HS3 gallery bundle profiles,
                                  data/hww_gallery_reference/)
  bbyy_nlls.json                  reference = quickFit, values are absolute -ln L
                                  (pyhs3 lower by the constant N ln n_ch)

Every figure uses the paper's convention (Section 5.1): each curve is shifted
so its minimum is zero; the top panel shows 2 Delta ln L, the lower panel the
residual Delta ln L(pyhs3) - Delta ln L(reference) in units of 1e-3.
Points are drawn in order of mu; a mu value that appears twice (the mu_ZH = 1.5
point the reference scan contains twice) keeps its lower-NLL occurrence on the
curve; the other is drawn as an open marker, off the connecting line.

Usage: python plot_validation_scans.py DATA_DIR OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

FIGURES = [
    # file, output, x label, reference label, pyhs3 label, scale to -ln L
    ("muWH_nlls.json", "muWH.pdf", r"$\mu_{WH}$", "xRooFit", r"pyhs3 + iminuit", 1.0),
    ("muZH_nlls.json", "muZH.pdf", r"$\mu_{ZH}$", "xRooFit", r"pyhs3 + iminuit", 1.0),
    ("bbyy_nlls.json", "bbyy.pdf", r"$\mu_{HH}$", "quickFit", r"pyhs3 at quickFit best-fit points", 1.0),
]


def split_repeats(mus: np.ndarray, d_ref: np.ndarray) -> np.ndarray:
    """Boolean mask of repeated scan points to draw apart from the curve.

    For a mu value that appears more than once, the occurrence with the lowest
    reference Delta(-ln L) stays on the curve (a conditional fit cannot be
    better than the minimum); the others are the repeats.
    """
    repeat = np.zeros(mus.size, dtype=bool)
    rounded = np.round(mus, 12)
    for mu in np.unique(rounded):
        idx = np.flatnonzero(rounded == mu)
        if idx.size > 1:
            keep = idx[np.argmin(d_ref[idx])]
            repeat[idx[idx != keep]] = True
    return repeat


def draw(record: dict, out: Path, xlabel: str, ref_label: str, pyhs3_label: str, scale: float) -> dict:
    mus = np.asarray(record["mus"], dtype=float)  # (S,) scan points, file order
    # scale converts the stored values to -ln L (all current inputs already
    # store -ln L; a file holding -2 ln L would use 0.5).
    ref = scale * np.asarray(record["qf_nlls"], dtype=float)  # (S,)
    new = scale * np.asarray(record["pyhs3_nlls"], dtype=float)  # (S,)
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(new))):
        msg = f"{out.name}: non-finite NLL values in the input"
        raise ValueError(msg)
    # Shift each curve to its own minimum; this also removes the constant
    # N ln n_ch offset of the unbinned comparison.
    d_ref = ref - ref.min()
    d_new = new - new.min()
    resid = (d_new - d_ref) * 1e3  # Delta ln L, units of 1e-3

    repeat = split_repeats(mus, d_ref)
    order = np.argsort(mus, kind="stable")
    main = order[~repeat[order]]  # first occurrences, sorted by mu
    extra = np.flatnonzero(repeat)

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(6, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]},
        constrained_layout=True,
    )
    ax.plot(mus[main], 2 * d_ref[main], "-o", color="#d73027", ms=3.5, lw=1.2, label=ref_label)
    ax.plot(mus[main], 2 * d_new[main], "s", color="#4575b4", ms=3.5, mfc="none", label=pyhs3_label)
    axr.plot(mus[main], resid[main], "-s", color="#4575b4", ms=3, lw=1.0)
    if extra.size:
        ax.plot(mus[extra], 2 * d_ref[extra], "o", color="#d73027", ms=6, mfc="none",
                label=f"{ref_label}, repeated point")
        ax.plot(mus[extra], 2 * d_new[extra], "s", color="#4575b4", ms=6, mfc="none")
        axr.plot(mus[extra], resid[extra], "s", color="#4575b4", ms=6, mfc="none")
    axr.axhline(0.0, color="0.5", lw=0.8)
    ax.set_ylabel(r"$2\Delta\ln L$")
    axr.set_ylabel(r"$\Delta\ln L_{\mathrm{pyhs3}} - \Delta\ln L_{\mathrm{ref}}$" "\n" r"$[10^{-3}]$")
    axr.set_xlabel(xlabel)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    axr.grid(alpha=0.25)
    fig.savefig(out)
    plt.close(fig)
    return {
        "figure": out.name,
        "points": int(mus.size),
        "repeated": [float(m) for m in mus[extra]],
        "max_abs_resid_main": float(np.max(np.abs(resid[main])) / 1e3),
        "max_abs_resid_all": float(np.max(np.abs(resid)) / 1e3),
        "rms_resid_main": float(np.sqrt(np.mean(resid[main] ** 2)) / 1e3),
        "abs_offset_ref_minus_pyhs3": float(np.mean(ref - new)),
    }


def main() -> None:
    data_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, outname, xlabel, ref_label, pyhs3_label, scale in FIGURES:
        record = json.loads((data_dir / fname).read_text())[0]
        print(json.dumps(draw(record, out_dir / outname, xlabel, ref_label, pyhs3_label, scale)))


if __name__ == "__main__":
    main()
