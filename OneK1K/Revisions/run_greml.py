#!/usr/bin/env python3
"""
Run GCTA REML over a set of donor-factor phenotypes and collect the results.

For each <factor>.phen file in --pheno-dir, this runs:

    gcta64 --reml --grm <grm> --pheno <factor>.phen \
           [--covar <covar>] [--qcovar <qcovar>] \
           --reml-lrt 1 --out <outdir>/<factor>

and parses the resulting <factor>.hsq into one row of a summary table with
V(G), V(e), Vp, h2_SNP = V(G)/Vp (with SE), the LRT statistic and its
boundary-adjusted p-value (test of h2 > 0), and the sample size n.

Covariates
----------
--covar and --qcovar are each optional and independently take either:
  - a path to a single file used for every factor, or
  - the literal 'per_factor', which uses <pheno-dir>/<factor>.covar and
    <pheno-dir>/<factor>.qcovar matched to each <factor>.phen.
Omit an argument to run without covariates of that kind. In per_factor mode a
missing file for a given factor produces a warning and that factor runs without
the covariate.

Usage
-----
    # single shared covariate files for all factors:
    python run_greml.py \
        --grm /path/to/mygrm \
        --pheno-dir /path/to/pheno/ \
        --covar /path/to/onek1k.covar \
        --qcovar /path/to/onek1k.qcovar \
        --outdir /path/to/reml_out/ \
        --outprefix onek1k_h2 \
        [--gcta gcta64] [--thread-num 4] [--skip-existing]

    # per-factor covariate files (<pheno-dir>/<factor>.covar/.qcovar):
    python run_greml.py \
        --grm /path/to/mygrm --pheno-dir /path/to/pheno/ \
        --covar per_factor --qcovar per_factor \
        --outdir /path/to/reml_out/ --outprefix onek1k_h2

--grm is the GCTA GRM *prefix* (the directory holds mygrm.grm.bin,
mygrm.grm.N.bin and mygrm.grm.id).
"""

import argparse
import glob
import os
import subprocess
import sys
import pandas as pd


PER_FACTOR = "per_factor"


def resolve_covar(arg, stem, pheno_dir, ext, label):
    """Resolve the covariate file for one factor given the --covar/--qcovar value.

    arg is one of:
      - None          : no covariate of this kind,
      - "per_factor"  : use <pheno_dir>/<stem>.<ext> if it exists,
      - a path        : use that single file for every factor.
    Returns a path or None.
    """
    if arg is None:
        return None
    if arg == PER_FACTOR:
        path = os.path.join(pheno_dir, f"{stem}.{ext}")
        if os.path.isfile(path):
            return path
        print(
            f"  WARNING: per_factor {label} requested but '{path}' not found; "
            f"running without a {label} file for '{stem}'.",
            file=sys.stderr,
        )
        return None
    # otherwise arg is a path used for every factor
    return arg


def parse_hsq(path):
    """Parse a GCTA .hsq file into a dict of metrics."""
    vals = {}
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            key = parts[0].strip()
            try:
                vals[key] = [float(x) for x in parts[1:]]
            except ValueError:
                # header row ("Source  Variance  SE") or non-numeric
                continue

    def val(key, idx=0):
        return vals[key][idx] if key in vals and len(vals[key]) > idx else None

    return {
        "Vg": val("V(G)", 0),
        "Vg_SE": val("V(G)", 1),
        "Ve": val("V(e)", 0),
        "Ve_SE": val("V(e)", 1),
        "Vp": val("Vp", 0),
        "Vp_SE": val("Vp", 1),
        "h2_SNP": val("V(G)/Vp", 0),
        "h2_SNP_SE": val("V(G)/Vp", 1),
        "logL": val("logL", 0),
        "logL0": val("logL0", 0),
        "LRT": val("LRT", 0),
        "dof": val("df", 0),
        "p_value": val("Pval", 0),
        "sample_size": val("n", 0),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Loop GCTA REML over per-factor phenotype files."
    )
    parser.add_argument(
        "--grm", required=True, help="GCTA GRM prefix (e.g. /path/to/mygrm)."
    )
    parser.add_argument(
        "--pheno-dir",
        required=True,
        help="Directory containing the <factor>.phen files.",
    )
    parser.add_argument(
        "--covar",
        default=None,
        help="Discrete covariates. Either a path to a single .covar file used "
        "for all factors, or the literal 'per_factor' to use "
        "<pheno-dir>/<factor>.covar for each factor. Omit for no discrete "
        "covariates.",
    )
    parser.add_argument(
        "--qcovar",
        default=None,
        help="Quantitative covariates. Either a path to a single .qcovar file "
        "used for all factors, or the literal 'per_factor' to use "
        "<pheno-dir>/<factor>.qcovar for each factor. Omit for no quantitative "
        "covariates.",
    )
    parser.add_argument("--outdir", required=True, help="Output directory.")
    parser.add_argument(
        "--outprefix", required=True, help="Filename stem for the summary table."
    )
    parser.add_argument(
        "--gcta", default="gcta64", help="Path to the gcta64 binary (default: gcta64)."
    )
    parser.add_argument(
        "--thread-num", type=int, default=1, help="Threads for GCTA (default: 1)."
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip factors whose .hsq already exists in --outdir.",
    )
    args = parser.parse_args()

    # Discover phenotype files
    phen_files = sorted(glob.glob(os.path.join(args.pheno_dir, "*.phen")))
    if not phen_files:
        sys.exit(f"ERROR: no .phen files found in {args.pheno_dir}")

    # Validate fixed-path covariate args upfront (a missing shared file is a
    # global misconfiguration, so fail fast rather than per factor).
    for arg, label in [(args.covar, "--covar"), (args.qcovar, "--qcovar")]:
        if arg is not None and arg != PER_FACTOR and not os.path.isfile(arg):
            sys.exit(f"ERROR: {label} file not found: {arg}")

    def covar_mode(arg):
        if arg is None:
            return "none"
        if arg == PER_FACTOR:
            return "per factor (<pheno-dir>/<factor>.<ext>)"
        return arg

    os.makedirs(args.outdir, exist_ok=True)
    print(f"Found {len(phen_files)} phenotype file(s).")
    print(f"Discrete covariates (.covar):     {covar_mode(args.covar)}")
    print(f"Quantitative covariates (.qcovar): {covar_mode(args.qcovar)}")
    print()

    rows = []
    for phen in phen_files:
        stem = os.path.splitext(os.path.basename(phen))[0]
        out_base = os.path.join(args.outdir, stem)
        hsq_path = f"{out_base}.hsq"

        covar = resolve_covar(args.covar, stem, args.pheno_dir, "covar", "discrete")
        qcovar = resolve_covar(
            args.qcovar, stem, args.pheno_dir, "qcovar", "quantitative"
        )

        if args.skip_existing and os.path.isfile(hsq_path):
            print(f"[{stem}] .hsq exists, skipping run.")
        else:
            cmd = [
                args.gcta,
                "--reml",
                "--grm",
                args.grm,
                "--pheno",
                phen,
                "--reml-lrt",
                "1",
                "--thread-num",
                str(args.thread_num),
                "--out",
                out_base,
            ]
            if covar:
                cmd += ["--covar", covar]
            if qcovar:
                cmd += ["--qcovar", qcovar]

            print(f"[{stem}] running REML ...")
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0 or not os.path.isfile(hsq_path):
                # REML can fail to converge or error; record and move on.
                tail = (result.stdout or "").strip().splitlines()[-3:]
                print(
                    f"  WARNING: REML did not produce {stem}.hsq "
                    f"(return code {result.returncode}). Last output:\n    "
                    + "\n    ".join(tail),
                    file=sys.stderr,
                )
                rows.append(
                    {"factor": stem, "covar": covar, "qcovar": qcovar, "status": "failed"}
                )
                continue

        metrics = parse_hsq(hsq_path)
        metrics.update(
            {"factor": stem, "covar": covar, "qcovar": qcovar, "status": "ok"}
        )
        rows.append(metrics)
        if metrics.get("h2_SNP") is not None:
            print(
                f"  h2_SNP = {metrics['h2_SNP']:.3f} "
                f"(SE {metrics['h2_SNP_SE']:.3f}), "
                f"LRT p = {metrics['p_value']:.2e}, "
                f"sample size = {int(metrics['sample_size'])}"
            )

    # Assemble summary table
    col_order = [
        "factor",
        "sample_size",
        "Vg",
        "Vg_SE",
        "Ve",
        "Ve_SE",
        "Vp",
        "Vp_SE",
        "h2_SNP",
        "h2_SNP_SE",
        "LRT",
        "dof",
        "p_value",
        "logL",
        "logL0",
        "covar",
        "qcovar",
        "status",
    ]
    summary = pd.DataFrame(rows)
    summary = summary.reindex(columns=[c for c in col_order if c in summary.columns])

    out_path = os.path.join(args.outdir, f"{args.outprefix}.tsv")
    summary.to_csv(out_path, sep="\t", index=False, na_rep="NA")
    print(f"\nSummary table written: {out_path}  ({summary.shape[0]} factors)")


if __name__ == "__main__":
    main()