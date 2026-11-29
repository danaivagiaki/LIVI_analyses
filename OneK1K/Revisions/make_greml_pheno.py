#!/usr/bin/env python3
"""
Convert a donors x factors matrix into per-factor GCTA phenotype files for GREML.

Input:  a tab/comma-separated file where rows are donors and columns are factors.
        The first column must be donor IDs.
        Example:
            donor_id    factor_0    factor_1    factor_2
            donor1      0.732       -0.415      1.003
            donor2      -0.211      0.894       0.117

Output: one .phen file per factor in GCTA format (FID IID value), saved to the
        specified output directory.

By default each factor is standardized to mean 0 and unit variance before
writing. This does not change h²_SNP (a scale-invariant ratio), but it puts the
phenotypic variance Vp at ~1 for every factor, which makes Vg directly
comparable across factors and across representations (e.g. LIVI vs scITD vs
pseudobulk). Use --no-standardize to write the raw values instead.

Usage:
    python make_greml_pheno.py --input factors.tsv --outdir pheno_files/
    python make_greml_pheno.py --input factors.csv --outdir pheno_files/ --sep ","
    python make_greml_pheno.py --input factors.tsv --outdir pheno_files/ --no-standardize
"""

import argparse
import os
import sys
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Create GCTA phenotype files from a donors x factors matrix."
    )
    parser.add_argument(
        "--input", required=True, help="Path to the donors x factors matrix file."
    )
    parser.add_argument(
        "--outdir", required=True, help="Output directory for .phen files."
    )
    parser.add_argument(
        "--sep",
        default=None,
        help="Column separator (default: auto-detect tab or comma).",
    )
    parser.add_argument(
        "--standardize",
        action="store_true",
        default=False,
        help="Standardize each factor to mean 0 / unit variance before writing ",
    )
    args = parser.parse_args()

    # Read input
    sep = args.sep
    if sep is None:
        with open(args.input) as f:
            first_line = f.readline()
        sep = "\t" if "\t" in first_line else ","

    df = pd.read_csv(args.input, sep=sep, index_col=0)

    donor_ids = df.index.astype(str)

    os.makedirs(args.outdir, exist_ok=True)
    if args.standardize:
        print("Standardizing each factor to mean 0 / unit variance.")

    # Write one .phen file per factor
    n_constant = 0
    for col in df.columns:
        values = df[col]
        if args.standardize:
            sd = values.std()  # sample SD; NaNs skipped
            if sd == 0 or pd.isna(sd):
                # constant (or all-NaN) factor: cannot scale; leave as-is
                n_constant += 1
                print(
                    f"  WARNING: factor '{col}' has zero variance; written "
                    f"unstandardized (it will likely fail GREML).",
                    file=sys.stderr,
                )
            else:
                values = (values - values.mean()) / sd
        out_path = os.path.join(args.outdir, f"{col}.phen")
        phen = pd.DataFrame({"FID": donor_ids, "IID": donor_ids, "value": values})
        phen.to_csv(out_path, sep="\t", header=False, index=False)
        print(f"Written: {out_path}  ({phen.shape[0]} donors)")

    note = f" ({n_constant} constant factor(s) left unstandardized)" if n_constant else ""
    print(f"\nDone. {df.shape[1]} phenotype files written to {args.outdir}/{note}")


if __name__ == "__main__":
    main()