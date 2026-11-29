#!/usr/bin/env python3
"""
Build GCTA covariate files for GREML from a single-cell .h5ad file.

Per-cell metadata is read from a single --input file whose format is detected
from its extension: .h5ad/.h5 (reads adata.obs) or .tsv/.csv/.txt (a table with
one row per cell).

Covariates are derived per donor from that metadata:
  - sex           (discrete)   -> .covar     [optional, user-named column]
  - experimental  (discrete)   -> .covar     [optional, user-named column]
    batch
  - age           (quantitative) -> .qcovar  [optional, user-named column]
  - n_cells       (quantitative) -> .qcovar  [computed: cells per donor]
  - cell type     (quantitative) -> .qcovar  [computed: fraction of cells of
    proportions                               each type per donor; optional]

GCTA expects two separate files, no header, tab-separated, with FID and IID as
the first two columns:
  --covar   : discrete covariates   (treated as factors)
  --qcovar  : quantitative covariates

FID and IID are both set to the donor ID (matching the phenotype script). Adjust
if your PLINK .fam uses a different FID/IID convention.

Usage:
    python make_greml_covar.py \
        --input data.h5ad \
        --outdir covars/ \
        --outprefix onek1k \
        --donor-col donor_id \
        --sex-col sex \
        --age-col age \
        --batch-col pool \
        --celltype-col cell_type

Only --input, --outprefix and --donor-col are required; the rest are included
only if the corresponding argument is supplied.
"""

import argparse
import os
import sys
import pandas as pd


def build_presence_ladder(start):
    """Escalating presence thresholds: +10% up to 90%, then +5% to 95%.

    Examples: 0.80 -> [0.80, 0.90, 0.95]; 0.60 -> [0.60, 0.70, 0.80, 0.90, 0.95].
    """
    start = round(float(start), 4)
    rungs = []
    v = start
    while v < 0.90 - 1e-9:
        rungs.append(round(v, 4))
        v = round(v + 0.10, 4)
    for extra in (0.90, 0.95):
        if (not rungs and extra >= start - 1e-9) or (rungs and extra > rungs[-1] + 1e-9):
            rungs.append(extra)
    if not rungs:  # start >= 0.95
        rungs = [start]
    elif rungs[0] > start + 1e-9:  # start between 0.90 and 0.95
        rungs.insert(0, start)
    return rungs


def collapse_per_donor(obs, donor_col, attr_col, name):
    """Return one value per donor for a per-cell attribute, warning if a donor
    has more than one distinct value (keeps the first)."""
    grouped = obs.groupby(donor_col, observed=True)[attr_col]
    nunique = grouped.nunique(dropna=False)
    inconsistent = nunique[nunique > 1]
    if len(inconsistent) > 0:
        print(
            f"  WARNING: '{name}' ({attr_col}) is not constant within "
            f"{len(inconsistent)} donor(s); using the first value per donor.",
            file=sys.stderr,
        )
    return grouped.first()


def main():
    parser = argparse.ArgumentParser(
        description="Create GCTA .covar and .qcovar files from an .h5ad file."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to an .h5ad file (reads adata.obs) or a cell metadata table "
        "(.tsv/.csv/.txt, one row per cell). Format is detected from the extension.",
    )
    parser.add_argument(
        "--sep",
        default=None,
        help="Separator for a tsv/csv input (default: auto-detect tab or comma).",
    )
    parser.add_argument(
        "--outdir",
        default=".",
        help="Output directory for the covariate files (default: current directory).",
    )
    parser.add_argument(
        "--outprefix",
        required=True,
        help="Filename stem; writes <outdir>/<prefix>.covar and "
        "<outdir>/<prefix>.qcovar.",
    )
    parser.add_argument(
        "--donor-col", required=True, help="obs column holding the donor ID."
    )
    parser.add_argument("--sex-col", default=None, help="obs column for sex (discrete).")
    parser.add_argument("--age-col", default=None, help="obs column for age (quantitative).")
    parser.add_argument(
        "--batch-col", default=None, help="obs column for experimental batch (discrete)."
    )
    parser.add_argument(
        "--celltype-col",
        default=None,
        help="obs column for cell type; used to compute per-donor proportions.",
    )
    parser.add_argument(
        "--ref-celltype",
        default=None,
        help="Cell type to drop as the reference category, used only when a "
        "reference is needed (i.e. the kept proportions still sum to 1 because no "
        "cell type was filtered out). Default: the most abundant kept cell type. "
        "Use the original cell type label, not the sanitized prop_ name.",
    )
    parser.add_argument(
        "--min-donor-frac",
        type=float,
        default=0.8,
        help="Keep a cell type as a covariate only if it is present (>=1 cell) in "
        "at least this fraction of donors (default: 0.8). Cells of excluded cell "
        "types remain in the denominator, so no cells or donors are removed.",
    )
    args = parser.parse_args()

    # Load per-cell metadata, dispatching on the file extension. An .h5ad is read
    # obs-only in backed mode (avoids loading the expression matrix); a tsv/csv/txt
    # table is read directly.
    ext = os.path.splitext(args.input)[1].lower()
    if ext in (".h5ad", ".h5"):
        print(f"Reading {args.input} (backed mode) ...")
        import anndata as ad  # local import so a tsv/csv run needs no anndata

        adata = ad.read_h5ad(args.input, backed="r")
        obs = adata.obs.copy()
        source_name = "adata.obs"
    elif ext in (".tsv", ".csv", ".txt"):
        sep = args.sep
        if sep is None:
            with open(args.input) as f:
                first_line = f.readline()
            sep = "\t" if "\t" in first_line else ","
        print(f"Reading {args.input} ...")
        obs = pd.read_csv(args.input, sep=sep)
        source_name = "the metadata table"
    else:
        sys.exit(
            f"ERROR: unrecognized input extension '{ext}'. Expected one of "
            ".h5ad/.h5 (AnnData) or .tsv/.csv/.txt (metadata table)."
        )

    if args.donor_col not in obs.columns:
        sys.exit(f"ERROR: donor column '{args.donor_col}' not found in {source_name}.")

    donors = (
        obs[args.donor_col].astype(str).drop_duplicates().sort_values().tolist()
    )
    print(f"Found {len(donors)} unique donors across {obs.shape[0]} cells.")

    obs[args.donor_col] = obs[args.donor_col].astype(str)

    # ---- Discrete covariates (.covar): sex, batch ----
    discrete = pd.DataFrame(index=pd.Index(donors, name=args.donor_col))
    for col, name in [(args.sex_col, "sex"), (args.batch_col, "batch")]:
        if col is None:
            continue
        if col not in obs.columns:
            sys.exit(f"ERROR: {name} column '{col}' not found in {source_name}.")
        vals = collapse_per_donor(obs, args.donor_col, col, name)
        discrete[name] = vals.reindex(discrete.index).astype(str)

    # ---- Quantitative covariates (.qcovar): age, n_cells, proportions ----
    quant = pd.DataFrame(index=pd.Index(donors, name=args.donor_col))

    if args.age_col is not None:
        if args.age_col not in obs.columns:
            sys.exit(f"ERROR: age column '{args.age_col}' not found in {source_name}.")
        age = collapse_per_donor(obs, args.donor_col, args.age_col, "age")
        quant["age"] = pd.to_numeric(age.reindex(quant.index), errors="coerce")

    # n_cells per donor
    n_cells = obs.groupby(args.donor_col, observed=True).size()
    quant["n_cells"] = n_cells.reindex(quant.index).astype(float)

    # cell type proportions per donor
    if args.celltype_col is not None:
        if args.celltype_col not in obs.columns:
            sys.exit(
                f"ERROR: cell type column '{args.celltype_col}' not found in {source_name}."
            )
        obs[args.celltype_col] = obs[args.celltype_col].astype(str)
        counts = (
            obs.groupby([args.donor_col, args.celltype_col], observed=True)
            .size()
            .unstack(fill_value=0)
            .reindex(pd.Index(donors, name=args.donor_col), fill_value=0)
        )
        n_types = counts.shape[1]
        n_donors = counts.shape[0]
        # Denominator is total cells per donor across ALL cell types, so cells of
        # filtered-out cell types still contribute (nothing is removed from the
        # analysis).
        total_per_donor = counts.sum(axis=1)

        # --- Choose which cell type(s) to exclude as covariates ---
        # Excluding at least one cell type breaks the collinearity between the
        # proportions (which otherwise sum to 1) and the intercept, since the
        # excluded cells stay in the denominator and their fraction varies across
        # donors. An explicit --ref-celltype overrides the automatic selection.
        if args.ref_celltype is not None:
            if args.ref_celltype not in counts.columns:
                sys.exit(
                    f"ERROR: --ref-celltype '{args.ref_celltype}' not found among "
                    f"cell types: {', '.join(map(str, counts.columns))}"
                )
            excluded = [args.ref_celltype]
            print(
                f"Excluding user-specified reference cell type "
                f"'{args.ref_celltype}' (its cells stay in the denominator)."
            )
        else:
            # Escalate the presence threshold until at least one cell type falls
            # below it. Only a single cell type is excluded (to serve as the
            # reference that breaks collinearity); if several fall below the
            # triggering rung, drop only the least-represented one (lowest donor
            # presence, ties broken by fewest total cells) and keep the rest as
            # covariates. If none falls below even the top rung, drop the cell type
            # with the fewest cells across all donors.
            present_frac = (counts >= 1).mean(axis=0)
            cell_counts = counts.sum(axis=0)
            ladder = build_presence_ladder(args.min_donor_frac)
            below = []
            used_thresh = None
            for thresh in ladder:
                below = [c for c in counts.columns if present_frac[c] < thresh]
                if below:
                    used_thresh = thresh
                    break
            if below:
                # least represented among those below the rung
                chosen = min(below, key=lambda c: (present_frac[c], cell_counts[c]))
                excluded = [chosen]
                print(
                    f"Cell-type filter: at presence threshold {used_thresh:.0%} "
                    f"(ladder {', '.join(f'{r:.0%}' for r in ladder)}), "
                    f"{len(below)} cell type(s) fell below; excluded the single "
                    f"least-represented one ('{chosen}', present in "
                    f"{present_frac[chosen]:.0%} of {n_donors} donors) as the "
                    f"reference."
                )
                others = [c for c in below if c != chosen]
                if others:
                    print(
                        f"  Other sub-threshold cell type(s) kept as covariates: "
                        f"{', '.join(map(str, others))}."
                    )
            else:
                fewest = cell_counts.idxmin()
                excluded = [fewest]
                print(
                    f"Cell-type filter: all {n_types} cell types present in "
                    f">= {ladder[-1]:.0%} of {n_donors} donors; excluded the "
                    f"cell type with the fewest cells overall ('{fewest}') as the "
                    f"reference."
                )

        kept = [c for c in counts.columns if c not in excluded]
        if not kept:
            sys.exit(
                "ERROR: the filter would exclude every cell type. Lower "
                "--min-donor-frac or set --ref-celltype."
            )
        print(
            f"  Kept {len(kept)} cell type(s) as proportion covariates "
            f"(excluded cells remain in the denominator): "
            f"{', '.join(map(str, kept))}."
        )

        proportions = counts[kept].div(total_per_donor, axis=0)

        # sanitize cell type names for column headers
        proportions.columns = [
            "prop_" + str(c).replace(" ", "_").replace("/", "_").replace(",", "")
            for c in proportions.columns
        ]
        proportions = proportions.reindex(quant.index)
        quant = quant.join(proportions)

    # ---- Write files (GCTA format: FID IID ..., no header, tab-separated) ----
    os.makedirs(args.outdir, exist_ok=True)
    out_stem = os.path.join(args.outdir, os.path.basename(args.outprefix))

    def write_gcta(df, path, label):
        if df.shape[1] == 0:
            print(f"  No {label} covariates requested; skipping {path}.")
            return
        out = df.copy()

        # Drop constant columns: a covariate with a single value across donors is
        # collinear with the intercept (quantitative) or a single-level factor
        # (discrete), either of which makes the design matrix singular in GCTA.
        constant = [c for c in out.columns if out[c].nunique(dropna=True) <= 1]
        if constant:
            print(
                f"  WARNING: dropping constant {label} covariate(s) "
                f"(single value across donors): {', '.join(constant)}.",
                file=sys.stderr,
            )
            out = out.drop(columns=constant)
        if out.shape[1] == 0:
            print(f"  No non-constant {label} covariates left; skipping {path}.")
            return

        out.insert(0, "FID", out.index)
        out.insert(1, "IID", out.index)
        n_missing = out.iloc[:, 2:].isna().any(axis=1).sum()
        if n_missing > 0:
            print(
                f"  WARNING: {n_missing} donor(s) have missing {label} values "
                f"(GCTA will drop donors with any missing covariate).",
                file=sys.stderr,
            )
        out.to_csv(path, sep="\t", header=False, index=False, na_rep="NA")
        n_cov = out.shape[1] - 2  # minus FID, IID
        print(f"  Written: {path}  ({out.shape[0]} donors, {n_cov} covariates)")

    write_gcta(discrete, f"{out_stem}.covar", "discrete")
    write_gcta(quant, f"{out_stem}.qcovar", "quantitative")

    print("\nDone.")


if __name__ == "__main__":
    main()