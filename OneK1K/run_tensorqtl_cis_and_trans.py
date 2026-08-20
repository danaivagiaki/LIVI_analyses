"""Runs tensorQTL."""

import argparse
import os

import numpy as np
import pandas as pd

import tensorqtl
from tensorqtl import pgen, cis, trans, post

from sklearn.preprocessing import StandardScaler, QuantileTransformer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--genotype_dir",
        help="Directory with genotyping information.",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--plink_genotype_file",
        "-geno",
        help="Prefix of PLINK 2 genotype files (.pgen, .psam, .pvar) .",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--gt_pcs_file",
        help="Absolute path to tab-separated file with precomputed genotype principal components.",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--n_pcs",
        help="Number of genotype principal components to include as covariates.",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--sample_covariates_file",
        help="Path to tab-separated file with sample information. \
            Needs to contain 'sample_id' (used as an index). All other columns \
            will be included as covariates in the model. An intercept is added \
            automatically.",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--sample_mapping_file",
        help="Path to tab-separated file that maps sample to donor ID. \
            First column should be the donor ID (same as in the genotype file) \
            and second column should be the sample id (same as in the phenotype \
            and covariates files).",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--phenotype_file",
        "-pheno",
        help="Absolute path to tab-separated file with phenotype. First column is \
            expected to contain sample identifiers.",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--gene_anno_file",
        help="Absolute path to tab-separated file with gene annotations 'gene_id', \
            'chr', 'pos' (of TSS) or or ['chr', 'start', 'end'].",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--output_dir",
        "-od",
        help="Absolute path to directory to save the QTL mapping results.",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--output_file_prefix",
        "-ofp",
        help="Prefix of output files.",
        type=str,
    )
    parser.add_argument(
        "--cis",
        help="Run cis QTL mapping.",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--window_cis",
        help="Window size (in bp) to use for cis QTL mapping.",
        type=int,
    )
    parser.add_argument(
        "--chromosome",
        help="Test genes and variants in-cis only on this chromosome.",
        type=str, # TensorQTL PLINK reader encodes chrom numbers as str
    )
    parser.add_argument(
        "--quantile_transform",
        help="Apply quantile transform to phenotype matrix. Defaults to false.",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--trans",
        help="Run trans QTL mapping.",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--window_trans",
        help="Exclude cis effects in this window centered around gene TSS. Defaults to 5e6.",
        type=float,
        default=5e6,
    )
    
    args = parser.parse_args()
    
    return args



def main():
    args = parse_args()

    print("Load data ... ")
    # prepare phenotypes (genes x samples)
    phenotype_df = pd.read_csv(args.phenotype_file, sep="\t", index_col=0)

    # quantile transform
    if args.quantile_transform:
        phenotype_df = (
            QuantileTransformer(output_distribution="normal")
            .set_output(transform="pandas")
            .fit_transform(phenotype_df.T) # samples x genes
        )
        phenotype_df = phenotype_df.T  # genes x samples

    # annotation with gene id, chr, pos; restrict to genes in phenotype_df
    phenotype_pos_df = pd.read_csv(args.gene_anno_file, index_col=0, sep="\t")
    # Step 1: Select genes from the phenotype that have known genomic locations
    phenotype_df = phenotype_df.loc[phenotype_df.index.isin(phenotype_pos_df.index)]
    # Step 2: Align the indices
    phenotype_pos_df = phenotype_pos_df.loc[phenotype_df.index] 
    phenotype_pos_df = phenotype_pos_df.rename(columns={"chromosome":"chr", "chrom":"chr"})
    # TensorQTL PLINK reader encodes chrom numbers as str
    phenotype_pos_df.chr = phenotype_pos_df.chr.astype(str)

    # load sample covariates
    covariates_df = pd.read_csv(args.sample_covariates_file, sep="\t", index_col=0)
    covariates_df.index.name = "sample_id"
    covariates_df = covariates_df.loc[covariates_df.index.isin(phenotype_df.columns)]
    # load sample to donor mapping file
    sample_df = pd.read_csv(args.sample_mapping_file, sep="\t", names=["iid", "sample_id"]
                           ).set_index("sample_id").loc[phenotype_df.columns].rename_axis("sample_id")


    # load GT PCs; restrict to individuals in sample_df
    GT_PCs = pd.read_csv(args.gt_pcs_file, sep="\t", index_col=0)
    GT_PCs = GT_PCs.loc[GT_PCs.index.isin(sample_df["iid"])]
    # select leading components
    GT_PCs = GT_PCs.filter([f"PC{i}" for i in range(1, args.n_pcs+1)])
    # index_name = GT_PCs.index.name
    GT_PCs = GT_PCs.reset_index(names="iid").merge(sample_df.reset_index(), how="right", on="iid").drop_duplicates()
    GT_PCs = GT_PCs.set_index("sample_id").filter(like="PC")

    # include GT PCs in covariate df (samples x covariates)
    covariates_df = pd.concat([covariates_df, GT_PCs], axis=1, ignore_index=False)

    # add intercept
    covariates_df["intercept"] = 1.0

    
    # PLINK reader for genotypes
    pgr = pgen.PgenReader(os.path.join(args.genotype_dir, args.plink_genotype_file))
    genotype_df = pgr.load_genotypes() # SNPs x donors
    variant_df = pgr.variant_df
    
    # Standardize GT
    genotype_df = pd.DataFrame(
        StandardScaler().fit_transform(genotype_df.T.values), # donors x SNPs
        index=genotype_df.columns,
        columns=genotype_df.index,
    )
    # Expands GT from donor to sample ID
    # genotype_df = genotype_df.loc[sample_df["iid"]] 
    genotype_df = sample_df.reset_index().merge(genotype_df.rename_axis("iid").reset_index(), on="iid", how="left").drop(columns=["iid"]).set_index("sample_id")
    # Change back to tensorQTL format (SNPs x samples)
    genotype_df = genotype_df.T

    # Try to include REF/ALT allele info
    pvar_file = args.plink_genotype_file+".pvar"
    if os.path.isfile(pvar_file):
        var_info = pd.read_csv(os.path.join(args.genotype_dir, pvar_file), sep="\t", index_col=False)
        var_info.rename(columns={"ID":"variant_id", "REF":"ref_allele", "ALT":"alt_allele"}, inplace=True)
    else:
        var_info = None
    
    print("Run mapping ... ")
        
    if args.cis:
        window_kb = int(args.window_cis/1000)
        if args.chromosome is not None:
            results_cis = cis.map_cis(genotype_df=genotype_df, 
                                      variant_df=variant_df, 
                                      phenotype_df=phenotype_df.loc[phenotype_pos_df["chr"] == args.chromosome],
                                      phenotype_pos_df=phenotype_pos_df.loc[phenotype_pos_df["chr"] == args.chromosome],
                                      covariates_df=covariates_df, 
                                      window=args.window_cis,
                                      seed=32)

            filename = f"{args.output_file_prefix}_cis-mapping_chrom-{args.chromosome}_window-{window_kb}kb.tsv" if args.output_file_prefix else f"{os.path.basename(args.phenotype_file)}_cis-mapping_chrom-{args.chromosome}_window-{window_kb}kb.tsv"
        else:
            results_cis = cis.map_cis(genotype_df=genotype_df, 
                                      variant_df=variant_df, 
                                      phenotype_df=phenotype_df,
                                      phenotype_pos_df=phenotype_df_pos,
                                      covariates_df=covariates_df, 
                                      window=args.window_cis,
                                      seed=32)
            # post.calculate_qvalues(cis_df, fdr=0.05, qvalue_lambda=0.85)
            
            filename = f"{args.output_file_prefix}_cis-mapping_all-chroms_window-{window_kb}kb.tsv" if args.output_file_prefix else f"{os.path.basename(args.phenotype_file)}_cis-mapping_all-chroms_window-{window_kb}kb.tsv"

        # Add REF/ALT allele info
        if var_info is not None:
            results_cis = results_cis.merge(
                var_info.filter(["variant_id", "ref_allele", "alt_allele"]), 
                on="variant_id", how="left"
            )
        results_cis = results_cis.reset_index(drop=False).rename(
            columns={
                "phenotype_id": "gene",
                "variant_id": "SNP_id",
                "slope": "effect_size",
                "slope_se": "effect_size_se",
            },
            inplace=False,
        )
        # Save cis results to file
        results_cis.to_csv(os.path.join(args.output_dir, filename), sep="\t", index=False, header=True)


    if args.trans:
        results_trans = trans.map_trans(
            genotype_df=genotype_df,
            phenotype_df=phenotype_df,
            covariates_df=covariates_df,
            batch_size=10000,
            return_sparse=False,  # report all test results
            maf_threshold=0.0,  # no filtering
        )

        # combine results in single dataframe
        def flatten_df(df, source_name):
            df_flattened = df.stack(future_stack=True).reset_index()
            df_flattened.columns = ["variant_id", "phenotype_id", source_name]
            return df_flattened

        # When `return_sparse=False`, TensorQTL returns a list of 4 dfs with indices the variants and columns the gene IDs.
        # The 1st df contains the pvalues, the 2nd df the effect sizes, the 3rd df the effect_size_se and the 4th Series the MAF
        dfs = [
            flatten_df(df, label)
            for (df, label) in zip(results_trans[:-1], ["pval", "b", "b_se"])
        ]
        trans_df = dfs[0]
        for df in dfs[1:]:
            trans_df = pd.merge(trans_df, df, on=["variant_id", "phenotype_id"])

        # Remove cis-associations
        results_trans = trans.filter_cis(
            trans_df, phenotype_pos_df, variant_df, window=args.window_trans
        )
        
        # Add REF/ALT allele info
        if var_info is not None:
            results_trans = results_trans.merge(
                var_info.filter(["variant_id", "ref_allele", "alt_allele"]), 
                on="variant_id", how="left"
            )

        results_trans.rename(
            columns={
                "phenotype_id": "gene",
                "variant_id": "SNP_id",
                "pval": "p_value",
                "b": "effect_size",
                "b_se": "effect_size_se",
            },
            inplace=True,
        )
        
        # Save trans results to file
        filename = (
            f"{args.output_file_prefix}_trans-mapping_all-chroms.tsv"
            if args.output_file_prefix 
            else f"{os.path.basename(args.phenotype_file)}_trans-mapping_all-chroms.tsv"
        )
        results_trans.to_csv(os.path.join(args.output_dir, filename), sep="\t", index=False, header=True)



if __name__ == "__main__":
    main()
