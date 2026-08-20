workdir: "/omics/groups/OE0540/internal_temp/users/LIVI/Benchmarks/TensorQTL"

import os
import pandas as pd


benchmark_dir = "/omics/groups/OE0540/internal_temp/users/LIVI/Benchmarks/TensorQTL"
inputs_dir = "inputs_LIVI-10K-HVG-HEX-genes_15PCs_aggregate-donor-level"
genotype_dir = "/omics/groups/OE0540/internal/projects/DeepCellRegMap/OneK1K/filter_vcf_r08"
PLINK2 = "ALL_chroms.dose.filtered.R2_0.8_001MAF_HWE_trans-eQTLGen_plink2"
GT_PCs = "/omics/groups/OE0540/internal_temp/users/LIVI/10_GT_PCs.tsv"

CELLTYPES = pd.read_table("/omics/groups/OE0540/internal/users/danai/Data/OneK1K/celltypes.txt",
                          names=["celltype"], index_col=False, sep="\t"
                         )["celltype"].str.strip().values.tolist()
CELLTYPES = [ct for ct in CELLTYPES if ct not in ["Platelets", "Erythrocytes"]]

donor_col = "individual"
celltype_col = "cell_label"
inputs_prefix = inputs_dir+"_aggregation-mode-Mean"

n_gt_pcs = 10
window_trans = 5000000

experiment="LIVI-10K-HVG-HEX-genes_15PCs_10GT-PCs"

rule all:
    input:
        expand(os.path.join(benchmark_dir, "{celltype}", "{celltype}_"+experiment+"_trans-mapping_all-chroms.tsv"), celltype=CELLTYPES) ## TRANS MAPPING REQUIRES TOO MUCH CPU MEMORY (> 300 GB!);
    

rule run_tensorQTL:
    input:
        GT_PCs = GT_PCs,
        covars = os.path.join(benchmark_dir, "{celltype}", inputs_dir, inputs_prefix+"_{celltype}_Covariates.tsv"),
        sample_mapping = os.path.join(benchmark_dir, "{celltype}", inputs_dir, inputs_prefix+"_{celltype}_Sample-mapping-file.tsv"),
        pheno = os.path.join(benchmark_dir, "{celltype}", inputs_dir, inputs_prefix+"_{celltype}_Phenotype.tsv"),
        gene_anno = os.path.join(benchmark_dir, "{celltype}", inputs_dir, inputs_prefix+"_{celltype}_Feature-annotation-file.tsv")
    output:
        os.path.join(benchmark_dir, "{celltype}", "{celltype}_"+experiment+"_trans-mapping_all-chroms.tsv")
    params:
        genotype_dir = genotype_dir,
        plink = PLINK2,
        n_gt_pcs = n_gt_pcs,
        od = os.path.join(os.getcwd(), "{celltype}"),
        ofp = "{celltype}_"+experiment,
        window_trans = window_trans,
    conda:
        "tensorqtl"
    resources:
        mem="50GB",
        lsf_queue="gpu", 
        lsf_extra="-r -gpu num=1:j_exclusive=yes:gmem=3G -o /omics/groups/OE0540/internal_temp/users/LIVI/Benchmarks/TensorQTL/run_tensorqtl.out -e /omics/groups/OE0540/internal_temp/users/LIVI/Benchmarks/TensorQTL/run_tensorqtl.err"
    shell:
        """
        python /omics/groups/OE0540/internal/users/danai/scripts/LIVI_analyses/OneK1K/run_tensorqtl_cis_and_trans.py --genotype_dir {params.genotype_dir} --plink_genotype_file {params.plink} --gt_pcs_file {input.GT_PCs} --n_pcs {params.n_gt_pcs} --sample_covariates_file {input.covars} --sample_mapping_file {input.sample_mapping}  --phenotype_file {input.pheno} --gene_anno_file {input.gene_anno} --output_dir {params.od} --output_file_prefix {params.ofp} --quantile_transform --trans --window_trans {params.window_trans}
        """
        
