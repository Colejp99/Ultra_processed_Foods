# Ultra_processed_Foods
Analysis code for a cross-sectional study of ultra-processed food intake in 51 young adults, relating NOVA-defined UPF intake to gut and oral bacteria (16S rRNA), fungi (ITS), the fecal metabolome, diet, body composition and HbA1c. Includes QIIME 2, Python and R pipelines, unit tests and synthetic data.
README
upf-multiomics

Analysis Code for – Patoine et al. 2026

This study looks at ultra-processed food (UPF) intake in 51 young adults (48 analyzed). It relates intake to the gut and oral bacterial communities (16S rRNA V4), gut and oral fungal communities (ITS), the untargeted fecal metabolome, and diet, body composition, HbA1c and symptom outcomes.
The repository holds every statistical analysis in the article, from the QIIME 2 exports to the results tables. It also includes a generator for synthetic data, so the whole pipeline can be tested without the participant data.
Data availability
Data	Location
Raw 16S and ITS reads	NCBI SRA, BioProject PRJNA1572539 (BioSamples SAMN65924190–SAMN65924285)
Fecal metabolomics	[repository and accession to be added]
De-identified participant data	available from the corresponding author under a data use agreement (see the article)
Participant-level data are not included in this repository.
Layout
config/config.yaml paths, column names, analysis rules and variable families (edit this first) qiime2/run_qiime2.sh DADA2 denoising, SILVA 138.2 classification, MAFFT/FastTree tree, exports python/upf/ shared code: data loading, statistics, microbiome helpers, R bridge python/scripts/01-13_*.py one script per analysis step (run in order) R/ vegan, ANCOM-BC2, MaAsLin2, FEAST and Fisher exact scripts called from Python tests/ unit tests and a synthetic-data generator for an end-to-end run verify/ compares reproduced results with the published results workbook run_all.sh runs steps 01-13

Installation
conda env create -f environment.yml conda activate upf-multiomics Rscript R/install_packages.R # vegan, ANCOMBC, Maaslin2, FEAST, coin, jsonlite # LEfSe 1.1.2 in its own environment (only needed for the exploratory LEfSe in step 06): conda create -n lefse -c bioconda lefse=1.1.2 

Python 3.13 (SciPy 1.18, statsmodels 0.15, scikit-learn 1.9, scikit-bio 0.7.4, scikit-posthocs); R 4.3.3 (vegan 2.7.1, ANCOMBC 2.4.0, MaAsLin2 1.18.0, dada2 1.30.0, FEAST 0.1.0, coin 1.4.6); LEfSe 1.1.2; QIIME 2 2023.1; SILVA 138.2. Step 13 records the versions actually used in the README sheet of the output workbook.
Inputs
Put the inputs in 
data/
(or change the paths in 
config/config.yaml
):
File	Contents
data/metadata.csv	One row per completer (n = 51). It needs the ID, UPF % of energy (NOVA group 4), age, self-reported sex (
female
1/0), energy, weight and BMI. It also needs the 3-day-record completion flag, the sequencing-run columns, the 30 dietary, 15 body-composition, 4 cardiometabolic and 12 symptom/behavior variables, the WHO oral-health score and the Table 1 categorical variables. Missing values are coded 999. Map your column names on the right-hand side of 
config/config.yaml
.
data/qiime2_exports/{site}_table.tsv	Feature tables from 
qiime2/run_qiime2.sh
(
biom convert --to-tsv
). Sites are 
gut16S
, 
oral16S
, 
gutITS
and 
oralITS
; sample IDs are participant IDs.
data/qiime2_exports/{site}_taxonomy.tsv
, 
{site}_rooted_tree.nwk	16S taxonomy and midpoint-rooted trees
data/metabolomics/feature_table.csv	One row per injection, with 
sample_id
, 
sample_type
(
sample
, 
QC
, 
matrix_blank
, 
solvent_blank
) and one column per feature
data/metabolomics/feature_annotation.csv	feature
, 
name
(blank if unannotated), 
mz
and other annotation fields
data/fungal_genus_profile.csv
(optional)	Presence or absence of the 20 dominant fungal genera in the earlier profile (Poisson model in step 04)
Running
bash qiime2/run_qiime2.sh # in the QIIME 2 2023.1 environment bash run_all.sh # steps 01-13 with config/config.yaml 

Every script writes CSV files to 
results/
. Step 13 collects them into 
results/UPF_Results_reproduced.xlsx
. All random steps use the seed in 
config/config.yaml
; this covers rarefaction, permutations and cross-validation splits.
Step	Analysis	Main outputs
01	Analytic samples and Table 1. Exclusions: implausible energy (Banna cut-offs), Goldberg plausibility, BMI > 40 flag. Fisher–Freeman–Halton tests.	Table1.csv
, 
T1_fisher.csv
, 
01_analytic_samples.csv
02	UPF % vs 30 diet, 15 body-composition, 4 cardiometabolic and 12 symptom/behavior variables. Pearson or Spearman by Shapiro–Wilk; OLS (HC3) per 10 pp in three models; quartile and high-vs-low tests with post hoc contrasts. HbA1c trend and adjustment models. BH within family.	S3_*.csv
03	Microbiome tables. Rarefied alpha diversity (100 iterations; Shannon in bits, Chao1, Faith's PD), Bray–Curtis averaged over rarefactions, robust Aitchison distance.	data/processed/*
04	Alpha diversity vs UPF intake (10-index FDR family). Negative-binomial models of fungal ASV counts with log depth; depth sensitivity analyses.	S6_alpha.csv
, 
S6_fungal_sensitivity.csv
05	PERMANOVA (adonis2, 9,999 permutations; marginal terms), PERMDISP, Holm pairwise tests, PCoA	S7_beta*.csv
, 
S7_permdisp.csv
06	ANCOM-BC2 (four models plus per-SD fiber and added sugars), MaAsLin2 (TSS-log and CLR), LEfSe, genus summaries for the cladograms	S8_*.csv
, 
S21_LEfSe.csv
, 
S22_fiber_addsugars.csv
, 
Fig5_tree_*.csv
07	Metabolome preprocessing (blank filter, detection, TIC + PQN, half-minimum imputation, log2, autoscaling). PCA, per-feature associations, marginal PERMANOVA (4,999 permutations), Mantel and PROTEST against microbial distances.	S11_*.csv
, 
S12_metab_PERMANOVA.csv
, 
S13_metab_microbiome.csv
08	Prediction of UPF intake by repeated nested CV: ridge, ridge classifier, random forest, elastic net. Whole-pipeline permutation tests.	S14_prediction*.csv
09	Oral-to-gut source tracking (FEAST) and exact-sequence sharing	S20_source_tracking*.csv
10	WHO oral-health score vs diet, host variables, diversity, community structure and oral genera	S23_WHO_*.csv
11	Spearman heatmaps of 17 host variables × alpha diversity, genera and annotated metabolites	S17_*.csv
12	Robustness in four analytic samples; adjustment for fiber density and HEI-2020; diet-variable screen	S18_*.csv
, 
S19_*.csv
13	Results workbook	UPF_Results_reproduced.xlsx
Runtime. Most steps take minutes. Step 08 refits the whole nested cross-validation for every permutation: 8 blocks × (1 + 200) runs × 10 repeats × 5 folds, with inner tuning. It takes several hours on one core. Set 
UPF_N_JOBS
to choose how many cores the permutations use (default: all).
Testing
pytest # unit tests (seconds) pytest -m slow tests/test_pipeline.py # end-to-end run on synthetic data (needs R with vegan; ~10 min) 

tests/make_synthetic_data.py OUTDIR
writes random data with the same structure as the real inputs. It also writes a test config with reduced iteration and permutation counts. The ANCOM-BC2, MaAsLin2, LEfSe and FEAST calls are skipped with a message when those packages are not installed.
Verifying against the published results
python verify/compare_to_workbook.py path/to/UPF_Results_v12.xlsx 

The script matches reproduced tables to the published results workbook and reports the largest difference for each statistic. Deterministic statistics should agree to rounding: correlations, regression coefficients and group tests. Statistics that depend on random draws agree within Monte Carlo error: rarefied diversity, permutation P values and cross-validated performance.
License
MIT (see 
LICENSE
).

