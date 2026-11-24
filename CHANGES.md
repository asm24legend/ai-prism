# What changed, mapped to the review (AI-PRISM_Review.pdf)

Encoder: Clinical ModernBERT, windowed. Default overlap 10, max_chunks 24 (raise if reports are truncated). Switching to a
512-token encoder (e.g. Bio_ClinicalBERT) only needs `model_name`, `max_chunks: 5`.

| Issue | Fix | Where |
|---|---|---|
| 2 Encoder reads ~126 tokens | Clinical ModernBERT kept. Reports are split into overlapping windows that fit the trained positions (auto-detected from the weights: 127 slots -> 125 text tokens + CLS/SEP), encoded, and pooled (mean / max / attention). `window_tokens` larger than the trusted length is refused. Startup prints the real class and trusted positions. | `src/chunking.py`, `src/encoder_check.py`, `src/model.py`, `tools/check_encoder.py` |
| 3 Unknown treated as 0 | Labels are 1 / 0 / NaN. Masked BCE (unknown = no gradient), masked metrics, NaN-aware prevalence for bias init and pos_weight, unknown indicators in stratification. Patients with no known label are excluded, not zeroed. MAF + sequenced-ID mode builds real labels. | `src/data.py`, `src/losses.py`, `src/metrics.py` |
| 4 Loss rewards "mutated" for all | ASL removed. Plain masked BCE (optional pos_weight). Training AUROC logged each epoch next to loss and the no-information loss floor. | `src/losses.py`, `src/train.py` |
| 1 Panel checks | `mutation_definition` (nonsilent / kras_hotspot), TMB from MAF or file, TMB-only baseline and text+TMB vs TMB-only AUROC difference with bootstrap CI, per-gene known positive / negative counts with warnings. | `src/data.py`, `src/baselines.py` |
| 5 Not reproducible | Committed config per experiment; unknown config keys are errors; each run saves `config_used.json`, `config_source.yaml`, git commit + library versions; `.gitignore` no longer hides run outputs; stale `hyperparameters.pdf` removed, table generated from config; README rewritten to match the code. | `configs/`, `src/config.py`, `src/pipeline.py`, `tools/make_hyperparameter_table.py` |
| 6 Site confound | Site code parsed; site-only baseline; `cv_scheme: site_grouped` (StratifiedGroupKFold); optional unsupervised boilerplate stripping per site. | `src/data.py`, `src/baselines.py`, `src/preprocess.py` |
| 7 Reports state the mutation | `gene_mentions.csv` lists every report naming a panel gene with context; `mask_genes` replaces gene names and variant notation; baselines run `raw` and `masked` variants. p53 immunostain is left unmasked by default (`mask_p53_ihc`). | `src/preprocess.py`, `src/pipeline.py` |
| 8 ~25-patient model selection, ~8 updates | Validation split, best-epoch selection and F1 threshold tuning removed. Fixed schedule; batch of 8 patients (windows are short); linear heads and a frozen encoder by default; repeated CV; headline = pooled out-of-fold AUROC/AUPRC with bootstrap CI. | `src/train.py`, `configs/` |
| 9 No baselines first | `src.embed` caches frozen vectors; `src.baselines` runs prevalence, site, TMB, TF-IDF, frozen-embedding (+TMB) with label-permutation p-values and a Bonferroni flag. | `src/embed.py`, `src/baselines.py` |
| 10 Minor | Linear heads (specification) with `mlp` optional; last accumulation group divided by its true size; no phase-2 restart from a checkpoint (fixed schedule); Mut_Genes tokens validated (an entry like "KRAS G12C" raises); text cleaning and truncation count reported. | various |


## Round 2 (AI-PRISM_Review_Round2_2026-11-20.pdf)

| Item | Fix | Where |
|---|---|---|
| R1 unlisted genes labelled 0 | `assume_tested_if_recorded` and `acknowledge_label_assumption` removed from code and configs. Labels come only from MAF + sequenced list or a `Tested_Genes` column; table mode without test information raises an error; a MAF without a sequenced list raises an error. Unit tests cover all of it. `read_ids` accepts cBioPortal case lists, CSV or plain text. | `src/data.py`, `configs/`, `tests/` |
| R2 patients without panel mutations removed | `cohort: sequenced` builds the cohort from sequenced patients, so sequenced patients without a qualifying mutation are all-0 rows and stay in. The number of all-negative patients is printed and saved (`cohort_summary.json`); a warning appears if there are none. The table is cross-checked against the MAF labels. | `src/data.py`, `src/pipeline.py` |
| R3 hospital-only baseline blind under grouped folds | `site_lr` always uses ordinary stratified folds. Text models run under every scheme in `cv_schemes`; `scheme_gap.csv` holds the difference. | `src/baselines.py` |
| R4 pooled AUROC of "no information" < 0.5 | Within-fold AUROC reported next to pooled AUROC. Prevalence is computed like any model, and prevalence, hospital and TMB baselines get permutation nulls. | `src/baselines.py` |
| R5 correction counts 5 tests, 20 run | One declared primary analysis (Bonferroni over its 5 genes) plus a correction over all text-model tests; `n_perm` default 1000, with a printed note when it is too small for the all-tests threshold. The permutation null uses `perm_repeats` repeats and runs in parallel (`n_jobs`). | `src/baselines.py`, `src/config.py` |
| R6 p53 | `gene_mentions.csv` also lists p53 mentions; new variant `masked_p53`. Not decided by default. | `src/preprocess.py`, `src/pipeline.py` |
| R7 smaller | README commands use `python -m tools.x` (and both tools also work as scripts); TMB excludes the five panel genes; these notes added; second config `configs/frozen_bioclinicalbert.yaml` (510-token windows, up to 6). | various |

Still needs the team / the data: the mutation calls file (`data/luad_tcga_data_mutations.txt`), the definition of
"mutated", the p53 decision, running the real encoder, and documenting how the original 191-patient table was built.
