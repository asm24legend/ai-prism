# AI-PRISM (LUAD): Bio_ClinicalBERT (windowed) with per-gene heads

Predicts mutation status of **KRAS, MUC16, RYR2, TP53, TTN** from lung adenocarcinoma pathology reports.

```
report text -> clean / (optional) mask gene names
            -> up to 5 overlapping windows of 510 text tokens (+ CLS/SEP = 512), overlap 10
            -> emilyalsentzer/Bio_ClinicalBERT -> window vectors -> pool (mean | max | attention) -> report vector z
            -> one linear head per gene -> sigmoid -> p_gene
labels: 1 mutated / 0 sequenced, not mutated / NaN unknown  -> masked loss, masked metrics
```

Why this encoder: Bio_ClinicalBERT has 512 trained positions, so each report is cut into windows of 510 text tokens
(overlap 10, at most 5 windows; longer reports are truncated and counted at start-up). `Simonlee711/Clinical_ModernBERT`
turned out to be a classic BERT whose position table is trained for only ~127 slots (it loads as `BertModel`, not
ModernBERT), so it is kept only as an optional comparison (`configs/frozen_clinicalmodernbert.yaml`, ~125-token windows).
`src.encoder_check` reads the loaded weights and sets the window to the trained positions for any encoder.

## Layout
| Path | Purpose |
|---|---|
| `configs/*.yaml` | one committed config per experiment (never edit after a run) |
| `src/config.py` | defaults + validation (unknown keys are an error) |
| `src/data.py` | three-state labels (MAF + sequenced list, or Tested_Genes), cohort, site codes, splits |
| `src/preprocess.py` | cleaning, gene-name masking, optional site-boilerplate stripping, gene-mention report |
| `src/chunking.py`, `src/encoder_check.py` | windowing; position-table check; masked-word test |
| `src/model.py`, `src/losses.py`, `src/metrics.py` | model, masked BCE, masked metrics + bootstrap CIs |
| `src/embed.py` | encode every report once with the frozen encoder, cache window vectors |
| `src/baselines.py` | prevalence / site / TMB / TF-IDF / frozen-embedding baselines with permutation tests |
| `src/train.py` | fine-tuning (only if a baseline shows signal) |
| `tools/check_encoder.py` (run as `python -m tools.check_encoder`) | run on any encoder before use |
| `tests/` | `pytest` unit tests |

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install torch && pip install -r requirements.txt   # GPU: install the CUDA build of torch first
pytest -q
```

## Labels - read this (round-2 review R1, R2)
A label is **1** (qualifying mutation), **0** (sequenced, no qualifying mutation) or **NaN** (unknown). `Mut_Genes` lists only
mutated genes, so it cannot show which genes were tested; the code therefore never builds labels from it alone. It needs
test data and raises an error otherwise:

1. `maf_path` - mutation calls, and `sequenced_ids_path` - the patients that were sequenced
   (`resources/luad_tcga_cases_sequenced.txt` is included: 230 TCGA-LUAD samples). A sequenced patient with no qualifying
   mutation in the five genes is a real 0 for all five and **stays in the cohort** (`cohort: sequenced`).
2. Or a `Tested_Genes` column in the label table (semicolon-separated genes tested per patient).

Download the mutation calls once (68 MB; PowerShell):
```powershell
New-Item -ItemType Directory -Force data | Out-Null
Invoke-WebRequest -Uri "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/luad_tcga/data_mutations.txt" -OutFile "data\luad_tcga_data_mutations.txt"
```
(or cBioPortal -> study `luad_tcga` -> Download, or the GDC masked somatic MAF). At start-up the code prints the cohort
composition (patients with a panel mutation vs all-negative) and compares your table with the MAF-derived labels, which shows
which definition of "mutated" the table used. `mutation_definition` (`nonsilent` | `kras_hotspot`) is a team decision.
TMB is the count of non-silent mutations outside the five panel genes.

## Order of work (follows the reviews)
```bash
python -m tools.check_encoder --model emilyalsentzer/Bio_ClinicalBERT     # 1. encoder sanity
python -m src.embed     --config configs/frozen_baselines.yaml            # 2. cache frozen window vectors (raw, masked, masked_p53)
python -m src.baselines --config configs/frozen_baselines.yaml            # 3. baselines under both fold schemes
python -m src.embed --config configs/frozen_clinicalmodernbert.yaml       #    optional comparison encoder (then src.baselines with the same config)
python -m src.train     --config configs/finetune.yaml                    # 4. only if step 3 shows signal
```

## How to read the baseline results (R3-R5)
* `baseline_results.csv` has one row per variant x fold scheme x gene x model. `auroc` is the **pooled** out-of-fold AUROC,
  `fold_auroc` the mean **within-fold** AUROC. A model with no information pools to < 0.5 under hospital-grouped folds
  (its within-fold AUROC is 0.5), so judge every model by its own permutation p-value (`perm_p`), not against 0.5.
* The hospital-only baseline (`site_lr`) always uses ordinary stratified folds; under hospital-grouped folds it cannot see a
  hospital effect. `scheme_gap.csv` gives text-model AUROC under grouped minus ordinary folds: a large negative gap means the
  model was recognising hospital templates.
* One **primary analysis** is declared in the config (`primary_variant/model/cv_scheme`); its five genes are corrected with
  Bonferroni 0.05/5 (`sig_primary_bonferroni`). `sig_all_text_tests_bonferroni` corrects over every text-model test and needs a
  large `n_perm` (a note is printed). Everything not primary is secondary.
* Variants: `raw`, `masked` (gene names and variant notation hidden), `masked_p53` (also hides p53 immunostain text). Whether
  p53 staining is signal or leakage is a team decision (specification open problem 8); report TP53 under both.
* `gene_mentions.csv` lists every report that names a panel gene or mentions p53, with context.

## Outputs (`runs/<exp>/`)
`config_used.json`, `config_source.yaml`, `run_info.json` (git commit), `label_counts.csv`, `cohort_summary.json`,
`gene_mentions.csv`, `baseline_results.csv`, `baseline_notes.json`, `scheme_gap.csv`, `text_plus_tmb_vs_tmb.csv`,
`summary.json`, `oof_predictions.csv`. Commit them with the config.

Hyperparameter tables: `python -m tools.make_hyperparameter_table configs/finetune.yaml` (generated, not hand-written).
