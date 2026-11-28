import numpy as np
import pandas as pd
import pytest
import torch

from src.chunking import window_ids
from src.data import GENES, parse_mut_genes, make_splits, site_of
from src.encoder_check import trained_position_length
from src.losses import masked_bce, no_information_floor
from src.metrics import evaluate
from src.model import ChunkPooler
from src.preprocess import mask_gene_text


def test_windows_cover_everything_and_overlap():
    ids = list(range(300))
    w = window_ids(ids, 125, 16)
    assert w[0][0] == 0 and w[-1][-1] == 299 and all(len(c) <= 125 for c in w)
    assert set(x for c in w for x in c) == set(ids)
    assert w[1][0] == 125 - 16
    assert window_ids([], 10, 2) == [[]]


def test_unknown_is_not_zero_and_masked_loss_ignores_it():
    logits = torch.zeros(2, 5, requires_grad=True)
    y = torch.tensor([[1., 0., float("nan"), 1., 0.], [float("nan")] * 5])
    masked_bce(logits, y).backward()
    g = logits.grad
    assert g[0, 2] == 0 and (g[1] == 0).all() and g[0, 0] != 0


def test_masked_metrics_only_score_known():
    Y = np.array([[1, np.nan, 0, 1, 0]] * 3 + [[0, 1, 1, 0, 1]] * 3, dtype=float)
    Y[0, 0] = np.nan
    P = np.random.rand(6, 5)
    r = evaluate(Y, P)
    assert r["KRAS"]["n_known"] == 5 and r["MUC16"]["n_known"] == 3


def test_parse_mut_genes():
    assert parse_mut_genes("KRAS; TP53")[0] == {"KRAS", "TP53"}
    assert parse_mut_genes(float("nan"))[0] == set()
    with pytest.raises(ValueError):
        parse_mut_genes("KRAS G12C; TP53")


def test_trained_position_length_detects_cutoff():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(768, generator=g)
    trained = base + 0.7 * torch.randn(127, 768, generator=g)       # neighbouring slots share structure
    untrained = torch.randn(1000, 768, generator=g)                  # random initial values
    assert trained_position_length(torch.cat([trained, untrained])) == 127
    assert trained_position_length(trained) == 127                   # no drop -> all slots trusted


def test_pooler_matches_manual():
    v = torch.randn(5, 4); owner = torch.tensor([0, 0, 1, 1, 1])
    assert torch.allclose(ChunkPooler("mean", 4)(v, owner, 2)[0], v[:2].mean(0), atol=1e-6)
    assert torch.allclose(ChunkPooler("max", 4)(v, owner, 2)[1], v[2:].max(0).values, atol=1e-6)
    a = ChunkPooler("attn", 4)(v, owner, 2)
    assert a.shape == (2, 4) and torch.isfinite(a).all()


def test_mask_genes():
    t = mask_gene_text("KRAS mutation G12C detected; TP53 wild type, T2N0")
    assert "KRAS" not in t and "G12C" not in t and "TP53" not in t and "T2N0" in t


def test_site_grouped_splits_never_share_a_site():
    rng = np.random.default_rng(0)
    Y = (rng.random((120, 5)) < 0.5).astype(float)
    sites = rng.choice(list("abcdefgh"), 120)
    for tr, te in make_splits(Y, sites, 4, 0, "site_grouped"):
        assert not set(sites[tr]) & set(sites[te])


# ---------------------------- round 2 ---------------------------- #
import argparse
import subprocess
import sys
from pathlib import Path

from src.config import DEFAULTS
from src.data import load_labels
from src.preprocess import gene_mentions

ROOT = Path(__file__).resolve().parent.parent


def _cfg(**kw):
    return argparse.Namespace(**{**DEFAULTS, **kw})


def test_table_without_test_information_is_an_error(tmp_path):
    """R1: 'Mut_Genes' alone cannot show which genes were tested -> must fail, never produce 0."""
    p = tmp_path / "t.csv"
    pd.DataFrame({"Patient_ID": ["TCGA-05-0001", "TCGA-05-0002"], "Text_Report": ["a", "b"],
                  "Mut_Genes": ["KRAS", "TP53; TTN"]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="never set to 0"):
        load_labels(_cfg(csv_path=str(p), maf_path=None))


def test_removed_flags_are_gone():
    assert "assume_tested_if_recorded" not in DEFAULTS and "acknowledge_label_assumption" not in DEFAULTS


def test_tested_genes_column_gives_nan_for_untested(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame({"Patient_ID": ["TCGA-05-0001"], "Text_Report": ["a"], "Mut_Genes": ["KRAS"],
                  "Tested_Genes": ["KRAS; TP53"]}).to_csv(p, index=False)
    r = load_labels(_cfg(csv_path=str(p), maf_path=None)).iloc[0]
    assert r["KRAS"] == 1 and r["TP53"] == 0 and np.isnan(r["TTN"]) and np.isnan(r["MUC16"])


def _maf_setup(tmp_path, with_seq=True):
    maf = pd.DataFrame({
        "Tumor_Sample_Barcode": ["TCGA-05-0001-01A", "TCGA-05-0001-01A", "TCGA-05-0002-01A", "TCGA-05-0003-01A"],
        "Hugo_Symbol": ["KRAS", "TTN", "EGFR", "TP53"],
        "Variant_Classification": ["Missense_Mutation", "Silent", "Missense_Mutation", "Missense_Mutation"],
        "HGVSp_Short": ["p.G12C", "p.A1A", "p.L858R", "p.R273H"]})
    maf.to_csv(tmp_path / "m.maf", sep="\t", index=False)
    (tmp_path / "seq.txt").write_text("case_list_ids: TCGA-05-0001-01\tTCGA-05-0002-01\tTCGA-05-0003-01\tTCGA-05-0004-01\n")
    return _cfg(maf_path=str(tmp_path / "m.maf"), sequenced_ids_path=str(tmp_path / "seq.txt") if with_seq else None,
                csv_path=str(tmp_path / "none.csv"))


def test_sequenced_patient_without_panel_mutation_is_all_zero_and_stays(tmp_path):
    """R2: EGFR-only and mutation-free sequenced patients are real 0 rows, not removed and not unknown."""
    df = load_labels(_maf_setup(tmp_path)).set_index("Patient_ID")
    assert (df.loc["TCGA-05-0002", GENES] == 0).all()          # EGFR only -> all-zero for the five genes
    assert (df.loc["TCGA-05-0004", GENES] == 0).all()          # sequenced, no calls at all -> all-zero
    assert df.loc["TCGA-05-0001", "KRAS"] == 1 and df.loc["TCGA-05-0001", "TTN"] == 0   # silent TTN is not qualifying
    assert len(df) == 4 and df[GENES].notna().all().all()


def test_unsequenced_patient_is_unknown_and_no_list_is_an_error(tmp_path):
    cfg = _maf_setup(tmp_path)
    cfg.cohort = "table"
    pd.DataFrame({"Patient_ID": ["TCGA-05-0009"], "Text_Report": ["x"], "Mut_Genes": ["KRAS"]}).to_csv(tmp_path / "t.csv", index=False)
    cfg.csv_path = str(tmp_path / "t.csv")
    assert load_labels(cfg)[GENES].isna().all().all()           # not sequenced -> unknown, never 0
    with pytest.raises(FileNotFoundError, match="sequenced_ids_path"):
        load_labels(_maf_setup(tmp_path, with_seq=False))


def test_tmb_excludes_panel_genes(tmp_path):
    df = load_labels(_maf_setup(tmp_path)).set_index("Patient_ID")
    assert df.loc["TCGA-05-0001", "TMB"] == 0 and df.loc["TCGA-05-0002", "TMB"] == 1   # KRAS not counted, EGFR counted


def test_p53_mentions_are_listed():
    rows = gene_mentions(["p53 immunostain positive in 80% of cells", "no marker"], ["A", "B"])
    assert len(rows) == 1 and rows[0]["n_p53_hits"] == 1 and rows[0]["n_gene_hits"] == 0


def test_prevalence_model_is_below_chance_pooled_but_judged_by_its_null():
    """R4: a no-information model scores below 0.5 pooled under grouped folds; within-fold AUROC is exactly 0.5."""
    from src.baselines import cv_oof
    from src.data import make_gene_splits
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    pooled = []
    for _ in range(30):
        y = (rng.random(150) < 0.3).astype(int)
        sites = rng.choice([f"s{i}" for i in range(12)], 150)
        sp = make_gene_splits(y, sites, 5, int(rng.integers(1e6)), "site_grouped")
        oof, fold_auc = cv_oof(np.zeros((150, 1)), y, sp, 1.0, False, "prevalence")
        assert fold_auc == 0.5
        pooled.append(roc_auc_score(y, oof))
    assert np.mean(pooled) < 0.49


def test_cli_commands_documented_in_readme_work():
    """R7: `python -m tools.make_hyperparameter_table` and the script form both run from the repository root."""
    for cmd in ([sys.executable, "-m", "tools.make_hyperparameter_table", "configs/finetune.yaml"],
                [sys.executable, "tools/make_hyperparameter_table.py", "configs/finetune.yaml"]):
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0 and "model_name" in r.stdout, r.stderr
