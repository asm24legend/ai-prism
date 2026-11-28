"""Cheap baselines under repeated CV, run BEFORE any fine-tuning (Issues 1, 6, 7, 9; round-2 R3-R6).

    python -m src.embed     --config configs/frozen_baselines.yaml     # once, for the embedding baselines
    python -m src.baselines --config configs/frozen_baselines.yaml

Models: prevalence | site_lr | tmb_lr | tfidf_lr | emb_lr | emb_tmb_lr. Per gene, only patients with a known label.
* Text models are scored under every scheme in `cv_schemes` (hospital-grouped and ordinary stratified folds); the gap
  between the two is written to scheme_gap.csv (R3). The hospital-only baseline always uses ordinary stratified folds,
  because under hospital-grouped folds it sees no test hospital in training and cannot measure anything.
* Every row has the pooled out-of-fold AUROC (`auroc`) AND the mean within-fold AUROC (`fold_auroc`) (R4): the pooled
  AUROC of a model with no information is below 0.5 under grouped folds, so each model is also judged against its own
  permutation null (`perm_p`), which contains that effect. Prevalence is computed like any other model.
* Multiple testing (R5): one declared primary analysis (primary_*) is corrected over the five genes; all text-model tests
  are additionally corrected over their total number. A warning is printed if n_perm is too small to reach either threshold.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import load_config
from .data import GENES, make_gene_splits
from .embed import cache_path, load_embeddings
from .metrics import bootstrap_auroc_ci
from .model import pool_numpy
from .pipeline import load_dataset, record_run

TEXT_MODELS = ("tfidf_lr", "emb_lr", "emb_tmb_lr")
LABEL_ONLY = ("prevalence", "site_lr", "tmb_lr")        # do not depend on the text variant: run once, variant="none"


def model_C(name, cfg):
    """L2 strength: sparse tf-idf and 1-3 dim features need weak penalties; dense 768-d embeddings a stronger one."""
    return {"tfidf_lr": cfg.tfidf_C, "emb_lr": cfg.lr_C, "emb_tmb_lr": cfg.lr_C}.get(name, cfg.lowdim_C)


def cv_oof(X, y, splits, C, scale, kind="lr"):
    """-> (out-of-fold probabilities averaged over repeats, mean within-fold AUROC). The scaler is fit inside each
    training fold. kind='prevalence' predicts the training-fold prevalence (a model with no information)."""
    acc, cnt, fold_auc = np.zeros(len(y)), np.zeros(len(y)), []
    for tr, te in splits:
        if kind == "prevalence":
            m = DummyClassifier(strategy="prior").fit(np.zeros((len(tr), 1)), y[tr])
            p = m.predict_proba(np.zeros((len(te), 1)))[:, 1]
        else:
            Xtr, Xte = X[tr], X[te]
            if scale:
                sc = StandardScaler().fit(Xtr)
                Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
            p = LogisticRegression(C=C, max_iter=5000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        acc[te] += p
        cnt[te] += 1
        if len(np.unique(y[te])) == 2:
            fold_auc.append(roc_auc_score(y[te], p))
    return acc / np.maximum(cnt, 1), (float(np.mean(fold_auc)) if fold_auc else float("nan"))


def perm_null(X, y, splits, C, scale, kind, n_perm, seed, n_jobs):
    """Pooled AUROC of the same pipeline on label-permuted data (same folds): the chance distribution of this model."""
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(y) for _ in range(n_perm)]
    one = lambda yp: roc_auc_score(yp, cv_oof(X, yp, splits, C, scale, kind)[0])
    return np.array(Parallel(n_jobs=n_jobs)(delayed(one)(yp) for yp in perms))


def build_features(name, df, tfidf_X, emb_pooled):
    if name == "prevalence":
        return np.zeros((len(df), 1)), False
    if name == "site_lr":
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit_transform(df[["site"]]), False
    if name == "tmb_lr":
        return np.log1p(df[["TMB"]].values.astype(float)), True
    if name == "tfidf_lr":
        return tfidf_X, False
    if name == "emb_lr":
        return emb_pooled, True
    if name == "emb_tmb_lr":
        tmb = np.log1p(df[["TMB"]].values.astype(float))
        return np.hstack([emb_pooled, np.repeat(tmb, 8, axis=1)]), True      # TMB repeated so it survives L2 shrinkage
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)
    out = Path(cfg.output_dir)
    record_run(cfg, out, args.config)
    rng = np.random.default_rng(cfg.seed)
    rows, delta_rows, tmb_cache = [], [], {}

    for vi, variant in enumerate(cfg.variants):
        df = load_dataset(cfg, out, variant=variant)
        has_tmb = df["TMB"].notna().all()
        if not has_tmb:
            print("[warn] TMB unavailable for all patients (give maf_path or tmb_path): TMB baselines skipped.")
        wanted = [m for m in cfg.baseline_models if has_tmb or "tmb" not in m]
        models = [m for m in wanted if m in LABEL_ONLY and vi == 0] + [m for m in wanted if m in TEXT_MODELS]
        tfidf_X = emb_pooled = None
        if "tfidf_lr" in models:    # IDF is fit on all texts without labels (unsupervised, no label leakage)
            tfidf_X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                      max_features=cfg.tfidf_max_features).fit_transform(df["clean"]).tocsr()
        if {"emb_lr", "emb_tmb_lr"} & set(models):
            p = cache_path(cfg, variant)
            if not p.exists():
                print(f"[warn] {p} not found (run src.embed first): embedding baselines skipped for '{variant}'.")
                models = [m for m in models if not m.startswith("emb")]
            else:
                emb_pooled = np.stack([pool_numpy(v, cfg.chunk_pooling) for v in load_embeddings(p, df["Patient_ID"])])

        for j, g in enumerate(GENES):
            known = ~df[g].isna().values
            y = df[g].values[known].astype(int)
            if min((y == 1).sum(), (y == 0).sum()) < 5:
                print(f"[skip] {g}: too few known positives/negatives")
                continue
            sub = df[known].reset_index(drop=True)
            splits_by = {}
            get_splits = lambda sch: splits_by.setdefault(
                sch, make_gene_splits(y, sub["site"].values, cfg.n_folds, cfg.seed, sch, cfg.n_repeats))
            oofs = {}
            for k, m in enumerate(models):
                kind = "prevalence" if m == "prevalence" else "lr"
                X, scale = build_features(m, sub, None if tfidf_X is None else tfidf_X[known],
                                          None if emb_pooled is None else emb_pooled[known])
                C = model_C(m, cfg)
                schemes = ["multilabel"] if m == "site_lr" else list(cfg.cv_schemes)   # hospital-only: ordinary folds only
                for scheme in schemes:
                    splits = get_splits(scheme)
                    oof, fold_auc = cv_oof(X, y, splits, C, scale, kind)
                    oofs[(m, scheme)] = oof
                    auc = roc_auc_score(y, oof)
                    lo, hi = bootstrap_auroc_ci(y, oof, cfg.n_boot, cfg.seed + j)
                    pval = np.nan
                    if m in cfg.perm_models and cfg.n_perm > 0:
                        sp = splits[:cfg.n_folds * cfg.perm_repeats]
                        ref = roc_auc_score(y, cv_oof(X, y, sp, C, scale, kind)[0])
                        null = perm_null(X, y, sp, C, scale, kind, cfg.n_perm, cfg.seed * 7919 + j * 101 + k, cfg.n_jobs)
                        pval = float((1 + (null >= ref).sum()) / (1 + cfg.n_perm))
                    rows.append({"variant": variant if m in TEXT_MODELS else "none", "cv_scheme": scheme, "gene": g,
                                 "model": m, "n_known": len(y), "n_pos": int(y.sum()), "auroc": auc,
                                 "fold_auroc": fold_auc, "ci_lo": lo, "ci_hi": hi, "perm_p": pval})
                    print(f"[{rows[-1]['variant']}/{scheme}] {g:5s} {m:11s} pooled {auc:.3f} [{lo:.3f}, {hi:.3f}] "
                          f"within-fold {fold_auc:.3f}" + (f"  perm p={pval:.4f}" if pval == pval else ""))
                    if m == "tmb_lr":
                        tmb_cache[(g, scheme)] = pd.Series(oof, index=sub["Patient_ID"].values)
            for scheme in cfg.cv_schemes:      # does text add anything beyond mutation burden?
                if ("emb_tmb_lr", scheme) in oofs and (g, scheme) in tmb_cache:
                    a = pd.Series(oofs[("emb_tmb_lr", scheme)], index=sub["Patient_ID"].values)
                    b = tmb_cache[(g, scheme)]
                    ids = a.index.intersection(b.index)
                    yy = pd.Series(y, index=sub["Patient_ID"].values)[ids].values
                    a, b = a[ids].values, b[ids].values
                    pos, neg = np.where(yy == 1)[0], np.where(yy == 0)[0]
                    d = []
                    for _ in range(cfg.n_boot):
                        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
                        d.append(roc_auc_score(yy[idx], a[idx]) - roc_auc_score(yy[idx], b[idx]))
                    delta_rows.append({"variant": variant, "cv_scheme": scheme, "gene": g,
                                       "delta_auroc": roc_auc_score(yy, a) - roc_auc_score(yy, b),
                                       "ci_lo": float(np.quantile(d, 0.025)), "ci_hi": float(np.quantile(d, 0.975))})

    res = pd.DataFrame(rows)
    # ---- multiple testing (R5): primary analysis over the 5 genes, plus a correction over all text-model tests ----
    is_text = res["model"].isin(TEXT_MODELS) & res["perm_p"].notna()
    n_tests = int(is_text.sum())
    is_primary = (res["variant"] == cfg.primary_variant) & (res["model"] == cfg.primary_model) \
        & (res["cv_scheme"] == cfg.primary_cv_scheme) & res["perm_p"].notna()
    res["primary"] = is_primary
    res["sig_primary_bonferroni"] = np.where(is_primary, res["perm_p"] < 0.05 / len(GENES), None)
    res["sig_all_text_tests_bonferroni"] = np.where(is_text, res["perm_p"] < 0.05 / max(n_tests, 1), None)
    if cfg.n_perm > 0:
        min_p = 1 / (1 + cfg.n_perm)
        if min_p > 0.05 / len(GENES):
            print(f"[warn] n_perm={cfg.n_perm}: smallest possible p ({min_p:.4f}) exceeds the primary Bonferroni threshold "
                  f"({0.05 / len(GENES):.4f}); the primary analysis cannot be significant. Raise n_perm.")
        if min_p > 0.05 / max(n_tests, 1):
            need = int(np.ceil(max(n_tests, 1) / 0.05))
            print(f"[note] correcting over all {n_tests} text-model tests needs n_perm >= {need}; with n_perm={cfg.n_perm} "
                  f"`sig_all_text_tests_bonferroni` cannot be True. The declared primary analysis is not affected.")
        if not is_primary.any():
            print("[warn] the declared primary analysis (primary_variant/model/cv_scheme) matches no tested row.")
    res.to_csv(out / "baseline_results.csv", index=False)
    json.dump({"n_text_model_tests": n_tests, "n_perm": cfg.n_perm, "perm_repeats": cfg.perm_repeats,
               "primary": {"variant": cfg.primary_variant, "model": cfg.primary_model, "cv_scheme": cfg.primary_cv_scheme}},
              open(out / "baseline_notes.json", "w"), indent=2)
    # ---- hospital effect (R3): text model under grouped vs ordinary folds ----
    txt = res[res["model"].isin(TEXT_MODELS)]
    if not txt.empty and {"site_grouped", "multilabel"} <= set(txt["cv_scheme"]):
        w = txt.pivot_table(index=["variant", "gene", "model"], columns="cv_scheme", values="auroc").reset_index()
        w["gap_grouped_minus_ordinary"] = w["site_grouped"] - w["multilabel"]
        w.to_csv(out / "scheme_gap.csv", index=False)
        print("\n[scheme gap] AUROC under hospital-grouped minus ordinary folds (a large negative gap = hospital template effect):")
        print(w.round(3).to_string(index=False))
    if delta_rows:
        pd.DataFrame(delta_rows).to_csv(out / "text_plus_tmb_vs_tmb.csv", index=False)
    print("\n" + res.pivot_table(index=["variant", "cv_scheme", "model"], columns="gene", values="auroc").round(3).to_string())


if __name__ == "__main__":
    main()
