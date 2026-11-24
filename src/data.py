"""Three-state labels, text join, site codes, and patient-level splits.

Label states per patient and gene:  1 = mutated,  0 = sequenced and not mutated,  NaN = unknown.
Unknown is NEVER turned into 0 (specification, Model B; review Issue 3).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

GENES = ["KRAS", "MUC16", "RYR2", "TP53", "TTN"]
NONSILENT = {"Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site",
             "In_Frame_Del", "In_Frame_Ins", "Translation_Start_Site", "Nonstop_Mutation"}
KRAS_HOTSPOT_RE = re.compile(r"^p\.[A-Z](12|13|61)[A-Z*]")


def site_of(patient_id):
    """'TCGA-05-5423' -> '05' (tissue source site)."""
    return str(patient_id).split("-")[1]


# ----------------------------- labels ----------------------------- #
def parse_mut_genes(cell):
    """'KRAS; TP53' -> ({'KRAS','TP53'}, [unrecognised tokens]). Raises on 'KRAS G12C'-style entries that
    would otherwise silently become 0."""
    if not isinstance(cell, str) or not cell.strip():
        return set(), []
    genes, other = set(), []
    for tok in (t.strip().upper() for t in cell.split(";")):
        if not tok:
            continue
        if tok in GENES:
            genes.add(tok)
        elif tok.split()[0] in GENES or re.split(r"[,/|]", tok)[0] in GENES:
            raise ValueError(f"Unparseable Mut_Genes token {tok!r}: looks like a panel gene with extra text "
                             f"or a different separator; fix the table or the parser.")
        else:
            other.append(tok)
    return genes, other


def read_ids(path):
    """Patient IDs (first 12 characters, upper case) from a cBioPortal case list ('case_list_ids: ...'), a CSV with a
    Patient_ID column (or whose first column holds the IDs), or a plain text file with one ID per line."""
    raw = Path(path).read_text()
    if "case_list_ids:" in raw:
        toks = raw.split("case_list_ids:", 1)[1].split()
    elif "," in raw.splitlines()[0]:
        t = pd.read_csv(path)
        toks = t["Patient_ID" if "Patient_ID" in t.columns else t.columns[0]].astype(str).tolist()
    else:
        toks = raw.split()
    return {t.strip()[:12].upper() for t in toks if t.strip().upper().startswith("TCGA-")}


def load_maf(path, definition):
    """Read mutation calls. Returns a frame with columns patient, Hugo_Symbol, Variant_Classification[, HGVSp_Short]."""
    need = {"Tumor_Sample_Barcode", "Hugo_Symbol", "Variant_Classification"}
    if definition == "kras_hotspot":
        need.add("HGVSp_Short")
    maf = pd.read_csv(path, sep="\t", comment="#", low_memory=False,
                      usecols=lambda c: c in need | {"HGVSp_Short"})
    missing = need - set(maf.columns)
    if missing:
        raise ValueError(f"{path}: missing MAF columns {sorted(missing)} (found {sorted(maf.columns)})")
    maf["patient"] = maf["Tumor_Sample_Barcode"].astype(str).str[:12].str.upper()
    if not maf["Variant_Classification"].isin(NONSILENT).any():
        raise ValueError("No Variant_Classification value of the file is recognised as non-silent "
                         f"(saw {sorted(maf['Variant_Classification'].astype(str).unique())[:12]}). Check the file format.")
    panel = maf[maf["Hugo_Symbol"].isin(GENES)]
    print("[labels] MAF variant classes in the five genes:",
          panel["Variant_Classification"].value_counts().to_dict())
    return maf


def _qualifies(maf, gene, definition):
    m = maf[(maf["Hugo_Symbol"] == gene) & maf["Variant_Classification"].isin(NONSILENT)]
    if definition == "kras_hotspot" and gene == "KRAS":
        m = m[m["HGVSp_Short"].astype(str).str.match(KRAS_HOTSPOT_RE)]
    return set(m["patient"])


def _require_file(path, key):
    if not path or not Path(path).exists():
        raise FileNotFoundError(
            f"{key}={path!r} not found. Labels are built only from test data: give the mutation calls (maf_path) AND "
            f"the list of sequenced patients (sequenced_ids_path). See README.md, section 'Labels'.")


def _labels_from_maf(cfg):
    _require_file(cfg.maf_path, "maf_path")
    _require_file(cfg.sequenced_ids_path, "sequenced_ids_path")
    seq = read_ids(cfg.sequenced_ids_path)
    if not seq:
        raise ValueError(f"No TCGA patient IDs found in {cfg.sequenced_ids_path}")
    maf = load_maf(cfg.maf_path, cfg.mutation_definition)
    table = pd.read_csv(cfg.csv_path) if cfg.csv_path and Path(cfg.csv_path).exists() else None
    if cfg.cohort == "sequenced":          # every sequenced patient; those without a panel mutation are real all-0 rows
        ids = sorted(seq)
        df = pd.DataFrame({"Patient_ID": ids, "Text_Report": ids})
    elif cfg.cohort == "table":
        if table is None:
            raise FileNotFoundError(f"cohort='table' needs csv_path ({cfg.csv_path!r})")
        df = table[["Patient_ID", "Text_Report"]].copy()
    else:
        raise ValueError("cohort must be 'sequenced' or 'table'")
    pid = df["Patient_ID"].astype(str).str.strip().str.upper()
    for g in GENES:
        pos = _qualifies(maf, g, cfg.mutation_definition)
        df[g] = [1.0 if p in pos else (0.0 if p in seq else np.nan) for p in pid]
    # TMB = non-silent mutations in NON-panel genes only, so a gene's own mutations never enter its TMB baseline
    ns = maf[maf["Variant_Classification"].isin(NONSILENT) & ~maf["Hugo_Symbol"].isin(GENES)].groupby("patient").size()
    df["TMB"] = [float(ns.get(p, 0)) if p in seq else np.nan for p in pid]
    df["site"] = df["Patient_ID"].map(site_of)
    print(f"[labels] source=MAF, definition={cfg.mutation_definition}, cohort={cfg.cohort}, "
          f"sequenced patients={len(seq)}, patients in cohort={len(df)}")
    if table is not None:
        _cross_check_table(df, table)
    return df


def _cross_check_table(df, table):
    """Compare the team's table with the MAF-derived labels (reveals which definition of 'mutated' the table used)."""
    merged = df.merge(table[["Patient_ID", "Mut_Genes"]], on="Patient_ID", how="inner")
    if merged.empty:
        print("[check] no patient of the table is in the cohort")
        return
    parsed = [parse_mut_genes(c)[0] for c in merged["Mut_Genes"]]
    print(f"[check] table vs MAF on {len(merged)} shared patients (table lists mutated genes only):")
    for g in GENES:
        t = np.array([g in p for p in parsed])
        m = merged[g].values
        a = int(((t) & (m == 0)).sum())     # table says mutated, MAF says not
        b = int(((~t) & (m == 1)).sum())    # MAF says mutated, table does not list it
        print(f"        {g:5s} table=1/MAF=0: {a:3d}   table=0/MAF=1: {b:3d}")


def _labels_from_table(cfg):
    df = pd.read_csv(cfg.csv_path)
    if "Tested_Genes" not in df.columns:
        raise ValueError("Mut_Genes lists only mutated genes, so it cannot show which genes were tested. "
                         "Give maf_path + sequenced_ids_path, or a Tested_Genes column. "
                         "Unlisted genes are never set to 0.")
    df["site"] = df["Patient_ID"].map(site_of)
    parsed = [parse_mut_genes(c) for c in df["Mut_Genes"]]
    other = sorted({t for _, o in parsed for t in o})
    print(f"[labels] source=table+Tested_Genes. distinct non-panel tokens in Mut_Genes: {other or 'none'}")
    for g in GENES:
        col = []
        for (mut, _), tc in zip(parsed, df["Tested_Genes"]):
            tested = {x.strip().upper() for x in str(tc).split(";")} if isinstance(tc, str) else set()
            col.append(1.0 if g in mut else (0.0 if g in tested else np.nan))
        df[g] = col
    df["TMB"] = np.nan
    return df


def load_labels(cfg):
    """Patient table with one float column per gene (1 / 0 / NaN), 'site' and 'TMB'.
    1 = qualifying mutation; 0 = tested/sequenced and no qualifying mutation; NaN = unknown. There is no mode that
    turns 'not listed' into 0 without test information."""
    df = _labels_from_maf(cfg) if cfg.maf_path else _labels_from_table(cfg)
    if cfg.tmb_path:
        t = pd.read_csv(cfg.tmb_path)
        print("[warn] tmb_path is user-supplied: make sure it does not count the five panel genes.")
        df["TMB"] = df["Patient_ID"].map(dict(zip(t["Patient_ID"].astype(str), t["TMB"])))
    return df


def label_summary(df):
    """Known positives / negatives / unknown per gene (open problem 5)."""
    rows = []
    for g in GENES:
        y = df[g].values
        rows.append({"gene": g, "n_pos": int(np.nansum(y == 1)), "n_neg": int(np.nansum(y == 0)),
                     "n_unknown": int(np.isnan(y).sum())})
    return pd.DataFrame(rows)


def cohort_summary(df):
    """Cohort composition. A cohort with no all-negative patient is selected on the outcome."""
    known_all = (~df[GENES].isna()).all(axis=1)
    return {"n_patients": int(len(df)),
            "n_all_negative": int((known_all & (df[GENES].sum(axis=1) == 0)).sum()),
            "n_with_panel_mutation": int((df[GENES].sum(axis=1) > 0).sum())}


# ----------------------------- text ----------------------------- #
def attach_text_from_table(df, path, text_col="text", key_col="patient_filename"):
    """Join report text onto the label table by file name (case-insensitive, '.pdf' ignored), falling back to
    patient ID. Patients with no text are dropped and listed."""
    path = str(path)
    t = pd.read_excel(path) if path.lower().endswith((".xls", ".xlsx")) else pd.read_csv(path)
    norm = lambda s: s.astype(str).str.strip().str.lower().str.replace(r"\.pdf$", "", regex=True)
    t = t.assign(_len=t[text_col].astype(str).str.len()).sort_values("_len")     # longest report wins on duplicates
    t["_key"] = norm(t[key_col])
    t["_pid"] = t["_key"].str.split(".").str[0]
    by_key, by_pid = dict(zip(t["_key"], t[text_col])), dict(zip(t["_pid"], t[text_col]))
    keys, pids = norm(df["Text_Report"]), df["Patient_ID"].astype(str).str.strip().str.lower()
    texts = []
    for k, p in zip(keys, pids):
        x = by_key.get(k, by_pid.get(p))
        texts.append(x if isinstance(x, str) else None)
    df = df.copy()
    df["Text_Report"] = texts
    missing = df[df["Text_Report"].isna()]
    if len(missing):
        ids = missing["Patient_ID"].tolist()
        print(f"[warn] no report text for {len(missing)} patients, dropping: {ids[:10]}{' ...' if len(ids) > 10 else ''}")
    return df.dropna(subset=["Text_Report"]).reset_index(drop=True)


# ----------------------------- splits ----------------------------- #
def _strat_matrix(Y):
    """Stratification matrix for 3-state labels: known-positive columns plus unknown indicators (non-constant only)."""
    S = np.hstack([(Y == 1), np.isnan(Y)]).astype(int)
    return S[:, S.std(0) > 0] if (S.std(0) > 0).any() else np.zeros((len(Y), 1), dtype=int)


def make_splits(Y, groups, n_folds, seed, scheme="multilabel", n_repeats=1):
    """List of (train_idx, test_idx) for patient-level CV, repeated n_repeats times with new shuffles.
    scheme='site_grouped': every site is entirely in train or entirely in test (Issue 6)."""
    n, out = len(Y), []
    for r in range(n_repeats):
        s = seed + 1000 * r
        if scheme == "site_grouped":
            strat = np.nansum(Y == 1, axis=1).astype(int)
            cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=s)
            it = cv.split(np.zeros(n), strat, groups=np.asarray(groups))
        else:
            it = MultilabelStratifiedKFold(n_splits=n_folds, shuffle=True, random_state=s).split(
                np.zeros(n), _strat_matrix(Y))
        out += [(tr, te) for tr, te in it]
    return out


def make_gene_splits(y, groups, n_folds, seed, scheme="multilabel", n_repeats=1):
    """Splits for ONE gene over patients with a known label (indices into the 'known' subset)."""
    out = []
    for r in range(n_repeats):
        s = seed + 1000 * r
        if scheme == "site_grouped":
            cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=s)
            it = cv.split(np.zeros(len(y)), y, groups=np.asarray(groups))
        else:
            it = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=s).split(np.zeros(len(y)), y)
        out += [(tr, te) for tr, te in it]
    return out
