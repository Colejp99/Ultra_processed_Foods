"""Step 6: differential abundance (ANCOM-BC2, MaAsLin2, LEfSe) and genus-level summaries.

Features: bacterial genera (16S) and fungal ASVs (ITS) present in >= 10% of samples.
ANCOM-BC2 (R/ancombc2.R): continuous UPF per 10 pp (primary), + BMI, quartile (global + Dunnett
vs Q1), high vs low; per-SD fiber density and added sugars. All adjusted for age and sex.
Robust = q < 0.05 and passing the pseudo-count sensitivity analysis.
MaAsLin2 (R/maaslin2.R): TSS-log and CLR, continuous UPF and per-SD nutrients.
LEfSe 1.1.2 (lefse_format_input.py / lefse_run.py; LDA > 2.0, one-against-all) across quartiles,
with BH q added for its Kruskal-Wallis step.
Genus summaries for Fig. 5a,b: prevalence, mean relative abundance, Spearman rho of CLR abundance.

Nutrient-taxon checks: Spearman of CLR genera with fiber density and added sugars (BH within site and
nutrient; S8_nutrient_taxa) and genera with P < 0.05 in both ANCOM-BC2 and MaAsLin2 CLR (S22).

Outputs: results/da/* (raw tool outputs), results/S8_*.csv, S21_LEfSe.csv, S22_fiber_addsugars.csv,
results/Fig5_tree_{site}.csv
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf import microbiome as mb  # noqa: E402
from upf.config import REPO, load_config, out, processed  # noqa: E402
from upf.data import analytic, read_participants  # noqa: E402
from upf.stats import bh, zscore  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
d0 = analytic(read_participants(cfg), "primary")
prev = cfg["da_prevalence"]
da_dir = out(cfg, "da")
da_dir.mkdir(exist_ok=True)


def r_available(pkgs):
    code = "q(status = as.integer(!all(sapply(c(%s), requireNamespace, quietly = TRUE))))" % \
           ",".join(f'"{p}"' for p in pkgs)
    return shutil.which("Rscript") and subprocess.run(["Rscript", "-e", code]).returncode == 0


meta = d0[["upf10", "upf", "age", "female", "BMI", "Q", "HL"]].copy()
meta["Fiber_z"] = zscore(d0["Fiber"])
meta["AddedSugars_z"] = zscore(d0["Added sugars (%E)"])

have_ancom = r_available(["ANCOMBC", "TreeSummarizedExperiment"])
have_maaslin = r_available(["Maaslin2"])
have_lefse = shutil.which("lefse_run.py") is not None

tree_rows = {}
for site in cfg["sites"]:
    f = processed(cfg, f"{site}_genus_counts.csv") if site.endswith("16S") else processed(cfg, f"{site}_counts.csv")
    counts = pd.read_csv(f, index_col=0)
    ids = counts.index.intersection(meta.index)
    counts = counts.loc[ids]
    keep = (counts > 0).mean(axis=0) >= prev
    feat = counts.loc[:, keep]
    print(f"{site}: {keep.sum()} features at >= {prev:.0%} prevalence (n = {len(ids)})")
    with tempfile.TemporaryDirectory() as td:
        cpath, mpath = Path(td) / "counts.csv", Path(td) / "meta.csv"
        counts.T.to_csv(cpath)                      # ANCOM-BC2 applies its own prevalence cut
        meta.loc[ids].to_csv(mpath)
        if have_ancom:
            subprocess.run(["Rscript", "--vanilla", str(REPO / "R" / "ancombc2.R"), cpath, mpath,
                            str(da_dir / f"ancombc2_{site}"), str(prev), str(cfg["seed"])], check=True)
        if have_maaslin:
            md = da_dir / f"maaslin2_{site}"
            md.mkdir(exist_ok=True)
            subprocess.run(["Rscript", "--vanilla", str(REPO / "R" / "maaslin2.R"), cpath, mpath,
                            str(md), str(prev)], check=True)
    if not (have_ancom and have_maaslin):
        print("  ANCOM-BC2 / MaAsLin2 not installed: run R/install_packages.R, then rerun this step")

    # LEfSe across quartiles (relative abundance), one-against-all, LDA > 2
    ra = mb.relative_abundance(counts) * 1e6
    kw = []
    for g in feat.columns:
        groups = [ra.loc[meta.loc[ids, "Q"] == q, g] for q in ["Q1", "Q2", "Q3", "Q4"]]
        try:
            kw.append(dict(feature=g, kw_p=stats.kruskal(*groups).pvalue))
        except ValueError:
            kw.append(dict(feature=g, kw_p=np.nan))
    kw = pd.DataFrame(kw)
    kw["kw_q"] = bh(kw["kw_p"])
    kw.to_csv(da_dir / f"lefse_kw_{site}.csv", index=False)
    if have_lefse:
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "lefse.txt"
            tab = ra.loc[:, feat.columns].T
            tab.index = [str(i).replace(" ", "_") for i in tab.index]
            header = pd.DataFrame([meta.loc[ids, "Q"].values, list(ids)], index=["class", "subject"], columns=ids)
            pd.concat([header, tab]).to_csv(inp, sep="\t", header=False)
            subprocess.run(["lefse_format_input.py", inp, Path(td) / "in.lefse", "-c", "1", "-s", "-1",
                            "-u", "2", "-o", "1000000"], check=True)
            subprocess.run(["lefse_run.py", Path(td) / "in.lefse", da_dir / f"lefse_{site}.res",
                            "-l", "2.0", "-y", "0"], check=True)

    # genus summaries for the cladograms (bacteria only)
    if site.endswith("16S"):
        clr = mb.clr(mb.prevalence_filter(counts, prev))
        rel = mb.relative_abundance(counts)
        lin = pd.read_csv(processed(cfg, f"{site}_genus_lineage.csv"), index_col=0)
        rows = []
        for g in clr.columns:
            rho, p = stats.spearmanr(clr[g], meta.loc[ids, "upf"])
            rows.append(dict(label=g, prev=(counts[g] > 0).mean(), meanRA=rel[g].mean(), rho=rho, p_rho=p))
        t = pd.DataFrame(rows).set_index("label").join(lin, how="left")
        t["q_rho"] = bh(t["p_rho"])
        anc = da_dir / f"ancombc2_{site}_continuous.csv"
        if anc.exists():
            a = pd.read_csv(anc).set_index("taxon")
            t = t.join(a[["lfc_upf10", "p_upf10", "q_upf10", "passed_ss_upf10"]].rename(
                columns={"lfc_upf10": "lfc", "p_upf10": "p_ancom", "q_upf10": "q_ancom", "passed_ss_upf10": "ss"}))
        t.to_csv(out(cfg, f"Fig5_tree_{site}.csv"))
        tree_rows[site] = t

# ---------------------------------------------------------------- summary of ANCOM-BC2 runs
summ, sig = [], []
for f in sorted(da_dir.glob("ancombc2_*.csv")):
    site = f.stem.split("_")[1]
    run = "_".join(f.stem.split("_")[2:])
    r = pd.read_csv(f)
    for qc in [c for c in r.columns if c.startswith("q_") and not c.endswith("(Intercept)")]:
        term = qc[2:]
        if term in ("age", "female"):
            continue
        ss = f"passed_ss_{term}"
        robust = (r[qc] < 0.05) & (r[ss].astype(bool) if ss in r else True)
        summ.append(dict(site=site, run=run, term=term, n_feat=len(r), n_q05=int((r[qc] < 0.05).sum()),
                         n_robust=int(robust.sum()), min_q=r[qc].min(), n_p05=int((r[f"p_{term}"] < 0.05).sum())))
        hit = r.loc[r[qc] < 0.05]
        for _, h in hit.iterrows():
            sig.append(dict(site=site, run=run, term=term, taxon=h.get("taxon"), lfc=h.get(f"lfc_{term}"),
                            se=h.get(f"se_{term}"), q=h[qc], passed_ss=h.get(ss)))
if summ:
    pd.DataFrame(summ).to_csv(out(cfg, "S8_ancombc2_summary.csv"), index=False)
    pd.DataFrame(sig).to_csv(out(cfg, "S8_ancombc2_significant.csv"), index=False)
mas = list(da_dir.glob("maaslin2_*/*_results.csv"))
if mas:
    pd.concat([pd.read_csv(f).assign(site=f.parent.name.split("_")[1]) for f in mas]).to_csv(
        out(cfg, "S8_maaslin2.csv"), index=False)

# ---------------------------------------------------------------- nutrient-taxon correlations
nut = {"fiber_per1000kcal": d0["Fiber"], "added_sugar_pctE": d0["Added sugars (%E)"]}
rows = []
for site in [s for s in cfg["sites"] if s.endswith("16S")]:
    counts = pd.read_csv(processed(cfg, f"{site}_genus_counts.csv"), index_col=0)
    counts = counts.loc[counts.index.intersection(d0.index)]
    clr = mb.clr(mb.prevalence_filter(counts, cfg["pred_prevalence_bacteria"]))
    for nname, x in nut.items():
        block = []
        for g in clr.columns:
            ok = x.reindex(clr.index).notna()
            rho, p = stats.spearmanr(clr.loc[ok, g], x.reindex(clr.index)[ok])
            block.append(dict(genus=g, rho=rho, p=p))
        block = pd.DataFrame(block)
        block["q"] = bh(block["p"])
        rows.append(block.assign(site=site, nutrient=nname, n_genera=len(block)))
if rows:
    pd.concat(rows).to_csv(out(cfg, "S8_nutrient_taxa.csv"), index=False)

# ---------------------------------------------------------------- ANCOM-BC2 x MaAsLin2 agreement
agree = []
for site in cfg["sites"]:
    for z, label in [("Fiber_z", "Fiber density"), ("AddedSugars_z", "Added sugars")]:
        fa = da_dir / f"ancombc2_{site}_nutrient_{z}.csv"
        fm = da_dir / f"maaslin2_{site}" / f"{z}_CLR_results.csv"
        if not (fa.exists() and fm.exists()):
            continue
        a = pd.read_csv(fa).set_index("taxon")
        m = pd.read_csv(fm).set_index("feature")
        m.index = m.index.str.replace(r"[^A-Za-z0-9]", ".", regex=True)
        a["key"] = a.index.str.replace(r"[^A-Za-z0-9]", ".", regex=True)
        both = a.join(m[["coef", "pval"]], on="key", how="inner")
        both = both[(both[f"p_{z}"] < 0.05) & (both["pval"] < 0.05)]
        for t, r in both.iterrows():
            agree.append(dict(site=site, nutrient=label, taxon=t, lfc=r[f"lfc_{z}"], se=r[f"se_{z}"],
                              q=r[f"q_{z}"], ss=r.get(f"passed_ss_{z}"), beta=r["coef"], p_ma=r["pval"]))
pd.DataFrame(agree, columns=["site", "nutrient", "taxon", "lfc", "se", "q", "ss", "beta", "p_ma"]).to_csv(
    out(cfg, "S22_fiber_addsugars.csv"), index=False)

# ---------------------------------------------------------------- LEfSe hits
hits = []
for site in cfg["sites"]:
    f = da_dir / f"lefse_{site}.res"
    if not f.exists():
        continue
    r = pd.read_csv(f, sep="\t", header=None, names=["feature", "logmax", "class", "lda", "p"])
    r = r[pd.to_numeric(r["lda"], errors="coerce").notna()]
    kw = pd.read_csv(da_dir / f"lefse_kw_{site}.csv")
    kw["key"] = kw["feature"].astype(str).str.replace(" ", "_")
    r = r.merge(kw[["key", "kw_q"]], left_on="feature", right_on="key", how="left").drop(columns="key")
    hits.append(r.rename(columns={"kw_q": "q"}).assign(site=site))
if hits:
    pd.concat(hits).to_csv(out(cfg, "S21_LEfSe.csv"), index=False)
print("differential abundance complete")
