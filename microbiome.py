"""Microbiome data handling: QIIME 2 exports, rarefaction, alpha/beta diversity, CLR."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from skbio import TreeNode
from skbio.diversity import alpha as skalpha
from skbio.diversity import beta_diversity

RANKS = ["d", "p", "c", "o", "f", "g", "s"]
RANK_NAMES = dict(d="Domain", p="Phylum", c="Class", o="Order", f="Family", g="Genus", s="Species")


# ----------------------------------------------------------------------------- loading
def load_table(qdir: Path, site: str) -> pd.DataFrame:
    """Feature table exported with `biom convert --to-tsv`; returned as samples x features."""
    f = Path(qdir) / f"{site}_table.tsv"
    t = pd.read_csv(f, sep="\t", skiprows=1, index_col=0)
    t.index.name = "feature"
    return t.T.astype(float)


def load_taxonomy(qdir: Path, site: str) -> pd.Series | None:
    f = Path(qdir) / f"{site}_taxonomy.tsv"
    if not f.exists():
        return None
    tx = pd.read_csv(f, sep="\t", index_col=0)
    return tx["Taxon"]


def load_tree(qdir: Path, site: str) -> TreeNode | None:
    f = Path(qdir) / f"{site}_rooted_tree.nwk"
    return TreeNode.read(str(f), format="newick", convert_underscores=False) if f.exists() else None


def parse_taxon(s: str) -> dict:
    out = {}
    for part in str(s).split(";"):
        part = part.strip()
        if "__" in part:
            r, name = part.split("__", 1)
            name = name.strip()
            if name and not name.lower().startswith(("uncultured", "unknown", "unidentified")):
                out[r] = name
    return out


def genus_label(s: str) -> str:
    """Genus name, or 'unclassified <lowest assigned rank>' when the genus is not assigned."""
    p = parse_taxon(s)
    if "g" in p:
        return p["g"]
    for r in reversed(RANKS[:5]):
        if r in p:
            return f"unclassified {p[r]}"
    return "unclassified"


def remove_organelles(table: pd.DataFrame, taxonomy: pd.Series) -> pd.DataFrame:
    tx = taxonomy.reindex(table.columns).fillna("")
    bad = tx.str.contains("Chloroplast|Mitochondria", case=False)
    return table.loc[:, ~bad.values]


def aggregate_genus(table: pd.DataFrame, taxonomy: pd.Series) -> pd.DataFrame:
    labels = taxonomy.reindex(table.columns).fillna("").map(genus_label)
    return table.T.groupby(labels.values).sum().T


def genus_lineage(taxonomy: pd.Series) -> pd.DataFrame:
    rows = {}
    for s in taxonomy:
        p = parse_taxon(s)
        rows.setdefault(genus_label(s), {RANK_NAMES[r]: p.get(r, "") for r in "pcof"})
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- rarefaction
def rarefy_once(counts: pd.DataFrame, depth: int, rng: np.random.Generator) -> pd.DataFrame:
    keep = counts.sum(axis=1) >= depth
    c = counts.loc[keep].astype(np.int64)
    out = np.vstack([rng.multivariate_hypergeometric(row, depth) for row in c.values])
    return pd.DataFrame(out, index=c.index, columns=c.columns)


def alpha_rarefied(counts: pd.DataFrame, depth: int, n_iter: int, rng: np.random.Generator,
                   tree: TreeNode | None = None) -> pd.DataFrame:
    """Mean Shannon (bits), Chao1, observed ASVs and Faith's PD over `n_iter` rarefactions."""
    acc = []
    for _ in range(n_iter):
        r = rarefy_once(counts, depth, rng)
        d = pd.DataFrame(index=r.index)
        d["shannon"] = [skalpha.shannon(x, base=2) for x in r.values]
        d["chao1"] = [skalpha.chao1(x) for x in r.values]
        d["observed"] = (r > 0).sum(axis=1)
        if tree is not None:
            tips = {t.name for t in tree.tips()}
            cols = [c for c in r.columns if c in tips]
            d["faith_pd"] = [skalpha.faith_pd(x, taxa=cols, tree=tree) for x in r[cols].values]
        acc.append(d)
    return sum(acc) / len(acc)


def braycurtis_rarefied(counts: pd.DataFrame, depth: int, n_iter: int,
                        rng: np.random.Generator) -> pd.DataFrame:
    acc = None
    for _ in range(n_iter):
        r = rarefy_once(counts, depth, rng)
        dm = beta_diversity("braycurtis", r.values, ids=list(r.index)).to_data_frame()
        acc = dm if acc is None else acc + dm
    return acc / n_iter


# ----------------------------------------------------------------------------- compositional
def multiplicative_replacement(x: np.ndarray, delta: float | None = None) -> np.ndarray:
    """Martin-Fernandez multiplicative zero replacement on closed rows."""
    x = np.asarray(x, dtype=float)
    x = x / x.sum(axis=1, keepdims=True)
    D = x.shape[1]
    delta = (1 / D) ** 2 if delta is None else delta
    z = x == 0
    nz = z.sum(axis=1, keepdims=True)
    return np.where(z, delta, x * (1 - nz * delta))


def clr(table: pd.DataFrame) -> pd.DataFrame:
    x = multiplicative_replacement(table.values)
    lx = np.log(x)
    return pd.DataFrame(lx - lx.mean(axis=1, keepdims=True), index=table.index, columns=table.columns)


def prevalence_filter(table: pd.DataFrame, min_prev: float, other: bool = False) -> pd.DataFrame:
    prev = (table > 0).mean(axis=0)
    keep = table.loc[:, prev >= min_prev]
    if other:
        keep = keep.copy()
        keep["Other"] = table.loc[:, prev < min_prev].sum(axis=1)
    return keep


def relative_abundance(table: pd.DataFrame) -> pd.DataFrame:
    return table.div(table.sum(axis=1), axis=0)
