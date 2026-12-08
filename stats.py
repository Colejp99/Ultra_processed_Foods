"""Statistical helpers used throughout the analysis.

Conventions (Methods, "Statistical analysis"):
* Correlations: Pearson r if both variables pass Shapiro-Wilk (P > 0.05), else Spearman rho.
  95% CI by Fisher z; the standard error for rho uses the Bonett-Wright approximation.
* Quartile comparisons: one-way ANOVA (Tukey) if residuals pass Shapiro-Wilk and Levene's test
  P >= 0.05; Welch ANOVA (Games-Howell) if residuals are normal but variances unequal;
  otherwise Kruskal-Wallis (Holm-adjusted Dunn's tests).
* Two groups: Student's or Welch's t-test, else Mann-Whitney U.
* Regression: OLS with HC3 robust standard errors; UPF intake per 10 percentage points.
* Multiplicity: Benjamini-Hochberg within prespecified families.
All tests are two-sided unless noted.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import scikit_posthocs as sp
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

ALPHA_NORMAL = 0.05


# ----------------------------------------------------------------------------- utilities
def bh(p) -> np.ndarray:
    """Benjamini-Hochberg q values; NaNs are kept and excluded from the family."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.sum():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.sum():
        q[ok] = multipletests(p[ok], method="holm")[1]
    return q


def is_normal(x) -> bool:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 3 or np.ptp(x) == 0:
        return False
    return stats.shapiro(x).pvalue > ALPHA_NORMAL


def zscore(x):
    x = pd.Series(x, dtype=float)
    return (x - x.mean()) / x.std(ddof=1)


# ----------------------------------------------------------------------------- correlation
def correlate(x, y, method: str = "auto") -> dict:
    """Pearson or Spearman correlation with 95% CI (complete pairs)."""
    df = pd.DataFrame({"x": x, "y": y}).astype(float).dropna()
    n = len(df)
    if n < 4:
        return dict(method=None, r=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=n)
    if method == "auto":
        method = "Pearson" if (is_normal(df.x) and is_normal(df.y)) else "Spearman"
    if method == "Pearson":
        r, p = stats.pearsonr(df.x, df.y)
        se = 1 / np.sqrt(n - 3)
    else:
        r, p = stats.spearmanr(df.x, df.y)
        se = np.sqrt((1 + r ** 2 / 2) / (n - 3))          # Bonett & Wright (2000)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    lo, hi = np.tanh(z - 1.959964 * se), np.tanh(z + 1.959964 * se)
    return dict(method=method, r=float(r), lo=float(lo), hi=float(hi), p=float(p), n=n)


# ----------------------------------------------------------------------------- regression
def ols_hc3(df: pd.DataFrame, y: str, terms: list[str], focus: str) -> dict:
    """OLS with HC3 standard errors; returns the coefficient for `focus`.

    A covariate identical to the outcome (e.g. BMI adjusted for BMI) is dropped from `terms`.
    """
    terms = [t for t in terms if t != y]
    d = df[[y] + terms].astype(float).dropna()
    if len(d) < len(terms) + 3:
        return dict(b=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=len(d))
    X = sm.add_constant(d[terms], has_constant="add")
    fit = sm.OLS(d[y], X).fit(cov_type="HC3")
    ci = fit.conf_int().loc[focus]
    return dict(b=float(fit.params[focus]), lo=float(ci[0]), hi=float(ci[1]),
                p=float(fit.pvalues[focus]), n=int(len(d)))


# ----------------------------------------------------------------------------- group tests
def _welch_anova(groups):
    k = len(groups)
    n = np.array([len(g) for g in groups], float)
    m = np.array([np.mean(g) for g in groups])
    v = np.array([np.var(g, ddof=1) for g in groups])
    w = n / v
    W = w.sum()
    mw = (w * m).sum() / W
    A = (w * (m - mw) ** 2).sum() / (k - 1)
    L = ((1 - w / W) ** 2 / (n - 1)).sum()
    F = A / (1 + 2 * (k - 2) / (k ** 2 - 1) * L)
    df2 = (k ** 2 - 1) / (3 * L)
    return F, k - 1, df2, stats.f.sf(F, k - 1, df2)


def games_howell(groups: dict) -> pd.DataFrame:
    rows = []
    keys = list(groups)
    k = len(keys)
    for a, b in combinations(keys, 2):
        x, y = np.asarray(groups[a]), np.asarray(groups[b])
        va, vb = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
        t = abs(x.mean() - y.mean()) / np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(x) - 1) + vb ** 2 / (len(y) - 1))
        p = stats.studentized_range.sf(t * np.sqrt(2), k, df)
        rows.append(dict(g1=a, g2=b, p_adj=float(min(p, 1.0))))
    return pd.DataFrame(rows)


def group_test(y, g, order=None) -> dict:
    """Omnibus test across >= 3 groups with the test-selection rule and post hoc contrasts.

    Returns the test name, statistic, degrees of freedom, P, effect size and a post hoc table.
    """
    d = pd.DataFrame({"y": y, "g": g}).dropna()
    d["y"] = d["y"].astype(float)
    order = order or sorted(d.g.unique())
    groups = {k: d.loc[d.g == k, "y"].values for k in order if (d.g == k).sum() > 0}
    keys = list(groups)
    k, N = len(keys), len(d)
    resid = d.y - d.groupby("g").y.transform("mean")
    normal = len(resid) >= 3 and stats.shapiro(resid).pvalue > ALPHA_NORMAL
    lev_p = stats.levene(*groups.values(), center="mean").pvalue
    desc = {f"{kk}_{s}": v for kk, x in groups.items() for s, v in
            dict(n=len(x), mean=np.mean(x), sd=np.std(x, ddof=1), median=np.median(x),
                 q1=np.percentile(x, 25), q3=np.percentile(x, 75)).items()}
    if normal and lev_p >= ALPHA_NORMAL:
        F, p = stats.f_oneway(*groups.values())
        df1, df2 = k - 1, N - k
        ss_b = sum(len(x) * (np.mean(x) - d.y.mean()) ** 2 for x in groups.values())
        es = ss_b / ((d.y - d.y.mean()) ** 2).sum()
        tk = sm.stats.multicomp.pairwise_tukeyhsd(d.y, d.g)
        ph = pd.DataFrame(tk.summary().data[1:], columns=tk.summary().data[0])
        ph = ph.rename(columns={"group1": "g1", "group2": "g2", "p-adj": "p_adj"})[["g1", "g2", "p_adj"]]
        res = dict(test="ANOVA", stat_name="F", stat=F, df1=df1, df2=df2, p=p,
                   es_type="eta2", es=es, posthoc_name="Tukey")
    elif normal:
        F, df1, df2, p = _welch_anova(list(groups.values()))
        ss_b = sum(len(x) * (np.mean(x) - d.y.mean()) ** 2 for x in groups.values())
        es = ss_b / ((d.y - d.y.mean()) ** 2).sum()
        ph = games_howell(groups)
        res = dict(test="Welch ANOVA", stat_name="F", stat=F, df1=df1, df2=df2, p=p,
                   es_type="eta2", es=es, posthoc_name="Games-Howell")
    else:
        H, p = stats.kruskal(*groups.values())
        es = (H - k + 1) / (N - k)                     # eta-squared based on H
        dm = sp.posthoc_dunn(d, val_col="y", group_col="g", p_adjust="holm")
        ph = pd.DataFrame([dict(g1=a, g2=b, p_adj=float(dm.loc[a, b]))
                           for a, b in combinations(keys, 2)])
        res = dict(test="Kruskal-Wallis", stat_name="H", stat=H, df1=k - 1, df2=np.nan, p=p,
                   es_type="eta2_H", es=es, posthoc_name="Dunn-Holm")
    res.update(levene_p=lev_p, n=N, posthoc=ph, **desc)
    return res


def two_group_test(y, g, levels) -> dict:
    """Two-group comparison with the same selection rule; effect = Hedges g or rank-biserial r."""
    d = pd.DataFrame({"y": y, "g": g}).dropna()
    a = d.loc[d.g == levels[0], "y"].astype(float).values
    b = d.loc[d.g == levels[1], "y"].astype(float).values
    if len(a) < 3 or len(b) < 3:
        return dict(test=None, p=np.nan)
    if is_normal(a) and is_normal(b):
        eq = stats.levene(a, b, center="mean").pvalue >= ALPHA_NORMAL
        t = stats.ttest_ind(a, b, equal_var=eq)
        sd_p = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        g_ = (a.mean() - b.mean()) / sd_p * (1 - 3 / (4 * (len(a) + len(b)) - 9))
        return dict(test="Student t" if eq else "Welch t", stat_name="t", stat=float(t.statistic),
                    df=float(t.df), p=float(t.pvalue), es_type="Hedges g", es=float(g_),
                    n1=len(a), n2=len(b))
    u = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic", use_continuity=True)
    U = float(u.statistic)
    r_rb = 1 - 2 * U / (len(a) * len(b))
    return dict(test="Mann-Whitney", stat_name="U", stat=min(U, len(a) * len(b) - U), df=np.nan,
                p=float(u.pvalue), es_type="rank-biserial r", es=float(r_rb), n1=len(a), n2=len(b))


def jonckheere(y, g, order, n_perm: int = 20000, rng=None) -> dict:
    """Jonckheere-Terpstra test for ordered alternatives, two-sided permutation P."""
    rng = rng or np.random.default_rng(0)
    d = pd.DataFrame({"y": y, "g": g}).dropna()
    rank = {k: i for i, k in enumerate(order)}
    gi = d.g.map(rank).values
    yv = d.y.astype(float).values

    def jt(groups_idx):
        s = 0.0
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                xi, xj = yv[groups_idx == i], yv[groups_idx == j]
                diff = xj[None, :] - xi[:, None]
                s += (diff > 0).sum() + 0.5 * (diff == 0).sum()
        return s

    obs = jt(gi)
    null = np.array([jt(rng.permutation(gi)) for _ in range(n_perm)])
    center = null.mean()
    p = (1 + np.sum(np.abs(null - center) >= abs(obs - center) - 1e-12)) / (n_perm + 1)
    return dict(J=obs, p=float(p), n=len(d), n_perm=n_perm)


def fisher_rxc(table: pd.DataFrame) -> float:
    """Fisher-Freeman-Halton exact test via R (fisher.test); see R/fisher_exact.R."""
    from .rbridge import run_r_fisher
    return run_r_fisher(table)


def leave_one_out_p(x, y) -> tuple[float, float]:
    d = pd.DataFrame({"x": x, "y": y}).astype(float).dropna().reset_index(drop=True)
    ps = [correlate(d.x.drop(i), d.y.drop(i))["p"] for i in range(len(d))]
    return float(np.min(ps)), float(np.max(ps))
