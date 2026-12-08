"""Step 9: oral-to-gut bacterial source tracking and exact-sequence sharing.

Gut and oral 16S reads were denoised in one DADA2 run, so a shared ASV is an identical V4 sequence.
Per participant (paired gut and oral samples):
  feast_oral       FEAST estimate of the own oral contribution to the gut sample (R/feast.R)
  feast_null       mean FEAST estimate with 10 randomly chosen other participants' oral samples
  share_own        fraction of gut reads from ASVs detected in the participant's own oral sample
  share_other_mean mean of the same fraction using each other participant's oral sample
  share_any        fraction of gut reads from ASVs detected in any oral sample
  n_shared_asv     number of gut ASVs detected in the participant's own oral sample
Tests: Wilcoxon signed-rank (own vs unpaired null); Spearman with UPF %; OLS per 10 pp adjusted
for age and sex; Mann-Whitney high vs low.

Outputs: results/S20_source_tracking.csv, results/S20_source_tracking_tests.csv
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
from upf.config import REPO, load_config, out, processed  # noqa: E402
from upf.data import analytic, read_participants  # noqa: E402
from upf.stats import correlate, ols_hc3, two_group_test  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
d0 = analytic(read_participants(cfg), "primary")
gut = pd.read_csv(processed(cfg, "gut16S_counts.csv"), index_col=0)
oral = pd.read_csv(processed(cfg, "oral16S_counts.csv"), index_col=0)
ids = gut.index.intersection(oral.index).intersection(d0.index)
gut, oral = gut.loc[ids], oral.loc[ids]
gra = gut.div(gut.sum(axis=1), axis=0)
opres = oral > 0
any_oral = opres.any(axis=0)

rows = []
for i in ids:
    g = gra.loc[i]
    own = opres.loc[i].reindex(g.index, fill_value=False)
    others = [float(g[opres.loc[j].reindex(g.index, fill_value=False)].sum()) for j in ids if j != i]
    rows.append(dict(id=i, share_own=float(g[own].sum()), share_other_mean=float(np.mean(others)),
                     share_any=float(g[any_oral.reindex(g.index, fill_value=False)].sum()),
                     n_shared_asv=int(((gut.loc[i] > 0) & own).sum())))
st = pd.DataFrame(rows).set_index("id")

fe = cfg["feast"]
have_feast = shutil.which("Rscript") and subprocess.run(
    ["Rscript", "-e", "q(status = as.integer(!requireNamespace('FEAST', quietly = TRUE)))"]).returncode == 0
if have_feast:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        gut.to_csv(td / "gut.csv")
        oral.to_csv(td / "oral.csv")
        subprocess.run(["Rscript", "--vanilla", str(REPO / "R" / "feast.R"), td / "gut.csv", td / "oral.csv",
                        td / "feast.csv", str(fe["em_iterations"]), str(fe["coverage"]), str(fe["null_runs"]),
                        str(cfg["seed"])], check=True)
        st = st.join(pd.read_csv(td / "feast.csv").set_index("id"))
else:
    print("FEAST not installed (R/install_packages.R); writing sequence-sharing results only")

cols = ["upf", "age", "female", "HL", "upf10"]
runs = [c for c in [cfg["columns"].get("run_gut16S"), cfg["columns"].get("run_oral16S")] if c in d0]
st = d0.loc[ids, cols + runs].join(st)
st.to_csv(out(cfg, "S20_source_tracking.csv"))

tests = []
for own_c, null_c in [("feast_oral", "feast_null"), ("share_own", "share_other_mean")]:
    if own_c not in st:
        continue
    w = stats.wilcoxon(st[own_c], st[null_c])
    tests.append(dict(measure=own_c, test="Wilcoxon signed-rank vs unpaired null", n=len(st),
                      stat=w.statistic, p=w.pvalue, median_own=st[own_c].median(), median_null=st[null_c].median()))
for m in ["feast_oral", "share_own", "share_any", "n_shared_asv"]:
    if m not in st:
        continue
    c = correlate(st["upf"], st[m], method="Spearman")
    tests.append(dict(measure=m, test="Spearman with UPF%", n=c["n"], stat=c["r"], lo=c["lo"], hi=c["hi"], p=c["p"]))
    o = ols_hc3(st, m, ["upf10", "age", "female"], "upf10")
    tests.append(dict(measure=m, test="OLS per 10 pp | age, sex", n=o["n"], stat=o["b"], lo=o["lo"], hi=o["hi"], p=o["p"]))
    h = two_group_test(st[m], st["HL"], ["High", "Low"])
    tests.append(dict(measure=m, test=f"High vs Low ({h.get('test')})", n=len(st), stat=h.get("stat"), p=h["p"]))
pd.DataFrame(tests).to_csv(out(cfg, "S20_source_tracking_tests.csv"), index=False)
print("source tracking complete")
