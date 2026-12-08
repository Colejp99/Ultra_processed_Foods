"""Step 13: collect every results/*.csv into one workbook (results/UPF_Results_reproduced.xlsx).

One sheet per CSV (sheet names truncated to 31 characters), preceded by a README sheet that lists
the run date, seed, analytic-sample sizes and the package versions used.
"""
import datetime
import importlib.metadata as md
import platform
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf.config import load_config, out  # noqa: E402
from upf.data import SAMPLES, read_participants  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
part = read_participants(cfg)
res_dir = Path(cfg["paths"]["results"])

vers = []
for p in ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "scikit-bio", "scikit-posthocs"]:
    try:
        vers.append(f"{p} {md.version(p)}")
    except md.PackageNotFoundError:
        pass
try:
    rv = subprocess.run(["Rscript", "-e", "cat(R.version.string, '; vegan', as.character(packageVersion('vegan')))"],
                        capture_output=True, text=True).stdout
except FileNotFoundError:
    rv = "R not found"
readme = [f"Generated {datetime.date.today().isoformat()} by upf-multiomics (seed {cfg['seed']})",
          "Analytic samples: " + ", ".join(f"{k} n = {int(part[v].sum())}" for k, v in SAMPLES.items()),
          f"Python {platform.python_version()}; " + "; ".join(vers), rv,
          "q = Benjamini-Hochberg FDR within the family named in each script docstring."]

with pd.ExcelWriter(out(cfg, "UPF_Results_reproduced.xlsx")) as xw:
    pd.DataFrame({"note": readme}).to_excel(xw, sheet_name="README", index=False)
    for f in sorted(res_dir.glob("*.csv")):
        pd.read_csv(f).to_excel(xw, sheet_name=f.stem[:31], index=False)
print(f"wrote {out(cfg, 'UPF_Results_reproduced.xlsx')}")
