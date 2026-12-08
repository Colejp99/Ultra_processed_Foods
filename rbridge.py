"""Thin bridge to the R scripts in R/ (data exchanged as CSV/JSON through Rscript)."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from .config import REPO

R_DIR = REPO / "R"


def _rscript(script: str, *args: str) -> None:
    cmd = ["Rscript", "--vanilla", str(R_DIR / script), *map(str, args)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{script} failed:\n{res.stdout}\n{res.stderr}")


def run_r_fisher(table: pd.DataFrame) -> float:
    with tempfile.TemporaryDirectory() as td:
        f_in, f_out = Path(td) / "tab.csv", Path(td) / "p.txt"
        table.to_csv(f_in)
        _rscript("fisher_exact.R", f_in, f_out)
        return float(f_out.read_text().strip())


def run_permanova(models: list[dict], dist: pd.DataFrame, meta: pd.DataFrame,
                  permutations: int, seed: int) -> pd.DataFrame:
    """Run a list of adonis2 models on one distance matrix.

    Each model: {"name": str, "formula": "~ age + female + upf10", "by": "margin"|"terms",
                 "subset": list of ids or None}
    Returns one row per term with df, SumOfSqs, R2, F and P.
    """
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dist.to_csv(td / "dist.csv")
        meta.to_csv(td / "meta.csv")
        (td / "models.json").write_text(json.dumps(models))
        _rscript("permanova.R", td / "dist.csv", td / "meta.csv", td / "models.json",
                 permutations, seed, td / "out.csv")
        return pd.read_csv(td / "out.csv")


def run_dispersion_pairwise(dist: pd.DataFrame, meta: pd.DataFrame, group: str,
                            permutations: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dist.to_csv(td / "dist.csv")
        meta.to_csv(td / "meta.csv")
        _rscript("dispersion_pairwise.R", td / "dist.csv", td / "meta.csv", group,
                 permutations, seed, td / "disp.csv", td / "pairs.csv")
        return pd.read_csv(td / "disp.csv"), pd.read_csv(td / "pairs.csv")


def robust_aitchison(counts: pd.DataFrame) -> pd.DataFrame:
    """vegan::vegdist(method = "robust.aitchison") on a samples x features count table."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        counts.to_csv(td / "counts.csv")
        _rscript("robust_aitchison.R", td / "counts.csv", td / "dist.csv")
        return pd.read_csv(td / "dist.csv", index_col=0)


def mantel_protest(d1: pd.DataFrame, d2: pd.DataFrame, permutations: int, seed: int) -> dict:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        d1.to_csv(td / "d1.csv")
        d2.to_csv(td / "d2.csv")
        _rscript("mantel_protest.R", td / "d1.csv", td / "d2.csv", permutations, seed, td / "out.csv")
        return pd.read_csv(td / "out.csv").iloc[0].to_dict()
