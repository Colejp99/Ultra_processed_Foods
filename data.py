"""Participant data: loading, missing-value recoding, derived variables and analytic samples."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import processed


def schofield_bmr_kcal(weight_kg, female) -> np.ndarray:
    """Schofield (1985) weight-only equations for adults aged 18-30 years (kcal/day)."""
    w = np.asarray(weight_kg, dtype=float)
    f = np.asarray(female, dtype=float)
    return np.where(f == 1, 14.818 * w + 486.6, 15.057 * w + 692.2)


def load_participants(cfg: dict) -> pd.DataFrame:
    """Read metadata for all completers, recode the missing code and derive analysis variables.

    Adds: upf10 (UPF % / 10), Q (Q1-Q4 by fixed cut-points), HL (Low/High at 50%),
    flags implausible_energy (Banna 2017), bmi_gt40, goldberg_plausible, and the four
    analytic-sample indicators: s_primary (n = 48), s_all (n = 51), s_goldberg, s_no_bmi40.
    Display-name columns for every variable family are added for convenience.
    """
    c = cfg["columns"]
    df = pd.read_csv(cfg["paths"]["metadata"])
    df = df.replace(cfg["missing_code"], np.nan).replace(str(cfg["missing_code"]), np.nan)
    df = df.set_index(c["id"])
    df.index.name = "id"

    df["upf"] = df[c["upf_pct"]].astype(float)
    df["upf10"] = df["upf"] / 10
    df["age"] = df[c["age"]].astype(float)
    df["female"] = df[c["female"]].astype(float)
    df["energy"] = df[c["energy"]].astype(float)
    df["BMI"] = df[c["bmi"]].astype(float)

    q1, q2, q3 = cfg["quartile_cutpoints"]
    df["Q"] = pd.cut(df["upf"], [-np.inf, q1, q2, q3, np.inf], right=False,
                     labels=["Q1", "Q2", "Q3", "Q4"]).astype("object")
    df["HL"] = np.where(df["upf"] >= cfg["high_low_cut"], "High", "Low")
    df.loc[df["upf"].isna(), "HL"] = np.nan

    lo_f, hi_f = cfg["implausible_energy"]["female"]
    lo_m, hi_m = cfg["implausible_energy"]["male"]
    e = df["energy"]
    implaus = np.where(df["female"] == 1, (e < lo_f) | (e > hi_f), (e < lo_m) | (e > hi_m))
    incomplete = df[c["complete_diet"]].fillna(0).astype(float) != 1 if c.get("complete_diet") in df else False
    df["implausible_energy"] = implaus | incomplete | e.isna()
    df["bmi_gt40"] = df["BMI"] > cfg["bmi_flag"]

    bmr = schofield_bmr_kcal(df[c["weight"]], df["female"])
    df["EI_BMR"] = df["energy"] / bmr
    g = cfg["goldberg"]
    df["goldberg_plausible"] = df["EI_BMR"].between(g["lower"], g["upper"])

    df["s_all"] = True
    df["s_primary"] = ~df["implausible_energy"]
    df["s_goldberg"] = df["goldberg_plausible"]
    df["s_no_bmi40"] = df["s_primary"] & ~df["bmi_gt40"]

    disp = {}
    for fam in ["diet", "body_composition", "cardiometabolic", "behavior"]:
        for name, raw in cfg[fam].items():
            if raw in df:
                disp[name] = pd.to_numeric(df[raw], errors="coerce")
    disp["UPF%"] = df["upf"]
    disp["Age"] = df["age"]
    df = df.drop(columns=[c for c in disp if c in df.columns])
    return pd.concat([df, pd.DataFrame(disp, index=df.index)], axis=1)


SAMPLES = {"primary": "s_primary", "all51": "s_all", "goldberg": "s_goldberg", "no_bmi40": "s_no_bmi40"}


def analytic(df: pd.DataFrame, sample: str = "primary") -> pd.DataFrame:
    return df.loc[df[SAMPLES[sample]]].copy()


def save_participants(cfg: dict, df: pd.DataFrame) -> None:
    df.to_csv(processed(cfg, "participants.csv"))


def read_participants(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(processed(cfg, "participants.csv"), index_col=0)


def group_column(df: pd.DataFrame, ids, cfg: dict) -> str:
    """Prespecified rule: use quartiles unless any quartile has < min_quartile_n participants."""
    counts = df.loc[df.index.intersection(ids), "Q"].value_counts()
    small = any(counts.get(q, 0) < cfg["min_quartile_n"] for q in ["Q1", "Q2", "Q3", "Q4"])
    return "HL" if small else "Q"
