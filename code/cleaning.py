"""Build the analysis data for the replication and extension of Dube & Kaplan
(2010), "Does Outsourcing Reduce Wages in the Low-Wage Service Occupations?".

Inputs (raw/):
  morgYY.dta           NBER CPS Merged Outgoing Rotation Groups, 1983-2024
  march/cpsmarYY.dct   NBER March CPS dictionaries and data (.zip), 1988-2000
  march_1983_1987/     NBER March CPS data (.zip), 1983-1987, and the 1987 dictionary
  bea/                 BEA benchmark Input-Output Use tables, extracted:
                         1982/82-6DT.DAT, 1987/TBL2-87.DAT, 1992/SICUSE.TXT,
                         1997/NAICSUseDetail.txt, 2002/2002detail.zip,
                         2007_2017/AllTablesIO.zip

Outputs (data/):
  dk2010_panel.parquet    janitors and guards, 1983-2024
  dk2010_matched.parquet  12-month MIS 4 -> MIS 8 pairs, janitor or guard in either year
  row6_sample.parquet     janitors, guards and administrative-support occupations
                          (Census 303-389, supervisors included), 1983-2000
  march_panel.parquet     March CPS janitors and guards, 1983-2000
  io_shares_gov.csv       industry shares of contract-service purchases, 1983-2024
  clerk_panel.parquet     bookkeeping, accounting and auditing clerks, 1983-2024
  clerk_matched.parquet   12-month pairs with a clerk in either year
  family_panel.parquet    janitors and guards with family status and part-time reason

Requires pandas, numpy, pyarrow, openpyxl (BEA 2007-2017 .xlsx) and the `unzip`
command on PATH (e.g. from Git Bash on Windows) for the March CPS archives.

Run from the project root:  python code/cleaning.py [--out DIR]
"""

import argparse
import csv
import io
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, DATA = ROOT / "raw", ROOT / "data"

# ============================================================================
# MORG
# ============================================================================

# (first year, last year, occ var, ind var, janitor occ, guard occ, janitor
#  contractor ind, guard contractor ind, personnel supply ind -- dropped)
VINTAGES = [
    (1983, 1991, "occ80",   "ind80",  453, 426,  722,  741,  731),
    # Detective and protective services moves 741 -> 740 on the 1990 industry basis.
    (1992, 2000, "occ80",   "ind80",  453, 426,  722,  740,  731),
    # The 2000-2002 files carry both bases; the 2000 (NAICS/SOC) basis is used from 2001.
    (2001, 2010, "occ00",   "ind02", 4220, 3920, 7690, 7680, 7580),
    (2011, 2012, "occ2011", "ind02", 4220, 3930, 7690, 7680, 7580),
    (2013, 2019, "occ2012", "ind02", 4220, 3930, 7690, 7680, 7580),
    (2020, 2024, "occ18",   "ind17", 4220, 3930, 7690, 7680, 7580),
]

# CPI-U, U.S. city average, annual averages (BLS CUUR0000SA0, M13).
CPI_U = {
    1983: 99.6,  1984: 103.9, 1985: 107.6, 1986: 109.6, 1987: 113.6,
    1988: 118.3, 1989: 124.0, 1990: 130.7, 1991: 136.2, 1992: 140.3,
    1993: 144.5, 1994: 148.2, 1995: 152.4, 1996: 156.9, 1997: 160.5,
    1998: 163.0, 1999: 166.6, 2000: 172.2, 2001: 177.1, 2002: 179.9,
    2003: 184.0, 2004: 188.9, 2005: 195.3, 2006: 201.6, 2007: 207.3,
    2008: 215.3, 2009: 214.5, 2010: 218.1, 2011: 224.9, 2012: 229.6,
    2013: 233.0, 2014: 236.7, 2015: 237.0, 2016: 240.0, 2017: 245.1,
    2018: 251.1, 2019: 255.7, 2020: 258.8, 2021: 271.0, 2022: 292.7,
    2023: 304.7, 2024: 313.7,
}
CPI_BASE = 1999


def _topcode(year):
    """Weekly-earnings topcode: the observed maximum of earnwke (year-specific from 2023)."""
    if year <= 1988:
        return 999.0
    if year <= 1997:
        return 1923.0
    if year <= 2002:
        return 2884.0
    if year <= 2022:
        return 2884.61
    return {2023: 10792.40, 2024: 11952.53}[year]


# CPS `state` (published through 2014) -> FIPS, from the 1:1 overlap with `stfips` (1989+).
STATE_TO_FIPS = {
    11: 23, 12: 33, 13: 50, 14: 25, 15: 44, 16: 9, 21: 36, 22: 34,
    23: 42, 31: 39, 32: 18, 33: 17, 34: 26, 35: 55, 41: 27, 42: 19,
    43: 29, 44: 38, 45: 46, 46: 31, 47: 20, 51: 10, 52: 24, 53: 11,
    54: 51, 55: 54, 56: 37, 57: 45, 58: 13, 59: 12, 61: 21, 62: 47,
    63: 1, 64: 28, 71: 5, 72: 22, 73: 40, 74: 48, 81: 30, 82: 16,
    83: 56, 84: 8, 85: 35, 86: 4, 87: 49, 88: 32, 91: 53, 92: 41,
    93: 6, 94: 2, 95: 15,
}

# From 2003 `ethnic` is recorded only for Hispanics (blank = not Hispanic).
ETHNIC_REGIME_YEAR = 2003

YEARS = list(range(1983, 2025))
ADMIN_SUPPORT = (303, 389)     # administrative support occupations, 1980/1990 Census codes
# (Table 3 row 6 in replication.py narrows this to the non-supervisory 308-389.)

EDUC_LEVELS = ["none", "primary", "hs_some", "hs_grad", "coll_some", "coll_grad"]


def vintage(year):
    return next(v for v in VINTAGES if v[0] <= year <= v[1])


def _yrs_from_gradeat(gradeat, gradecp):
    """1983-1991: highest grade attended, less one if not completed."""
    ga = pd.to_numeric(gradeat, errors="coerce")
    done = pd.to_numeric(gradecp, errors="coerce").eq(1)
    yrs = pd.Series(np.where(done, ga, ga - 1), index=gradeat.index)
    return yrs.where(ga.notna()).clip(lower=0)


# 1992+ attainment codes 31-46 -> years of completed schooling.
GRADE92_TO_YEARS = {
    31: 0, 32: 2, 33: 5, 34: 7, 35: 9, 36: 10, 37: 11, 38: 11, 39: 12, 40: 13,
    41: 14, 42: 14, 43: 16, 44: 18, 45: 18, 46: 18,
}


def _yrs_from_grade92(grade92):
    return pd.to_numeric(grade92, errors="coerce").map(GRADE92_TO_YEARS)


def educ_bins(yrs, college_split="paper"):
    """Six education categories; "paper" puts 14+ years in college completion
    (the split that reproduces the published Table 2), "standard" 16+."""
    out = pd.Series(np.nan, index=yrs.index, dtype=object)
    out[yrs <= 0] = "none"
    out[(yrs >= 1) & (yrs <= 8)] = "primary"
    out[(yrs >= 9) & (yrs <= 11)] = "hs_some"
    out[yrs == 12] = "hs_grad"
    if college_split == "paper":
        out[yrs == 13] = "coll_some"
        out[yrs >= 14] = "coll_grad"
    else:
        out[(yrs >= 13) & (yrs <= 15)] = "coll_some"
        out[yrs >= 16] = "coll_grad"
    return out.where(yrs.notna())


WANT_COLS = [
    "year", "intmonth", "minsamp", "state", "stfips", "hhid", "hhnum", "lineno",
    "age", "sex", "race", "ethnic", "smsastat", "centcity",
    "uhourse", "paidhre", "earnhre", "earnwke",
    "unionmme", "unioncov", "earnwt", "weight", "eligible",
    "gradeat", "gradecp", "grade92", "class", "class94",
    "I25a", "I25b", "I25c", "I25d", "earnhr", "uearnwk",
]
# Family status variables carried by the clerk and family files.
EXTRA = ["ownchild", "ch05", "marital"]

KEEP_COLS = [
    "year", "intmonth", "ym", "minsamp", "state", "cpsid", "hhid",
    "hhnum", "lineno", "occ", "ind", "occupation", "janitor", "guard",
    "outsourced", "wage_nom", "wage_real", "lnwage", "topcoded", "alloc",
    "hourly", "uhours", "union", "unioncovered", "parttime", "female", "black",
    "latino", "demo_miss", "age", "agesq", "yrsschool", "yrs_attended", "educ",
    "educ_std", "wage_hr_real",
] + ["ed_" + l for l in EDUC_LEVELS] + ["edstd_" + l for l in EDUC_LEVELS] + [
    "msa", "centralcity", "earnwt", "weight", "elig", "wage_salary",
    "private", "in_earn_sample",
]


def read_morg(year):
    """Every raw column the products need from one MORG year, read once.
    Returns the frame and the name of the year's full/part-time status variable."""
    occvar, indvar = vintage(year)[2:4]
    path = RAW / ("morg%02d.dta" % (year % 100))
    with pd.io.stata.StataReader(path) as r:
        avail = set(r.variable_labels())
    ftpt = next(v for v in ("ftpt94", "ftpt89", "ftpt79") if v in avail)
    # occ2011 -> occ2012 in May 2012, mid-file; the codes used here agree, so coalesce.
    fallback = ["occ2012"] if year == 2012 and "occ2012" in avail else []
    cols = ([c for c in WANT_COLS if c in avail] + [occvar, indvar] + fallback
            + [c for c in EXTRA if c in avail] + [ftpt])
    d = pd.read_stata(path, columns=cols, convert_categoricals=False)
    if fallback:
        d[occvar] = d[occvar].fillna(d.pop("occ2012"))
    return d, ftpt


def harmonize(raw, year, jg_only):
    """Vintage-specific codes -> occ/ind and janitor/guard/outsourced flags; one
    state identifier; class of worker; education.  Some column dtypes depend on
    which rows are present, so jg_only=True subsets to janitors and guards first;
    that keeps dk2010_panel's dtypes identical to the published build."""
    _, _, occvar, indvar, jocc, gocc, jind, gind, psind = vintage(year)
    d = raw.rename(columns={occvar: "occ", indvar: "ind"})
    d["janitor"] = d["occ"].eq(jocc)
    d["guard"] = d["occ"].eq(gocc)
    # Janitors and guards placed by temp agencies are dropped, as in the paper (p. 290).
    d = d[~((d["janitor"] | d["guard"]) & d["ind"].eq(psind))]
    if jg_only:
        d = d[d["janitor"] | d["guard"]]
    d = d.copy()
    d["outsourced"] = ((d["janitor"] & d["ind"].eq(jind))
                       | (d["guard"] & d["ind"].eq(gind))).astype(float)
    d["year"] = year

    if "stfips" in d.columns and d["stfips"].notna().any():
        d["state"] = pd.to_numeric(d["stfips"], errors="coerce")
    else:
        d["state"] = pd.to_numeric(d["state"], errors="coerce").map(STATE_TO_FIPS)

    if "class" in d.columns:
        # 1983-93: 1 private, 2-4 government.
        d["wage_salary"] = d["class"].between(1, 4)
        d["private"] = d["class"].eq(1)
    else:
        # 1994+: 1-3 government, 4-5 private.
        d["wage_salary"] = d["class94"].between(1, 5)
        d["private"] = d["class94"].isin([4, 5])

    # The paper's education bins use highest grade attended (fits the published Table 2).
    if "gradeat" in d.columns:
        d["yrsschool"] = _yrs_from_gradeat(d["gradeat"], d["gradecp"])
        d["yrs_attended"] = pd.to_numeric(d["gradeat"], errors="coerce").clip(lower=0)
    else:
        d["yrsschool"] = _yrs_from_grade92(d["grade92"])
        d["yrs_attended"] = d["yrsschool"]

    for c in ["I25a", "I25b", "I25c", "I25d", "unioncov", "minsamp", "earnhr", "uearnwk"]:
        if c not in d.columns:
            d[c] = np.nan
    return d


def derive(d):
    """Analysis variables on a harmonized frame."""
    d = d.copy()
    d["occupation"] = np.where(d["janitor"], "janitor",
                               np.where(d["guard"], "guard", "other"))

    # Hourly wage: earnhre (cents) for hourly-paid workers, else weekly earnings / usual hours.
    paid_hr = d["paidhre"].eq(1)
    earnhre = pd.to_numeric(d["earnhre"], errors="coerce") / 100.0
    earnwke = pd.to_numeric(d["earnwke"], errors="coerce")
    uhourse = pd.to_numeric(d["uhourse"], errors="coerce")
    uh = uhourse.where(uhourse.between(1, 99))

    d["wage_nom"] = pd.Series(
        np.where(paid_hr & earnhre.notna(), earnhre, earnwke / uh), index=d.index)
    d["topcoded"] = earnwke.ge(d["year"].map(_topcode) - 0.01) & ~paid_hr

    # Earnings allocation: 1983-88 I25 = 1; 1989-93 I25 in {4, 6} or edited earnings
    # without unedited ones (the flags under-report); 1994-Aug 1995 unknown;
    # Sep 1995+ I25a/b 30-33, 40-43 or I25c/d = 1.
    I = d[["I25a", "I25b", "I25c", "I25d"]].apply(pd.to_numeric, errors="coerce")
    yr, mo = d["year"], d["intmonth"]
    earnhr = pd.to_numeric(d["earnhr"], errors="coerce")
    uearnwk = pd.to_numeric(d["uearnwk"], errors="coerce")
    unedited_blank = pd.Series(np.where(
        paid_hr,
        earnhre.gt(0) & ~earnhr.gt(0) & ~uearnwk.gt(0),
        earnwke.gt(0) & ~uearnwk.gt(0)), index=d.index)
    alloc = pd.Series(np.nan, index=d.index)
    v1 = yr.le(1988)
    alloc[v1] = I[v1].eq(1).any(axis=1).astype(float)
    v2 = yr.between(1989, 1993)
    alloc[v2] = (I[v2].isin([4, 6]).any(axis=1) | unedited_blank[v2]).astype(float)
    v3 = yr.gt(1995) | (yr.eq(1995) & mo.ge(9))
    ab = I.loc[v3, ["I25a", "I25b"]]
    alloc[v3] = ((((ab >= 30) & (ab <= 33)) | ((ab >= 40) & (ab <= 43))).any(axis=1)
                 | I.loc[v3, ["I25c", "I25d"]].eq(1).any(axis=1)).astype(float)
    d["alloc"] = alloc

    cpi = d["year"].map(CPI_U)
    d["wage_real"] = d["wage_nom"] * (CPI_U[CPI_BASE] / cpi)
    d["lnwage"] = np.log(d["wage_real"].where(d["wage_real"] > 0))
    # Table 2 wage: hourly-paid workers' own rate in 2001 dollars (inferred from fit).
    d["wage_hr_real"] = earnhre.where(paid_hr & earnhre.gt(0)) * (CPI_U[2001] / cpi)

    d["union"] = d["unionmme"].eq(1).astype(float).where(d["unionmme"].notna())
    covered = d["unionmme"].eq(1) | d["unioncov"].eq(1)
    d["unioncovered"] = covered.astype(float).where(
        d["unionmme"].notna() | d["unioncov"].notna())
    d["parttime"] = (uh < 30).astype(float).where(uh.notna())
    # Covariates keep missing source values missing, so regressions drop them.
    d["female"] = d["sex"].eq(2).astype(float).where(d["sex"].notna())
    d["black"] = d["race"].eq(2).astype(float).where(d["race"].notna())
    d["latino"] = np.where(
        d["year"] < ETHNIC_REGIME_YEAR,
        d["ethnic"].between(1, 7),
        d["ethnic"].notna(),
    ).astype(float)
    # Before 2003 only ethnic codes 1-8 are informative.
    d.loc[d["year"].lt(ETHNIC_REGIME_YEAR) & ~d["ethnic"].between(1, 8),
          "latino"] = np.nan
    # Missing match demographics, so a pair is never validated by NaN == NaN.
    d["demo_miss"] = (d["sex"].isna() | d["race"].isna()
                      | (d["year"].lt(ETHNIC_REGIME_YEAR)
                         & ~d["ethnic"].between(1, 8)))
    d["msa"] = d["smsastat"].eq(1).astype(float).where(d["smsastat"].notna())
    d["centralcity"] = (d["centcity"].eq(1).astype(float)
                        .where(d["centcity"].notna()))
    # Raw age is int8: cast before squaring to avoid wrap-around.
    d["age"] = pd.to_numeric(d["age"], errors="coerce").astype("float64")
    d["agesq"] = d["age"] ** 2
    d["educ"] = educ_bins(d["yrs_attended"], "paper")
    d["educ_std"] = educ_bins(d["yrsschool"], "standard")
    for lab in EDUC_LEVELS:
        d["ed_" + lab] = d["educ"].eq(lab).astype(float).where(d["educ"].notna())
        d["edstd_" + lab] = (d["educ_std"].eq(lab).astype(float)
                             .where(d["educ_std"].notna()))

    d["uhours"] = uh
    d["hourly"] = paid_hr.astype(float)

    d["elig"] = d["eligible"].eq(1)
    d["in_earn_sample"] = (
        d["elig"] & d["wage_salary"] & d["wage_real"].gt(0) & d["age"].ge(16)
    )

    d["cpsid"] = (d["hhid"].astype(str) + "_"
                  + d["hhnum"].astype("Int64").astype(str) + "_"
                  + d["lineno"].astype("Int64").astype(str))
    d["ym"] = d["year"] * 12 + d["intmonth"]
    return d[KEEP_COLS]


# ---- clerk and family files -------------------------------------------------

def clerk_codes(year):
    """(occupation, contractor industry, temp industry) for bookkeeping clerks."""
    return (337, 890, 731) if vintage(year)[2] == "occ80" else (5120, 7280, 7580)


# Part-time reason by full/part-time status variable: usually part-time for economic
# reasons, for other reasons, or full-time.
ECON = {"ftpt79": {2}, "ftpt89": {5}, "ftpt94": {6, 8}}
NONECON = {"ftpt79": {4}, "ftpt89": {4}, "ftpt94": {7, 9}}
FULL = {"ftpt79": {1}, "ftpt89": {2, 3}, "ftpt94": {2, 3, 4, 5}}


def derive_full(d, year):
    """derive() on every record of the year (janitor, guard or other), plus the
    family status of the clerk and family files."""
    ex = d.reindex(columns=EXTRA).copy()
    # Nov 1999-2009: the child recodes are blank (not 0) outside family heads/spouses; set to 0.
    if 1999 <= year <= 2009:
        fill = d["intmonth"].ge(11) if year == 1999 else pd.Series(True, index=d.index)
        for c in ("ch05", "ownchild"):
            ex.loc[fill & ex[c].isna(), c] = 0

    out = derive(d)
    out["child05"] = pd.to_numeric(ex["ch05"], errors="coerce")
    out["ownchild"] = pd.to_numeric(ex["ownchild"], errors="coerce")
    mar = pd.to_numeric(ex["marital"], errors="coerce")
    out["married"] = mar.isin([1, 2]).astype(float).where(mar.notna())
    out["lnwage_nom"] = np.log(out["wage_nom"].where(out["wage_nom"] > 0))
    out["weight"] = pd.to_numeric(d["weight"], errors="coerce")
    return out


def pt_reason(raw, v, index):
    """Full/part-time status and part-time reason for the rows in `index`."""
    ft = pd.to_numeric(raw[v], errors="coerce").loc[index]
    reason = pd.Series(np.nan, index=index, dtype=object)
    reason[ft.isin(FULL[v])] = "ft"
    reason[ft.isin(ECON[v])] = "econ"
    reason[ft.isin(NONECON[v])] = "nonecon"
    return ft, reason


# ---- 12-month matching (MIS 4 in year t -> MIS 8 in year t+1) ---------------

MATCH_KEY = ["hhid", "hhnum", "lineno", "intmonth", "state"]

# Columns kept on each side of a dk2010_matched pair.
SIDE_VARS = [
    "year", "ym", "state", "occ", "ind", "occupation", "janitor", "guard",
    "outsourced", "wage_real", "lnwage", "union", "parttime", "uhours", "hourly",
    "alloc", "female", "black", "latino", "demo_miss", "age", "agesq",
    "yrsschool", "educ", "msa", "centralcity", "earnwt", "in_earn_sample", "private",
] + ["ed_" + l for l in EDUC_LEVELS]

# Columns kept on each side of a clerk_matched pair; also family_panel's columns.
SIDE = ["year", "ym", "state", "occ", "ind", "occupation", "outsourced",
        "wage_nom", "lnwage_nom", "lnwage", "union", "parttime", "uhours", "hourly",
        "alloc", "female", "black", "latino", "demo_miss", "age", "agesq", "yrsschool",
        "educ", "msa", "centralcity", "earnwt", "in_earn_sample", "private",
        "wage_salary", "child05", "ownchild", "married"] + ["ed_" + l for l in EDUC_LEVELS]


def match_side(d, minsamp, cols):
    """Records in rotation `minsamp` with a complete key that is unique in the year."""
    d = d[d["minsamp"] == minsamp].dropna(subset=MATCH_KEY).copy()
    for c in ("hhnum", "lineno", "intmonth", "state"):
        d[c] = d[c].astype("int64")
    return d[~d.duplicated(MATCH_KEY, keep=False)][MATCH_KEY + [c for c in cols if c not in MATCH_KEY]]


def link(a, b):
    """Merge two sides and keep links that agree on sex, race, Hispanic origin
    (all recorded), age (+0 to 1) and years of schooling (+-1)."""
    m = a.merge(b, on=MATCH_KEY, suffixes=("_0", "_1"))
    ok = (
        (m["female_0"] == m["female_1"])
        & (m["black_0"] == m["black_1"])
        & (m["latino_0"] == m["latino_1"])
        & ~m["demo_miss_0"].fillna(True).astype(bool)
        & ~m["demo_miss_1"].fillna(True).astype(bool)
        & (m["age_1"] - m["age_0"]).between(0, 1)
    )
    ed = m["yrsschool_1"] - m["yrsschool_0"]
    ok &= ed.isna() | ed.between(-1, 1)
    return m[ok]


def build_morg(out):
    panel, pairs, row6, clerks, cpairs, family = [], [], [], [], [], []
    prev, prev_c = None, None
    fam_cols = list(dict.fromkeys(MATCH_KEY + ["minsamp"] + SIDE))
    for y in YEARS:
        print("MORG %d" % y, flush=True)
        raw, v = read_morg(y)
        panel.append(derive(harmonize(raw, y, jg_only=True)))

        full = harmonize(raw, y, jg_only=False)
        if y <= 2000:
            # Table 3 row 6 controls: administrative support occupations, kept in any industry.
            keep = full["janitor"] | full["guard"] | full["occ"].between(*ADMIN_SUPPORT)
            row6.append(derive(full[keep]))

        s8 = match_side(derive(full[full["minsamp"] == 8]), 8, SIDE_VARS)
        if prev is not None:
            m = link(prev, s8)
            pairs.append(m[m["janitor_0"] | m["guard_0"] | m["janitor_1"] | m["guard_1"]])
        prev = match_side(derive(full[full["minsamp"] == 4]), 4, SIDE_VARS)

        d = derive_full(full, y)
        ft, reason = pt_reason(raw, v, d.index)
        jg = d["occupation"].isin(["janitor", "guard"])
        f = d.loc[jg, [c for c in fam_cols if c in d.columns]].copy()
        f["ftpt_var"], f["ftpt"], f["pt_reason"] = v, ft[jg], reason[jg]
        family.append(f)

        # Clerks: temps dropped as for janitors; outsourced = accounting services industry.
        occ_c, ind_c, temp = clerk_codes(y)
        is_c = pd.to_numeric(d["occ"], errors="coerce").eq(occ_c)
        ind = pd.to_numeric(d["ind"], errors="coerce")
        keep = ~(is_c & ind.eq(temp))
        d, is_c, ind = d[keep].copy(), is_c[keep], ind[keep]
        d.loc[is_c, "occupation"] = "clerk"
        d.loc[is_c, "outsourced"] = ind[is_c].eq(ind_c).astype(float)
        d["ftpt_var"], d["ftpt"], d["pt_reason"] = v, ft, reason
        clerks.append(d.loc[d["occupation"].eq("clerk")].copy())
        s8 = match_side(d, 8, SIDE)
        if prev_c is not None:
            m = link(prev_c, s8)
            cpairs.append(m[m["occupation_0"].eq("clerk") | m["occupation_1"].eq("clerk")])
        prev_c = match_side(d, 4, SIDE)

    def write(df, name):
        df.to_parquet(out / name, index=False)
        print("wrote %s" % name, flush=True)

    write(pd.concat(panel, ignore_index=True, sort=False), "dk2010_panel.parquet")
    write(pd.concat(row6, ignore_index=True), "row6_sample.parquet")

    d = pd.concat(pairs, ignore_index=True, sort=False)
    for v in ["lnwage", "outsourced", "union", "parttime", "wage_real", "uhours"]:
        d["d_" + v] = d[v + "_1"] - d[v + "_0"]
    d["both_wages"] = d["in_earn_sample_0"] & d["in_earn_sample_1"]
    for occ in ("janitor", "guard"):
        d["both_" + occ] = d[occ + "_0"] & d[occ + "_1"]
        d["either_" + occ] = d[occ + "_0"] | d[occ + "_1"]
    d["switcher"] = d["d_outsourced"].ne(0) & d["d_outsourced"].notna()
    d["state_year"] = d["state"].astype(str) + "_" + d["year_1"].astype(str)
    d["ym"] = d["ym_0"]
    write(d, "dk2010_matched.parquet")

    write(pd.concat(clerks, ignore_index=True, sort=False), "clerk_panel.parquet")
    m = pd.concat(cpairs, ignore_index=True, sort=False)
    for v in ["lnwage_nom", "lnwage", "outsourced", "union", "parttime"]:
        m["d_" + v] = m[v + "_1"] - m[v + "_0"]
    m["state_year"] = m["state"].astype(str) + "_" + m["year_1"].astype(str)
    m["ym"] = m["ym_0"]
    write(m, "clerk_matched.parquet")
    write(pd.concat(family, ignore_index=True, sort=False), "family_panel.parquet")


# ============================================================================
# March CPS, 1983-2000 (Table 4)
# ============================================================================

MARCH, MARCH_OLD = RAW / "march", RAW / "march_1983_1987"
MARCH_YEARS = list(range(1983, 2001))
COL = re.compile(r"_column\(\s*(\d+)\s*\)\s+(\S+)\s+(\S+)\s+%(\d+)")
HH = ["h_idnum", "h_mis", "hg_st60", "hmsa_r", "hccc_r"]
PERSON = ["a_lineno", "a_age", "a_sex", "a_hga", "a_hgcomp", "a_race", "a_reorgn",
          "marsupwt", "a_ind", "a_occ", "a_clswkr", "a_unmem", "hrswk", "wkswork",
          "wsal_val", "hiemp", "hipaid", "emcontrb"]
# Some years use 1994-redesign names for the same columns (same start and width).
ALIAS = {"a_lineno": ["pulineno"], "a_age": ["peage"], "a_sex": ["pesex"],
         "a_hga": ["peeduca"], "a_hgcomp": ["a_hgc"], "a_race": ["perace"],
         "a_reorgn": ["prorigin"], "a_ind": ["pei01icd"], "a_occ": ["pei01ocd"],
         "a_unmem": ["peernlab"], "h_mis": ["hrmis"]}
# March 1983-87 use an older layout; the NBER 1987 dictionary fits all five files.
# 1983-87 name for each 1988 name. The code sets were checked against 52,917
# people interviewed in both March 1987 and March 1988.
OLD_NAMES = {"h_idnum": "hhidnum", "h_mis": "mis", "hg_st60": "kststate",
             "hmsa_r": "mstsmsar", "hccc_r": "cccsmsa", "a_lineno": "lineno",
             "a_age": "age", "a_sex": "sex", "a_hga": "highgrad", "a_hgcomp": "gradecom",
             "a_race": "race", "a_reorgn": "ethnicit", "marsupwt": "marsuppw",
             "a_ind": "dindustr", "a_occ": "doccupat", "a_clswkr": "ditem23e",
             "a_unmem": "lumember", "hrswk": "i138", "wkswork": "i34wk",
             "wsal_val": "i51a", "hiemp": "inclingh"}
# inclingh ("included in employer group health plan") is asked only of people who
# worked last year; they are dropped from Table 4 anyway (part-time is missing).
OLD_RECODE = {
    # Spanish origin 10-12, 14-17 -> 1-7, not Spanish 30 -> 8, don't know 39 -> 9,
    # no answer 40 -> 10. Code 13 is unverified and left missing (no janitor or guard has it).
    "a_reorgn": {10: 1, 11: 2, 12: 3, 14: 4, 15: 5, 16: 6, 17: 7, 30: 8, 39: 9, 40: 10},
    # Private 1 -> 1 (it also holds the incorporated self-employed, 1988 code 5),
    # government (all levels) 2 -> 2, self-employed 3 -> 6, unpaid 4 -> 7.
    "a_clswkr": {1: 1, 2: 2, 3: 6, 4: 7, 5: 8},
}


def _pick(sec, names):
    out = {}
    for k in names:
        for n in [k] + ALIAS.get(k, []):
            if n in sec:
                out[k] = sec[n]
                break
    return out


def _layout(dct):
    """{record type: {name: (start0, width)}} from an NBER dictionary."""
    secs, cur = {}, None
    with open(dct, encoding="latin-1") as fh:
        for line in fh:
            m = COL.search(line)
            if not m:
                continue
            start, name, width = int(m.group(1)), m.group(3).lower(), int(m.group(4))
            if start == 1 and name.endswith("record"):
                cur = name[0]                     # h, f, p
                secs[cur] = {}
            if cur:
                secs[cur][name] = (start - 1, width)
    return secs


def _layout_old(dct):
    """{record type: {name: (start0, width)}} from the NBER 1987 dictionary, whose
    household, family and person sections each restart at column 1."""
    secs = []
    with open(dct, encoding="latin-1") as fh:
        for line in fh:
            m = COL.search(line)
            if not m:
                continue
            start, name, width = int(m.group(1)), m.group(3).lower(), int(m.group(4))
            if start == 1:
                secs.append({})
            secs[-1][name] = (start - 1, width)
    return dict(zip("hfp", secs))


def read_march(y):
    """Janitor and guard person records of one March file, with household fields,
    under the 1988 names."""
    if y < 1988:
        return read_march_old(y)
    lay = _layout(MARCH / ("cpsmar%02d.dct" % (y % 100)))
    hh, pp = _pick(lay["h"], HH), _pick(lay["p"], PERSON)
    d = _scan(MARCH / ("cpsmar%02d.zip" % (y % 100)), 0, hh, pp)
    d["year"] = y
    d["has_emcontrb"] = "emcontrb" in pp
    return d


def read_march_old(y):
    """March 1983-87, renamed and recoded to the 1988 names and code sets."""
    lay = _layout_old(MARCH_OLD / "cpsmar87.dct")
    hh = {k: lay["h"][OLD_NAMES[k]] for k in HH}
    pp = {k: lay["p"][OLD_NAMES[k]] for k in PERSON if k in OLD_NAMES}
    d = _scan(MARCH_OLD / ("cpsmar%02d.zip" % (y % 100)), 330, hh, pp)
    d["h_idnum"] = d["h_idnum"].str.zfill(12)
    d["a_hga"] = d["a_hga"] - 1           # the old codes count kindergarten as grade 1
    for k, codes in OLD_RECODE.items():
        d[k] = d[k].map(codes)
    d["year"] = y
    d["has_emcontrb"] = False             # no employer contribution before March 1992
    return d


def _scan(z, rt, hh, pp):
    """Occupation 453/426 person records of one archive with their household fields;
    rt is the 0-based column of the record type."""
    occ = pp["a_occ"]
    rows, h = [], {}
    # Some archives carry a malformed zip 'extra' field that zipfile rejects; use unzip.
    proc = subprocess.Popen(["unzip", "-p", str(z)], stdout=subprocess.PIPE)
    for raw_line in io.TextIOWrapper(proc.stdout, encoding="latin-1"):
        t = raw_line[rt:rt + 1]
        if t == "1":
            h = {k: raw_line[s:s + w] for k, (s, w) in hh.items()}
        elif t == "3":
            o = raw_line[occ[0]:occ[0] + occ[1]].strip()
            if o not in ("453", "426"):
                continue
            r = {k: raw_line[s:s + w] for k, (s, w) in pp.items()}
            r.update(h)
            rows.append(r)
    proc.wait()
    d = pd.DataFrame(rows)
    for c in d.columns:
        if c != "h_idnum":
            d[c] = pd.to_numeric(d[c].str.strip(), errors="coerce")
    d["h_idnum"] = d["h_idnum"].str.strip()
    return d


def derive_march(d):
    d = d.copy()
    for c in PERSON + HH:
        if c not in d:
            d[c] = np.nan
    y = d["year"]
    out = pd.DataFrame({"year": y})
    out["occupation"] = np.where(d.a_occ.eq(453), "janitor", "guard")
    guard_ind = np.where(y <= 1991, 741, 740)
    out["outsourced"] = np.where(out.occupation.eq("janitor"), d.a_ind.eq(722),
                                 d.a_ind.eq(guard_ind)).astype(float)
    keep = d.a_clswkr.between(1, 4) & d.a_age.ge(16) & d.a_ind.ne(731)
    out["state"] = d.hg_st60.map(STATE_TO_FIPS)
    out["female"] = d.a_sex.eq(2).astype(float)
    out["black"] = d.a_race.eq(2).astype(float)
    out["latino"] = d.a_reorgn.between(1, 7).astype(float).where(d.a_reorgn.between(1, 8))
    out["age"] = d.a_age.astype(float)
    out["agesq"] = out.age ** 2
    # a_hga: highest grade attended through 1991, attainment codes from 1992.
    yrs = pd.Series(np.where(y <= 1991, _yrs_from_gradeat(d.a_hga, d.a_hgcomp),
                             _yrs_from_grade92(d.a_hga)), index=d.index)
    att = pd.Series(np.where(y <= 1991, d.a_hga.clip(lower=0), yrs), index=d.index)
    ed = educ_bins(att, "paper")
    for lab in EDUC_LEVELS:
        out["ed_" + lab] = ed.eq(lab).astype(float).where(ed.notna())
    # Metro / central city "not identified" is missing.
    out["msa"] = d.hmsa_r.eq(1).astype(float).where(d.hmsa_r.isin([1, 2]))
    out["centralcity"] = d.hccc_r.eq(1).astype(float).where(d.hccc_r.isin([1, 2, 3]))
    # Union membership is asked in MIS 4 and 8 only; 0 elsewhere keeps the full sample.
    out["union"] = d.a_unmem.eq(1).astype(float)
    out["parttime"] = (d.hrswk < 30).astype(float).where(d.hrswk.gt(0))
    out["esi"] = d.hiemp.eq(1).astype(float)
    wage = d.wsal_val.where(d.wsal_val > 0)
    emc = d.emcontrb.where(d.has_emcontrb)
    comp = wage + emc
    out["lncomp"] = np.log(comp)
    out["benshare"] = emc / comp
    out["weight"] = d.marsupwt / 100.0
    out["mis"] = d.h_mis
    # Race enters the person id as white / black / other, the only split before 1988.
    race3 = d.a_race.clip(upper=3).astype("Int64").astype(str)
    out["pid"] = (d.h_idnum.str[:12] + "_" + d.a_lineno.astype("Int64").astype(str) + "_"
                  + d.a_sex.astype("Int64").astype(str) + "_" + race3)
    return out[keep.values].reset_index(drop=True)


def split_bad_links(p):
    """Split each pid into runs of consecutive Marches with an age change of 0-2, so a
    bad link breaks only itself; records sharing a pid within a year link to nothing."""
    p = p.sort_values(["pid", "year"]).copy()
    dup = p.duplicated(["pid", "year"], keep=False)
    k = p[dup].groupby(["pid", "year"]).cumcount().astype(str)
    p.loc[dup, "pid"] = p.loc[dup, "pid"] + "_d" + p.loc[dup, "year"].astype(str) + "_" + k
    g = p.groupby("pid", sort=False)
    new_run = ~(g["year"].diff().eq(1) & g["age"].diff().between(0, 2))
    p["pid"] = p["pid"] + "_s" + new_run.groupby(p["pid"]).cumsum().astype(str)
    return p


def build_march(out):
    print("March CPS", flush=True)
    p = pd.concat([derive_march(read_march(y)) for y in MARCH_YEARS], ignore_index=True)
    split_bad_links(p).to_parquet(out / "march_panel.parquet", index=False)
    print("wrote march_panel.parquet", flush=True)


# ============================================================================
# BEA Input-Output shares (Table 3 row 5)
# ============================================================================

BEA = RAW / "bea"
DIVS = list("ABCDEFGHIJ")
BENCH_DK = (1982, 1987, 1992, 1997)          # 1983-2000 uses these only
BENCH_EXT = (2002, 2007, 2012, 2017)
# General government industries, 2002 and 2007-2017.
GOV_2002 = ("S00500", "S00600", "S00700")
GOV_2007 = ("S00500", "S00600", "GSLGE", "GSLGH", "GSLGO")
# Commodities: services to buildings, protective services, accounting (before 1997
# 730303 also bundles services n.e.c.).
SERVICE = {"janitor": {"old": "730102", "1997": "561700"},
           "guard": {"old": "730106", "1997": "561600"},
           "accounting": {"old": "730303", "1997": "541200"}}


def div_old(code):
    """1982-1992 I-O industry code -> SIC division (eating and drinking 74 -> G)."""
    two, four = int(code[:2]), code[:4]
    if 1 <= two <= 4:
        return "A"
    if 5 <= two <= 10:
        return "B"
    if two in (11, 12):
        return "C"
    if 13 <= two <= 64:
        return "D"
    if 65 <= two <= 68:
        return "E"
    if four == "6901":
        return "F"
    if four == "6902" or two == 74:
        return "G"
    if two in (70, 71):
        return "H"
    if 72 <= two <= 77:
        return "I"
    if two in (78, 79):
        return "J"
    return None


def div_1997(code):
    """1997 NAICS-based I-O industry code -> SIC division (direct sector mapping)."""
    c = code.strip()
    if c.startswith(("S001", "S002")):
        return "J"
    if c == "4A0000":
        return "G"
    if c == "S00800":                    # owner-occupied dwellings
        return "H"
    if not c[:2].isdigit():
        return None
    two, three = int(c[:2]), c[:3]
    if two == 11:
        return "A"
    if two == 21:
        return "B"
    if two == 23:
        return "C"
    if 31 <= two <= 33 or three == "511":
        return "D"
    if two == 22 or two in (48, 49) or three == "513":
        return "E"
    if two == 42:
        return "F"
    if two in (44, 45) or three == "722":
        return "G"
    if two == 52 or three == "531":
        return "H"
    if 51 <= two <= 81:
        return "I"
    return None


def div_naics(code):
    """2002-2017 codes: the 1997 mapping plus retail 4B0000 and broadcasting/telecom."""
    c = code.strip()
    if c in ("4A0000", "4B0000"):
        return "G"
    if c[:3] in ("515", "517"):
        return "E"
    return div_1997(c)


def gov_general(code, year):
    return code.strip() in (GOV_2002 if year == 2002 else GOV_2007)


def gov_final(code, year):
    """Government final demand: I-O 96-99 before 1997, F06-F09 in 1997."""
    c = code.strip()
    return c[:3] in ("F06", "F07", "F08", "F09") if year == 1997 else c[:2] in ("96", "97", "98", "99")


def read_use(year):
    """Rows (commodity, industry, value) of the year's Use table."""
    if year == 2002:
        with zipfile.ZipFile(BEA / "2002" / "2002detail.zip") as z:
            with z.open("REV_NAICSUseDetail 4-24-08.txt") as fh:
                for line in io.TextIOWrapper(fh, encoding="latin-1"):
                    # fixed width: commodity 0-10, industry 100-110, producers' value 200-210
                    v = line[200:210].strip()
                    if line[:1].strip() and v and v[0] in "-0123456789":
                        yield line[:10].strip(), line[100:110].strip(), float(v)
        return
    if year in (2007, 2012, 2017):
        with zipfile.ZipFile(BEA / "2007_2017" / "AllTablesIO.zip") as z:
            data = z.read("IOUse_Before_Redefinitions_PRO_2017_Detail.xlsx")
        d = pd.read_excel(io.BytesIO(data), sheet_name=str(year), header=None)
        cols = d.iloc[5].astype(str).str.strip()
        for i in range(6, len(d)):
            com = str(d.iloc[i, 0]).strip()
            for j in range(2, d.shape[1]):
                v = d.iloc[i, j]
                if cols[j] not in ("nan", "T001") and pd.api.types.is_number(v) and pd.notna(v):
                    yield com, cols[j], float(v)
        return
    if year == 1982:
        with open(BEA / "1982" / "82-6DT.DAT", encoding="latin-1") as fh:
            for line in fh:
                v = line[12:22].strip()
                yield line[:6], line[6:12], float(v) if v else 0.0
    elif year == 1987:
        with open(BEA / "1987" / "TBL2-87.DAT", encoding="latin-1") as fh:
            for line in fh:
                f = line.split()
                if len(f) >= 4:
                    yield f[0], f[1], float(f[3])
    elif year == 1992:
        with open(BEA / "1992" / "SICUSE.TXT", encoding="latin-1") as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) >= 4:
                    yield f[0].strip(), f[1].strip(), float(f[3] or 0)
    else:
        with open(BEA / "1997" / "NAICSUseDetail.txt", encoding="latin-1") as fh:
            for f in csv.reader(fh):
                if len(f) >= 5:
                    yield f[0].strip(), f[1].strip(), float(f[4] or 0)


def benchmark(year):
    """Division shares of each service's purchases; government purchases count as J."""
    use = list(read_use(year))
    rows = []
    for svc, codes in SERVICE.items():
        want = codes["1997"] if year >= 1997 else codes["old"]
        tot = {d: 0.0 for d in DIVS}
        for com, ind, v in use:
            if com != want:
                continue
            if year >= 2002:
                d = div_naics(ind)
                if d is None and gov_general(ind, year):
                    d = "J"
            else:
                d = div_1997(ind) if year == 1997 else div_old(ind)
                if d is None and gov_final(ind, year):
                    d = "J"
            if d:
                tot[d] += v
        s = sum(tot.values())
        for d in DIVS:
            rows.append(dict(bench=year, service=svc, division=d, share=tot[d] / s))
    return rows


def interpolate(b):
    """Linear between benchmarks; 1997 held through 2000, 2017 from 2018."""
    out = []
    for y in range(1983, 2025):
        years = sorted(x for x in b.bench.unique() if y >= 2001 or x in BENCH_DK)
        lo = max([x for x in years if x <= y])
        hi = min([x for x in years if x >= y], default=lo)
        w = 0.0 if hi == lo else (y - lo) / (hi - lo)
        for (svc, d), g in b.groupby(["service", "division"]):
            s = g.set_index("bench").share
            out.append(dict(year=y, service=svc, division=d,
                            share=(1 - w) * s[lo] + w * s[hi]))
    return pd.DataFrame(out)


def build_io(out):
    print("BEA I-O shares", flush=True)
    b = pd.DataFrame([r for y in BENCH_DK + BENCH_EXT for r in benchmark(y)])
    interpolate(b).to_csv(out / "io_shares_gov.csv", index=False)
    print("wrote io_shares_gov.csv", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DATA)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    build_io(out)
    build_march(out)
    build_morg(out)
