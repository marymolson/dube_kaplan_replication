"""Replicate Dube & Kaplan (2010), Tables 1-4, as .tex tables that pair the published
figures with ours.

Inputs (data/):
  dk2010_panel.parquet    CPS MORG janitors and guards (Tables 1-3)
  dk2010_matched.parquet  12-month matched MORG pairs (Table 3, rows 7-9)
  io_shares_gov.csv       BEA benchmark Use-table purchase shares (Table 3, row 5)
  row6_sample.parquet     janitors, guards and administrative support (Table 3, row 6)
  march_panel.parquet     March CPS (Table 2 health-insurance row, Table 4)
Outputs (output/): table1.tex, table2_janitors.tex, table2_guards.tex, table3a.tex,
  table3b.tex, table4.tex -- bare table environments (booktabs, threeparttable).
Run from the project root:  python code/replication.py

Importing is cheap: extension.py reuses the estimators, samples and constants below.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "output"
LAST_YEAR = 2000                    # Dube & Kaplan's sample ends in 2000
OCCS = [("janitor", "Janitors"), ("guard", "Guards")]

# ------------------------------------------------------------- published figures
BLOCKS = [(1983, 1985), (1986, 1988), (1989, 1991),
          (1992, 1994), (1995, 1997), (1998, 2000)]

PUB_T1 = {
    "janitor": [(0.164, 0.003), (0.182, 0.004), (0.210, 0.004),
                (0.227, 0.004), (0.231, 0.005), (0.216, 0.005)],
    "guard":   [(0.401, 0.008), (0.411, 0.008), (0.424, 0.008),
                (0.462, 0.009), (0.497, 0.010), (0.497, 0.010)],
}
PUB_T1_CHANGE = {"janitor": (0.051, 0.006), "guard": (0.096, 0.013)}

# label, variable, (in-house, outsourced, diff) janitors, then guards
PUB_T2 = [
    ("Real Wage",                 "wage_hr_real", ("9.22", "7.89", "-1.33"), ("10.84", "8.50", "-2.34")),
    ("Employer-Sponsored HI",     None,           (0.494, 0.236, -0.258), (0.598, 0.380, -0.218)),
    ("Part Time",                 "parttime",     (0.237, 0.360,  0.122), (0.154, 0.132, -0.022)),
    ("Unionized",                 "union",        (0.159, 0.093, -0.066), (0.141, 0.064, -0.077)),
    ("No Schooling",              "ed_none",      (0.008, 0.008,  0.000), (0.001, 0.001,  0.000)),
    ("Primary School Attendance", "ed_primary",   (0.142, 0.141,  0.001), (0.056, 0.052, -0.004)),
    ("High School Attendance",    "ed_hs_some",   (0.245, 0.243,  0.001), (0.109, 0.133,  0.025)),
    ("High School Completion",    "ed_hs_grad",   (0.422, 0.422,  0.000), (0.382, 0.434,  0.052)),
    ("Some College",              "ed_coll_some", (0.092, 0.092,  0.000), (0.175, 0.178, -0.003)),
    ("College Completion or More", "ed_coll_grad", (0.091, 0.094,  0.003), (0.277, 0.202, -0.075)),
    ("Black",                     "black",        (0.226, 0.236,  0.010), (0.198, 0.278,  0.080)),
    ("Latino",                    "latino",       (0.134, 0.227,  0.093), (0.077, 0.093,  0.016)),
    ("Female",                    "female",       (0.494, 0.704,  0.211), (0.171, 0.164, -0.006)),
    ("Age",                       "age",         (40.581, 37.142, -3.439), (41.676, 40.110, -1.566)),
]
# label -> janitors (in-house SE, outsourced SE, difference SE, stars), then guards
PUB_T2_SE = {
    "Real Wage":                  ((0.024, 0.042, 0.049, "***"), (0.062, 0.052, 0.081, "***")),
    "Employer-Sponsored HI":      ((0.004, 0.008, 0.009, "***"), (0.009, 0.012, 0.014, "***")),
    "Part Time":                  ((0.002, 0.005, 0.006, "***"), (0.004, 0.004, 0.006, "***")),
    "Unionized":                  ((0.002, 0.003, 0.004, "***"), (0.004, 0.003, 0.005, "***")),
    "No Schooling":               ((0.000, 0.001, 0.001, ""),    (0.000, 0.000, 0.001, "")),
    "Primary School Attendance":  ((0.002, 0.003, 0.004, ""),    (0.002, 0.002, 0.003, "")),
    "High School Attendance":     ((0.002, 0.004, 0.004, ""),    (0.003, 0.004, 0.005, "***")),
    "High School Completion":     ((0.002, 0.004, 0.005, ""),    (0.005, 0.005, 0.007, "***")),
    "Some College":               ((0.002, 0.004, 0.004, ""),    (0.005, 0.005, 0.007, "")),
    "College Completion or More": ((0.001, 0.003, 0.003, ""),    (0.004, 0.004, 0.006, "***")),
    "Black":                      ((0.002, 0.004, 0.004, "**"),  (0.004, 0.005, 0.006, "***")),
    "Latino":                     ((0.002, 0.004, 0.004, "***"), (0.003, 0.003, 0.004, "***")),
    "Female":                     ((0.004, 0.002, 0.005, "***"), (0.004, 0.005, 0.005, "")),
    "Age":                        ((0.072, 0.124, 0.143, "***"), (0.156, 0.179, 0.247, "***")),
}

# row -> (outsourced, union, parttime, union_out, pt_out, N, R2); each coefficient
# is (estimate, se), se None where the paper prints none.  Numbers the paper
# prints with two decimals are strings, so they render as printed.
PUB_T3 = {
    "janitor": {
        1: ((-0.045, 0.005), (0.298, 0.007), (-0.173, 0.005), None, None, 33222, 0.44),
        2: ((-0.049, 0.006), (0.298, 0.008), ("-0.21", 0.007), None, None, 22760, 0.46),
        3: ((-0.041, 0.007), (0.286, 0.011), (-0.117, 0.007), None, None, 10462, 0.46),
        4: ((-0.065, 0.006), (0.301, 0.007), ("-0.19", 0.005),
            (-0.037, 0.018), (0.073, 0.009), 33222, 0.45),
        5: ((-0.052, 0.006), (0.272, 0.009), ("-0.16", 0.006), None, None, 33222, 0.46),
        6: (("-0.04", 0.020), (0.253, 0.003), (-0.186, 0.002), None, None, 268083, 0.45),
        7: ((-0.068, 0.031), ("0.09", 0.020), (-0.125, 0.025), None, None, 3551, 0.27),
        8: ((-0.065, 0.031), ("0.09", 0.019), (-0.123, 0.025), None, None, 3549, 0.28),
        9: (("-0.04", 0.019), (0.104, 0.018), (-0.108, 0.016), None, None, 5808, 0.20),
    },
    "guard": {
        1: ((-0.202, 0.007), (0.206, 0.011), (-0.181, 0.010), None, None, 11116, 0.45),
        2: ((-0.165, 0.018), (0.217, 0.033), (-0.184, 0.026), None, None, 1809, 0.61),
        3: ((-0.210, 0.008), (0.204, 0.013), (-0.177, 0.011), None, None, 9307, 0.46),
        4: ((-0.213, 0.008), (0.247, 0.013), ("-0.24", 0.012),
            (-0.142, 0.022), (0.142, 0.017), 11116, 0.46),
        5: ((-0.244, 0.017), (0.175, 0.013), ("-0.17", 0.012), None, None, 11094, 0.46),
        6: ((-0.151, 0.016), (0.256, 0.003), (-0.192, 0.002), None, None, 268083, 0.44),
        7: ((-0.115, 0.052), (0.030, 0.043), (-0.147, 0.045), None, None, 1372, 0.39),
        8: ((-0.083, None), (0.027, None), (-0.145, None), None, None, 1371, 0.40),
        9: ((-0.090, 0.034), (0.074, 0.036), (-0.089, 0.032), None, None, 1818, 0.34),
    },
}

# (outcome, spec) -> occupation -> (estimate, se, N, R2)
PUB_T4 = {
    ("esi", "xs"):      {"janitor": (-0.203, 0.008, 18934, 0.27),
                         "guard":   (-0.209, 0.018, 5544, 0.29)},
    ("esi", "fe"):      {"janitor": ("-0.05", 0.023, 6394, 0.08),
                         "guard":   (-0.145, 0.037, 1926, 0.79)},
    ("lncomp", "xs"):   {"janitor": (-0.116, 0.016, 16156, 0.45),
                         "guard":   (-0.262, 0.023, 4993, 0.42)},
    ("lncomp", "fe"):   {"janitor": (-0.066, "0.07", 5116, 0.86),
                         "guard":   (-0.133, 0.061, 1616, 0.79)},
    ("benshare", "xs"): {"janitor": (-0.019, 0.002, 16156, 0.15),
                         "guard":   (-0.024, 0.002, 4993, 0.22)},
    ("benshare", "fe"): {"janitor": (-0.011, 0.005, 5116, 0.73),
                         "guard":   (-0.022, 0.006, 1616, 0.75)},
}

# -------------------------------------------------------------------- estimators
BASE_X = ["outsourced", "union", "parttime", "female", "black", "latino",
          "age", "agesq", "ed_none", "ed_primary", "ed_hs_some", "ed_hs_grad",
          "ed_coll_some", "msa", "centralcity"]   # ed_coll_grad omitted
PCOLS = ["d_outsourced", "d_union", "d_parttime"]
PDEMOG = ["age", "agesq", "female", "black", "latino",
          "ed_none", "ed_primary", "ed_hs_some", "ed_hs_grad", "ed_coll_some"]
WEIGHT_XS, WEIGHT_PANEL = "earnwt", "earnwt_0"


def stars(t):
    """Significance stars for a t-statistic."""
    a = abs(t)
    return "***" if a > 2.576 else "**" if a > 1.960 else "*" if a > 1.645 else ""


def mean_se(x, w):
    """Weighted mean and its linearized (Kish) standard error, over non-missing x."""
    x = pd.Series(x)
    m = x.notna()
    x = x[m].to_numpy(float)
    w = pd.Series(w)[m].to_numpy(float)
    mu = np.average(x, weights=w)
    v = np.sum(w ** 2 * (x - mu) ** 2) / (np.sum(w) ** 2)
    return mu, np.sqrt(v)


def gap(src, var, w):
    """In-house mean and SE, contract mean and SE, and the SE of their difference."""
    ih, out = src[src.outsourced == 0], src[src.outsourced == 1]
    m0, e0 = mean_se(ih[var], ih[w])
    m1, e1 = mean_se(out[var], out[w])
    return m0, e0, m1, e1, np.hypot(e0, e1)


def areg(df, y, xs, absorb, cluster):
    """Unweighted OLS absorbing `absorb` effects, SEs clustered on `cluster`.
    Returns (b, se) as Series, n and R2 including the absorbed effects."""
    d = df[[y] + xs + [absorb, cluster]].dropna()
    # Drop regressors with no variation (e.g. sex in split samples).
    keep = [x for x in xs if d[x].nunique() > 1]
    g = d.groupby(absorb, observed=True)
    dm = d[[y] + keep] - g[[y] + keep].transform("mean")
    X = dm[keep].to_numpy(float)
    Y = dm[y].to_numpy(float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ Y)
    resid = Y - X @ beta

    cl = d[cluster].to_numpy()
    order = np.argsort(cl, kind="stable")
    Xo, ro, clo = X[order], resid[order], cl[order]
    bounds = np.flatnonzero(np.r_[True, clo[1:] != clo[:-1], True])
    meat = np.zeros((k, k))
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        u = Xo[s:e].T @ ro[s:e]
        meat += np.outer(u, u)
    G = len(bounds) - 1
    n_abs = d[absorb].nunique()
    # Rank, not column count: year dummies are collinear where Marches do not link.
    dof = (G / (G - 1)) * ((n - 1) / (n - np.linalg.matrix_rank(X) - n_abs))
    V = dof * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.clip(np.diag(V), 0, None))   # collinear dummies: rounding below 0

    y0 = d[y].to_numpy(float)
    r2 = 1 - (resid @ resid) / ((y0 - y0.mean()) ** 2).sum()
    return pd.Series(beta, index=keep), pd.Series(se, index=keep), n, r2


def areg_w(df, y, xs, w):
    """areg with analytic weights w; returns (b, se) as dicts, n, R2.

    Absorbs `state_year` by weighted within-transformation and clusters on survey
    month `ym`, with the same degrees-of-freedom correction as areg().
    """
    d = df[[y] + xs + ["state_year", "ym", w]].dropna()
    keep = [x for x in xs if d[x].nunique() > 1]
    g, _ = pd.factorize(d["state_year"])
    W = d[w].to_numpy(float)
    M = d[[y] + keep].to_numpy(float)
    sw = np.bincount(g, weights=W)
    means = np.column_stack([np.bincount(g, weights=W * M[:, j])
                             for j in range(M.shape[1])])
    dm = M - (means / sw[:, None])[g]
    rw = np.sqrt(W)
    X, Y = dm[:, 1:], dm[:, 0]
    Xw, Yw = X * rw[:, None], Y * rw
    XtX_inv = np.linalg.pinv(Xw.T @ Xw)
    beta = XtX_inv @ (Xw.T @ Yw)
    e = Y - X @ beta
    c, _ = pd.factorize(d["ym"])
    G = c.max() + 1
    S = np.zeros((G, len(keep)))
    np.add.at(S, c, Xw * (e * rw)[:, None])
    n, k = X.shape
    dof = (G / (G - 1)) * ((n - 1) / (n - k - (g.max() + 1)))
    se = np.sqrt(np.diag(dof * (XtX_inv @ (S.T @ S) @ XtX_inv)))
    y0 = M[:, 0]
    ybar = np.average(y0, weights=W)
    r2 = 1 - (W * e ** 2).sum() / (W * (y0 - ybar) ** 2).sum()
    return dict(zip(keep, beta)), dict(zip(keep, se)), n, r2


# --------------------------------------------------------------- LaTeX helpers
SIG = r"\item $^{*}$ $p<0.10$; $^{**}$ $p<0.05$; $^{***}$ $p<0.01$ (two-tailed)."


def num(x):
    """Three decimals; a published number stored as a string keeps the paper's precision."""
    return x if isinstance(x, str) else "%.3f" % x


def coef(b, se):
    """A coefficient with significance stars, as a LaTeX math cell."""
    s = stars(float(b) / float(se)) if se else ""
    return "$%s%s$" % (num(b), "^{%s}" % s if s else "")


def par(se):
    return "(%s)" % num(se)


def wrap(caption, label, colspec, header, body, notes, sig=SIG, pre=(), small=False):
    """A standalone threeparttable table; header and body are lists of lines, `pre` goes
    right after \\begin{table}, `sig` closes the notes (None: no line)."""
    return "\n".join([
        r"\begin{table}[htbp]", *pre, r"\centering", r"\begin{threeparttable}",
        r"\caption{%s}" % caption, r"\label{%s}" % label, *([r"\small"] if small else []),
        r"\begin{tabular}{%s}" % colspec, r"\toprule", *header, r"\midrule", *body,
        r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}[flushleft]", r"\footnotesize",
        r"\item \emph{Notes:} " + notes, *([sig] if sig else []),
        r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}", ""])


def write(name, text):
    with open(OUT / name, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote output/%s" % name)


# ---------------------------------------------------------------------- Table 1
def table1(d):
    """Outsourced share by three-year block; all MORG records with the occupation code."""
    est, body = {occ: [] for occ, _ in OCCS}, []
    for i, (a, b) in enumerate(BLOCKS):
        top, bot = [], []
        for occ, _ in OCCS:
            s = d[(d.occupation == occ) & d.year.between(a, b)]
            m, se = mean_se(s.outsourced, s["weight"])
            est[occ].append((m, se))
            top += ["$%.3f$" % PUB_T1[occ][i][0], "$%.3f$" % m]
            bot += [par(PUB_T1[occ][i][1]), par(se)]
        body += [r"%d--%d & %s \\" % (a, b, " & ".join(top)),
                 r"        & %s \\[2pt]" % " & ".join(bot)]

    top, bot = [], []
    for occ, _ in OCCS:
        (m1, s1), (m2, s2) = est[occ][0], est[occ][-1]
        se = np.hypot(s1, s2)
        top += ["$%.3f^{***}$" % PUB_T1_CHANGE[occ][0], coef(m2 - m1, se)]
        bot += [par(PUB_T1_CHANGE[occ][1]), par(se)]
    body += [r"\midrule", r"Change & %s \\" % " & ".join(top),
             r"       & %s \\" % " & ".join(bot)]

    notes = (r"CPS merged outgoing rotation groups (MORG), %d--%d. Published figures from "
             r"\citet{dube_does_2010}, Table 1." % (BLOCKS[0][0], BLOCKS[-1][1]))
    header = [r"& \multicolumn{2}{c}{Janitors} & \multicolumn{2}{c}{Guards} \\",
              r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
              r"Years & Published & Replication & Published & Replication \\"]
    return wrap("Incidence of Outsourcing over Time", "tab:table1", "lcccc", header, body,
                notes)


# ---------------------------------------------------------------------- Table 2
# The paper states neither frame nor weights; these reproduce its standard errors.
def table2(d, march, i):
    """Real wage on hourly-paid earners, other rows on all MORG records with the
    occupation code (earnwt), health insurance from the March CPS."""
    occ, occ_name = OCCS[i]
    full = d[d.occupation == occ]
    s, march = full[full.in_earn_sample], march[march.occupation == occ]
    body = []
    for row_label, var, *pubs in PUB_T2:
        p = pubs[i]
        pe0, pe1, pse, pst = PUB_T2_SE[row_label][i]
        # The published janitor Female row prints male shares, columns exchanged.
        name = row_label + r"$^{\dagger}$" if row_label == "Female" and i == 0 else row_label
        if var is None:                         # Employer-Sponsored HI
            m0, e0, m1, e1, se = gap(march, "esi", "weight")
        else:
            m0, e0, m1, e1, se = gap(s if var == "wage_hr_real" else full, var, "earnwt")
        pdiff = r"$%s%s$" % (num(p[2]), "^{%s}" % pst if pst else "")
        body.append(r"%s & $%.3f$ & $%.3f$ & %s & $%s$ & $%s$ & %s \\"
                    % (name, m0, m1, coef(m1 - m0, se), num(p[0]), num(p[1]), pdiff))
        body.append(r" & %s & %s & %s & %s & %s & %s \\"
                    % (par(e0), par(e1), par(se), par(pe0), par(pe1), par(pse)))
    yh = "%d--%d" % (march.year.min(), march.year.max())

    notes = (r"CPS MORG, 1983--2000; health insurance from the March CPS, %s. "
             r"Published figures from \citet{dube_does_2010}, Table 2." % yh)
    if i == 0:
        notes += ("\n" + r"\item $^{\dagger}$ Published figures are male shares, with the "
                  r"in-house and outsourced columns swapped.")
    header = [r"& \multicolumn{3}{c}{Replication} & \multicolumn{3}{c}{Published} \\",
              r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
              r"& In-house & Outsourced & Difference & In-house & Outsourced & Difference \\"]
    return wrap("Directly Employed and Outsourced Workers: %s" % occ_name,
                "tab:table2" + "ab"[i], "lcccccc", header, body, notes)


# ---------------------------------------------------------------------- Table 3
COEF_COLS = ["outsourced", "union", "parttime", "union_out", "pt_out"]

LABELS = {
    1: "(1) Baseline",
    2: "(2) Baseline (Female)",
    3: "(3) Baseline (Male)",
    4: "(4) Baseline with Interactions",
    5: "(5) Underlying Industry Controls",
    6: "(6) Inter Occupational Differencing",
    7: "(7) Within Occupation Switchers",
    8: "(8) Within Occupation Switchers with Demog. Controls",
    9: "(9) All Switchers with Demog. Controls",
}


def xs_sample(d, occ):
    """Cross-section estimation sample: hourly-paid workers in the earnings
    sample, log nominal reported hourly rate, state x year cells."""
    s = d[(d.occupation == occ) & d.in_earn_sample & d.hourly.eq(1)].copy()
    s["state_year"] = s["state"].astype(str) + "_" + s["year"].astype(str)
    # For hourly-paid workers wage_nom is the reported rate (earnhre); state x year
    # effects absorb any deflator, so nominal and real coefficients coincide.
    s["lnwage_nom"] = np.log(s["wage_nom"].where(s["wage_nom"] > 0))
    return s


def pair_sample(m):
    """Matched-pair estimation sample: paid by the hour in both years, age up by
    exactly one, same years of schooling."""
    return m[m["both_wages"] & m["hourly_0"].eq(1) & m["hourly_1"].eq(1)
             & (m["age_1"] - m["age_0"]).eq(1)
             & m["yrsschool_0"].eq(m["yrsschool_1"])].copy()


def occ_dummies(df, occ):
    """Dummies for the occupation held in the period the worker was not in `occ`
    (for pairs in `occ` both periods, `occ` itself, collinear with the constant)."""
    other = np.where(df[occ + "_0"], df["occ_1"], df["occ_0"])
    other = pd.Series(other, index=df.index).astype("Int64")
    # Collapse rare occupations so the design stays well conditioned.
    counts = other.value_counts()
    other = other.where(other.map(counts).ge(10), -1)
    return pd.get_dummies(other, prefix="occ", drop_first=True, dtype=float)


def _row(fit, alias={}):
    """areg_w result -> Table 3 cells: (b, se) per COEF_COLS (None if absent), N, R2."""
    b, se, n, r2 = fit
    keys = [alias.get(c, c) for c in COEF_COLS]
    return tuple((b[k], se[k]) if k in b else None for k in keys) + (n, r2)


# Row 5: one-digit SIC divisions; Services (I) is the omitted division.
DIVS = list("ABCDEFGHIJ")
IND_X = ["div_" + v for v in DIVS if v != "I"]


def sic_division(ind):
    """1980/1990 Census industry code -> one-digit SIC division (NaN: military)."""
    cuts = [(10, 32, "A"), (40, 50, "B"), (60, 60, "C"), (100, 392, "D"), (400, 472, "E"),
            (500, 571, "F"), (580, 691, "G"), (700, 712, "H"), (721, 893, "I"),
            (900, 932, "J")]
    out = pd.Series(np.nan, index=ind.index, dtype=object)
    for lo, hi, dv in cuts:
        out[ind.between(lo, hi)] = dv
    return out


def industry_vector(s, service, div):
    """In-house workers: dummies for their division `div`.  Outsourced workers: that
    year's shares of `service` bought by each division (government purchases in J)."""
    io = pd.read_csv(DATA / "io_shares_gov.csv")
    io = io[io.service.eq(service)].pivot(index="year", columns="division", values="share")
    out = s["outsourced"].eq(1)
    for v in DIVS:
        col = div.eq(v).astype(float).where(div.notna())
        col[out] = s.loc[out, "year"].map(io[v]).to_numpy()
        s["div_" + v] = col
    return s


# Row 6 comparison group: non-supervisory clerical workers, Census 308-389.
CLERICAL = (308, 389)


def row6(occ):
    """Inter-occupational differencing: janitors, guards and clerical workers pooled,
    the table's own occupation interacted with contractor-industry employment."""
    f = pd.read_parquet(DATA / "row6_sample.parquet")
    f = f[f.in_earn_sample & f.hourly.eq(1)
          & (f.janitor | f.guard | f.occ.between(*CLERICAL))].copy()
    f["state_year"] = f["state"].astype(str) + "_" + f["year"].astype(str)
    f["lnwage_nom"] = np.log(f["wage_nom"].where(f["wage_nom"] > 0))
    # Contractor industries: 722 building services; protective services 741 to 1991, 740 after.
    if occ == "janitor":
        contractor = f.ind.eq(722)
    else:
        contractor = pd.Series(np.where(f.year <= 1991, f.ind.eq(741), f.ind.eq(740)),
                               index=f.index)
    f["O"] = contractor.astype(float)
    f["occup"] = f[occ].astype(float)
    f["occ_O"] = f["occup"] * f["O"]
    # BASE_X's own `outsourced` would duplicate occ_O.
    xs = ["occ_O", "occup", "O"] + [x for x in BASE_X if x != "outsourced"]
    return _row(areg_w(f, "lnwage_nom", xs, WEIGHT_XS), {"outsourced": "occ_O"})


def cross_section(d, occ):
    """Rows 1-6."""
    s = xs_sample(d, occ)
    s["union_out"] = s["union"] * s["outsourced"]
    s["pt_out"] = s["parttime"] * s["outsourced"]
    specs = {1: (s, BASE_X), 2: (s[s.female == 1], BASE_X), 3: (s[s.female == 0], BASE_X),
             4: (s, BASE_X + ["union_out", "pt_out"])}
    out = {row: _row(areg_w(sub, "lnwage_nom", xs, WEIGHT_XS))
           for row, (sub, xs) in specs.items()}
    # Industry shares vary only by year for outsourced workers: cluster by year.
    s5 = industry_vector(s, occ, sic_division(s["ind"])).assign(ym=lambda f: f["year"])
    out[5] = _row(areg_w(s5, "lnwage_nom", BASE_X + IND_X, WEIGHT_XS))
    out[6] = row6(occ)
    return out


def panel(m, occ):
    """Rows 7-9: first differences of matched pairs, first-period levels and weight."""
    base = pair_sample(m)
    same = base[base["both_" + occ]].copy()
    either = base[base["either_" + occ]].copy()
    for frame in (same, either):
        for v in ["centralcity", "msa"] + PDEMOG:
            frame[v] = frame[v + "_0"]
    dum = occ_dummies(either, occ)
    either = pd.concat([either, dum], axis=1)
    alias = {"outsourced": "d_outsourced", "union": "d_union", "parttime": "d_parttime"}
    xs = PCOLS + ["centralcity", "msa"]
    return {7: _row(areg_w(same, "d_lnwage", xs, WEIGHT_PANEL), alias),
            8: _row(areg_w(same, "d_lnwage", xs + PDEMOG, WEIGHT_PANEL), alias),
            9: _row(areg_w(either, "d_lnwage", xs + PDEMOG + list(dum.columns),
                           WEIGHT_PANEL), alias)}


def table3(d, m, i):
    occ, occ_name = OCCS[i]
    rep = cross_section(d, occ)
    rep.update(panel(m, occ))

    def line(name, vals):
        cells, ses = [], []
        for v in vals[:5]:
            b, se = v or (None, None)
            st = stars(float(b) / se) if se else ""
            cells.append("" if b is None else "$%s$" % num(b))
            ses.append("" if se is None else "(%.3f)%s" % (se, "$^{%s}$" % st if st else ""))
        cells += ["{:,}".format(vals[5]), "$%.2f$" % vals[6]]
        ses += ["", ""]
        return (r"%s & %s \\" % (name, " & ".join(cells)),
                r" & %s \\" % " & ".join(ses))

    # Numbered "Table Na"/"Nb"; 3b steps the counter back so both share N.
    suffix = "ab"[i]
    number = ([r"\addtocounter{table}{-1}"] if suffix == "b" else []) + [
        r"\renewcommand{\thetable}{\arabic{table}%s}" % suffix,
        r"\providecommand{\theHtable}{}\renewcommand{\theHtable}{\arabic{table}%s}" % suffix]
    L = [r"\multicolumn{8}{l}{\textit{Repeated Cross Section}} \\"]
    for row in range(1, 10):
        if row == 7:
            L.append(r"\addlinespace")
            L.append(r"\multicolumn{8}{l}{\textit{Panel with Individual Fixed "
                     r"Effects}} \\")
        L.append(r"\multicolumn{8}{l}{%s} \\" % LABELS[row])
        L += line(r"\quad Replication", rep[row])
        # The journal prints janitor rows (2) and (3) with the sex labels swapped.
        prow = {2: 3, 3: 2}.get(row, row) if occ == "janitor" else row
        a, b_ = line(r"\quad Published" + (r"$^{\dagger}$" if prow != row else ""),
                     PUB_T3[occ][prow])
        # The journal prints no SEs for guard row 8.
        L += [a] if prow == 8 and occ == "guard" else [a, b_]

    notes = [r"CPS MORG, 1983--2000. Row (6) compares with clerical workers. Published "
             r"figures from \citet{dube_does_2010}, Table 3%s." % suffix]
    if occ == "janitor":
        notes.append(r"\item $^{\dagger}$ Sex labels are swapped in the original; each row is "
                     r"shown under the sex it describes.")
    header = [r"& Outsourced & Union & PT & Union$\times$Out & PT$\times$Out & $N$ & $R^{2}$ \\"]
    return wrap("Effect of Outsourcing on Log Wages --- %s" % occ_name, "tab:table3" + suffix,
                "lccccccc", header, L, "\n".join(notes), pre=number)


# ---------------------------------------------------------------------- Table 4
OUTCOMES = [("esi", "Employer-Sponsored Health Insurance"),
            ("lncomp", "Log Compensation"),
            ("benshare", "Benefits Share of Compensation")]
T4_FE = ["outsourced", "parttime"]   # union asked only in the outgoing rotations


def person_years(d, outcome):
    """Both records of each person in two adjacent Marches, with the outcome,
    outsourcing and part-time status present in both."""
    d = d.dropna(subset=[outcome] + T4_FE).sort_values(["pid", "year"])
    g = d.groupby("pid", observed=True)["year"]
    d = d[g.diff().eq(1) | g.diff(-1).eq(-1)]
    return d[d.groupby("pid", observed=True)["pid"].transform("size").eq(2)]


def t4_estimate(d, occ, outcome, spec):
    """Unweighted, SEs clustered by year.  Cross section: state x year effects.
    Fixed effects: levels with person effects and year dummies, N in person-years
    (the published Ns and R2 are of this model, not the first differences in the note)."""
    s = d[d.occupation.eq(occ)].copy()
    if spec == "xs":
        s["state_year"] = s["state"].astype(str) + "_" + s["year"].astype(str)
        b, se, n, r2 = areg(s, outcome, BASE_X, "state_year", "year")
    else:
        s = person_years(s, outcome)
        yd = pd.get_dummies(s["year"], prefix="y", drop_first=True, dtype=float)
        b, se, n, r2 = areg(pd.concat([s, yd], axis=1), outcome, T4_FE + list(yd.columns),
                            "pid", "year")
    return b["outsourced"], se["outsourced"], n, r2


def table4(mar):
    body, row = [], 0
    for outcome, title in OUTCOMES:
        body.append(r"\multicolumn{7}{l}{\emph{%s}} \\" % title)
        for spec, lab in [("xs", "Cross Section"), ("fe", "Fixed Effects")]:
            row += 1
            rep = [t4_estimate(mar, occ, outcome, spec) for occ, _ in OCCS]
            pub = [PUB_T4[(outcome, spec)][occ] for occ, _ in OCCS]
            for name, vals in ((r"\quad (%d) %s" % (row, lab), rep),
                               (r"\quad\quad Published", pub)):
                cells = []
                for v in vals:
                    cells += [coef(v[0], v[1]), "{:,}".format(v[2]), "$%.2f$" % v[3]]
                body.append(r"%s & %s \\" % (name, " & ".join(cells)))
                body.append(r" & %s & & & %s & & \\" % (par(vals[0][1]), par(vals[1][1])))
    header = [r"& \multicolumn{3}{c}{Janitors} & \multicolumn{3}{c}{Guards} \\",
              r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
              r"& Outsourced & $N$ & $R^{2}$ & Outsourced & $N$ & $R^{2}$ \\"]
    # The public March files carry no employer contribution before 1992.
    notes = (r"March CPS, %d--%d; log compensation and benefits share from %d. Fixed "
             r"effects: person and year effects, $N$ in person-years. Standard errors "
             r"clustered by year. Published figures from \citet{dube_does_2010}, Table 4."
             % (int(mar.year.min()), int(mar.year.max()),
                int(mar.loc[mar.lncomp.notna(), "year"].min())))
    return wrap("Effect of Outsourcing on Health Benefits and Compensation", "tab:table4",
                "lcccccc", header, body, notes)


# ------------------------------------------------------------------------- main
def main():
    d = pd.read_parquet(DATA / "dk2010_panel.parquet")
    m = pd.read_parquet(DATA / "dk2010_matched.parquet")
    mar = pd.read_parquet(DATA / "march_panel.parquet")
    d, m = d[d.year <= LAST_YEAR], m[m.year_1 <= LAST_YEAR]
    OUT.mkdir(exist_ok=True)
    write("table1.tex", table1(d))
    write("table2_janitors.tex", table2(d, mar[mar.year <= LAST_YEAR], 0))
    write("table2_guards.tex", table2(d, mar[mar.year <= LAST_YEAR], 1))
    write("table3a.tex", table3(d, m, 0))
    write("table3b.tex", table3(d, m, 1))
    write("table4.tex", table4(mar))


if __name__ == "__main__":
    main()
