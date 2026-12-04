"""Extensions of Dube & Kaplan (2010): the expanded 1983-2024 sample, bookkeeping clerks,
selection checks, part-time work by reason, and two figures.

Inputs (data/):
  dk2010_panel.parquet, dk2010_matched.parquet  janitors and guards: MORG records, 12-month pairs
  clerk_panel.parquet, clerk_matched.parquet    bookkeeping, accounting and auditing clerks
  family_panel.parquet                          janitors and guards with family status and the
                                                part-time reason
  io_shares_gov.csv                             BEA purchase shares (clerks' model (5))
Outputs (output/): table3_prepost.tex, clerk_summary.tex, clerk_main.tex, selection_ipw.tex,
  selection_oster.tex, family_ptreason.tex, raw_gap_1983_2024.png, penalty_by_gender.png
Run from the project root:  python code/extension.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from replication import (BASE_X, DATA, IND_X, OCCS, OUT, PCOLS, PUB_T2, WEIGHT_PANEL,
                         WEIGHT_XS, areg_w, coef, gap, industry_vector, pair_sample, par,
                         sic_division, wrap, write, xs_sample)

PERIODS = [(1983, 2000), (1983, 2024)]     # Dube & Kaplan's sample, the expanded sample
SWITCH_T0 = 2000    # pairs 2000 -> 2001 straddle the switch to 2000-basis codes
KEYS = [("outsourced", "Outsourced"), ("union", "Union"), ("parttime", "Part-time")]
R7_X = PCOLS + ["centralcity", "msa"]      # model (7) regressors


# --------------------------------------------------------------------- estimation
def fit(df, y, xs, w, prefix=""):
    """areg_w -> {key: (b, se)} for outsourced, union and part-time, plus n and r2."""
    b, se, n, r2 = areg_w(df, y, xs, w)
    return {k: (b[prefix + k], se[prefix + k]) for k, _ in KEYS} | dict(n=n, r2=r2)


def in_period(d, m, a, b):
    """Records in [a, b]; pairs with both years inside it, less the pairs 2000 -> 2001."""
    m = m[(m.year_0 >= a) & (m.year_1 <= b)]
    return d[d.year.between(a, b)], m[m.year_0 != SWITCH_T0]


def model1(d, occ):
    return fit(xs_sample(d, occ), "lnwage_nom", BASE_X, WEIGHT_XS)


# NAICS-based Census industry codes (2001 on) -> one-digit SIC division, by sector, as the
# BEA's NAICS industries behind the contract-worker shares are mapped; military left missing.
NAICS_CUTS = [(170, 290, "A"), (370, 490, "B"), (570, 690, "E"), (770, 770, "C"),
              (1070, 3990, "D"), (4070, 4590, "F"), (4670, 5790, "G"), (6070, 6390, "E"),
              (6470, 6490, "D"), (6570, 6590, "I"), (6670, 6670, "E"), (6672, 6675, "I"),
              (6680, 6690, "E"), (6692, 6790, "I"), (6870, 7072, "H"), (7080, 8670, "I"),
              (8680, 8690, "G"), (8770, 9290, "I"), (9370, 9590, "J")]


def model5(d, occ, service):
    """Model (1) plus underlying-industry controls: own-division dummies in-house, that
    year's BEA purchase shares of `service` by division for contract workers."""
    s = xs_sample(d, occ)
    div = sic_division(s["ind"].where(s["year"] <= 2000))
    post = s["year"] >= 2001
    for lo, hi, dv in NAICS_CUTS:
        div[post & s["ind"].between(lo, hi)] = dv
    s = industry_vector(s, service, div)
    # The shares vary only by year for contract workers: cluster by year.
    return fit(s.assign(ym=s["year"]), "lnwage_nom", BASE_X + IND_X, WEIGHT_XS)


def pairs7(m, occ, w=WEIGHT_PANEL):
    """Model (7)'s pairs: in the occupation both years, central city and MSA from year t."""
    s = pair_sample(m)
    s = s[s["both_" + occ]].copy()
    for v in ["centralcity", "msa"]:
        s[v] = s[v + "_0"]
    return s.dropna(subset=["d_lnwage"] + R7_X + [w, "state_year", "ym"])


def model7(m, occ, w=WEIGHT_PANEL):
    return fit(pairs7(m, occ, w), "d_lnwage", R7_X, w, prefix="d_")


def wareg(df, y, xs, weight=None):
    """Weighted OLS absorbing state x year, weights scaled to mean one, SEs clustered on
    survey month; returns (b, V, se) as pandas objects and n."""
    cols = [y] + list(xs) + ["state_year", "ym"] + ([weight] if weight else [])
    d = df[cols].dropna().copy()
    keep = [x for x in xs if d[x].nunique() > 1]
    w = d[weight].to_numpy(float) if weight else np.ones(len(d))
    w = w / w.mean()
    vals = d[[y] + keep].to_numpy(float)
    gidx, _ = pd.factorize(d["state_year"], sort=False)
    ng = gidx.max() + 1
    wsum = np.bincount(gidx, weights=w, minlength=ng)
    wmean = np.empty_like(vals)
    for j in range(vals.shape[1]):
        num = np.bincount(gidx, weights=w * vals[:, j], minlength=ng)
        wmean[:, j] = (num / wsum)[gidx]
    dm = vals - wmean
    sw = np.sqrt(w)
    X = dm[:, 1:] * sw[:, None]
    Y = dm[:, 0] * sw
    n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ (X.T @ Y)
    u = Y - X @ b
    cl = d["ym"].to_numpy()
    order = np.argsort(cl, kind="stable")
    Xo, uo, clo = X[order], u[order], cl[order]
    bounds = np.flatnonzero(np.r_[True, clo[1:] != clo[:-1], True])
    meat = np.zeros((k, k))
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        g = Xo[s:e].T @ uo[s:e]
        meat += np.outer(g, g)
    G = len(bounds) - 1
    dof = (G / (G - 1)) * ((n - 1) / (n - k - ng))
    V = dof * (XtXi @ meat @ XtXi)
    return (pd.Series(b, index=keep), pd.DataFrame(V, index=keep, columns=keep),
            pd.Series(np.sqrt(np.diag(V)), index=keep), n)


def lincom(b, V, spec):
    """Estimate and SE of a linear combination, spec = {name: weight}."""
    k, L = list(spec), np.array(list(spec.values()))
    return float(L @ b[k].to_numpy()), np.sqrt(max(float(L @ V.loc[k, k].to_numpy() @ L), 0.0))


def _key(f, yr):
    """Person-month key of an MIS-4 record."""
    return (f["hhid"].astype(str) + "|" + f["hhnum"].astype("Int64").astype(str) + "|"
            + f["lineno"].astype("Int64").astype(str) + "|"
            + f["intmonth"].astype("Int64").astype(str) + "|"
            + f["state"].astype("Int64").astype(str) + "|" + f[yr].astype("Int64").astype(str))


def add_ipw(d, m, occs):
    """Attrition weights: per occupation, an LPM of entering the matched panel 12 months
    later (a pair in pair_sample) among hourly-paid MIS-4 earnings records, on BASE_X with
    state x year effects, pooled over years; pairs get w_ipw = earnwt_0 / fitted probability."""
    p = d[d.minsamp.eq(4) & d.in_earn_sample & d.hourly.eq(1) & d.occupation.isin(occs)
          & d.year.le(int(m.year_0.max()))].copy()
    p["_k"] = _key(p, "year")
    p["matched"] = p["_k"].isin(set(_key(pair_sample(m), "year_0"))).astype(float)
    p["state_year"] = p["state"].astype(str) + "_" + p["year"].astype(str)
    p["ipw"] = np.nan
    for occ in occs:
        s = p[(p.occupation == occ)].dropna(subset=BASE_X)
        b = wareg(s, "matched", BASE_X)[0]
        gidx, _ = pd.factorize(s["state_year"], sort=False)
        ng = gidx.max() + 1
        xb = s[b.index].to_numpy(float) @ b.to_numpy()
        fe = (np.bincount(gidx, weights=s["matched"].to_numpy(float) - xb, minlength=ng)
              / np.bincount(gidx, minlength=ng))
        p.loc[s.index, "ipw"] = 1.0 / np.clip(xb + fe[gidx], 0.05, 1.0)   # trimmed at 0.05
    w = p.loc[p.matched.eq(1), ["_k", "ipw"]].dropna()
    w = w[~w["_k"].duplicated(keep=False)]       # keys not unique within a year never match
    m = m.assign(_k=_key(m, "year_0")).merge(w, on="_k", how="left")
    m["w_ipw"] = m[WEIGHT_PANEL] * m["ipw"]
    return m


# --------------------------------------------------------------------- LaTeX
def num(n):
    return "{:,}".format(int(n)).replace(",", "{,}")


def occ_header(names):
    k = len(PERIODS)
    return [" & " + " & ".join(r"\multicolumn{%d}{c}{%s}" % (k, nm) for nm in names) + r" \\",
            "".join(r"\cmidrule(lr){%d-%d}" % (2 + i * k, 1 + (i + 1) * k)
                    for i in range(len(names))),
            " & " + " & ".join("%d--%d" % p for _ in names for p in PERIODS) + r" \\"]


def panels(blocks, ncol):
    """[(title, lines)] -> lines, each block under an italic title, \\midrule between."""
    L = []
    for i, (title, lines) in enumerate(blocks):
        L += ([r"\midrule"] if i else []) + [r"\multicolumn{%d}{l}{\emph{%s}} \\" % (ncol, title)]
        L += lines
    return L


def block(res, rows, r2=True):
    """Coefficient and SE lines for rows [(key, label)], then R2 and N; one result per
    column, r[key] = (b, se) or None for a blank cell."""
    L = []
    for k, lab in rows:
        L += [lab + " & " + " & ".join("" if r[k] is None else coef(*r[k]) for r in res) + r" \\",
              " & " + " & ".join("" if r[k] is None else par(r[k][1]) for r in res) + r" \\"]
    if r2:
        L.append("$R^{2}$ & " + " & ".join("%.2f" % r["r2"] for r in res) + r" \\")
    return L + ["$N$ & " + " & ".join(num(r["n"]) for r in res) + r" \\"]


# --------------------------------------------------------------------- table3_prepost
def table3_prepost(d, m):
    """Models (1) and (7) for janitors and guards, 1983-2000 and 1983-2024."""
    r1, r7 = [], []
    for occ, _ in OCCS:
        for p in PERIODS:
            dp, mp = in_period(d, m, *p)
            r1.append(model1(dp, occ))
            r7.append(model7(mp, occ))
    body = panels([("A. Model (1): repeated cross section", block(r1, KEYS)),
                   ("B. Model (7): within-occupation switchers, first differences",
                    block(r7, [(k, r"$\Delta$ " + lab) for k, lab in KEYS]))], 5)
    notes = (r"Models (1) and (7) of Tables~\ref{tab:table3a} and~\ref{tab:table3b}, "
             r"extended to 2024. Standard errors clustered by survey month in parentheses.")
    return wrap("Main wage regressions, 1983--2000 and 1983--2024", "tab:prepost", "lcccc",
                occ_header([nm for _, nm in OCCS]), body, notes)


# --------------------------------------------------------------------- clerks
def clerk_summary(dc):
    """Dube & Kaplan's Table 2 rows for clerks, computed as in replication.table2: the real
    wage on hourly-paid earners, other rows on all records; no March health-insurance row."""
    rows = [(lab, var) for lab, var, *_ in PUB_T2 if var is not None]
    top, bot = {lab: [] for lab, _ in rows}, {lab: [] for lab, _ in rows}
    counts = []
    for a, b in PERIODS:
        full = dc[(dc.occupation == "clerk") & dc.year.between(a, b)]
        s = full[full.in_earn_sample.astype(bool)]
        for lab, var in rows:
            m0, e0, m1, e1, se = gap(s if var == "wage_hr_real" else full, var, "earnwt")
            top[lab] += ["$%.3f$" % m0, "$%.3f$" % m1, coef(m1 - m0, se)]
            bot[lab] += [par(e0), par(e1), par(se)]
        counts.append("%s & %s & " % (num(full.outsourced.eq(0).sum()),
                                      num(full.outsourced.eq(1).sum())))
    body = []
    for lab, _ in rows:
        body += [lab + " & " + " & ".join(top[lab]) + r" \\", " & " + " & ".join(bot[lab]) + r" \\"]
    body += [r"\midrule", "Records (unweighted) & " + " & ".join(counts) + r" \\"]
    header = [" & " + " & ".join(r"\multicolumn{3}{c}{%d--%d}" % p for p in PERIODS) + r" \\",
              r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
              r" & In-house & Contractor & Difference & In-house & Contractor & Difference \\"]
    return wrap("In-house and contract bookkeeping clerks", "tab:clerk_summary", "lcccccc",
                header, body,
                r"Table 2 statistics for bookkeeping, accounting and auditing clerks, "
                r"CPS MORG. Standard errors in parentheses.")


def clerk_main(dc):
    """Models (1), (5) and (7), and (7) with attrition weights, for clerks."""
    mc = pd.read_parquet(DATA / "clerk_matched.parquet")
    mc["both_wages"] = mc["in_earn_sample_0"].astype(bool) & mc["in_earn_sample_1"].astype(bool)
    mc["both_clerk"] = mc["occupation_0"].eq("clerk") & mc["occupation_1"].eq("clerk")
    mc = add_ipw(dc, mc, ["clerk"])
    blocks = []
    for (a, b), title in zip(PERIODS, ["A. Dube and Kaplan's sample", "B. Expanded sample"]):
        dp, mp = in_period(dc, mc, a, b)
        # Accounting and bookkeeping services are the clerks' contractor industry.
        res = [model1(dp, "clerk"), model5(dp, "clerk", "accounting"),
               model7(mp, "clerk"), model7(mp, "clerk", "w_ipw")]
        blocks.append(("%s, %d--%d" % (title, a, b), block(res, KEYS)))
    header = [r" & (1) & (5) & (7) & (7) \\",
              r" & Cross section & Industry controls & Switchers & Switchers, IPW \\"]
    return wrap("Main wage regressions for bookkeeping, accounting and auditing clerks",
                "tab:clerk_main", "lcccc", header, panels(blocks, 5),
                r"Models (1), (5) and (7) for bookkeeping, accounting and auditing clerks; "
                r"the last column adds attrition weights. Standard errors clustered by "
                r"survey month (by year in column (5)) in parentheses.")


# --------------------------------------------------------------------- selection checks
SEL_PANELS = ["A. Original sample, 1983--2000", "B. Expanded sample, 1983--2024"]


def selection_ipw(d, m):
    """Model (7) with the change in outsourcing split into in -> out and out -> in moves,
    with and without attrition weights; 'Pooled' is model (7) itself."""
    m = add_ipw(d, m, [o for o, _ in OCCS])
    split_x = ["g01", "g10"] + R7_X[1:]
    blocks = []
    for (a, b), title in zip(PERIODS, SEL_PANELS):
        _, mp = in_period(d, m, a, b)
        lines = []
        for occ, name in OCCS:
            for wlab, w in [("CPS weight", WEIGHT_PANEL), (r"CPS weight $\times$ IPW", "w_ipw")]:
                pr = pairs7(mp, occ, w)
                pool = fit(pr, "d_lnwage", R7_X, w, prefix="d_")["outsourced"]
                pr["g01"] = pr["d_outsourced"].eq(1).astype(float)
                pr["g10"] = pr["d_outsourced"].eq(-1).astype(float)
                bs, V, se, _ = wareg(pr, "d_lnwage", split_x, weight=w)
                cells = [pool, (bs["g01"], se["g01"]), (bs["g10"], se["g10"]),
                         lincom(bs, V, {"g01": 1.0, "g10": 1.0})]
                lines += [r"%s & %s & %s & %s & %s & %s \\"
                          % (name, wlab, *[coef(*c) for c in cells]),
                          r" &  & %s & %s & %s & %s \\" % tuple(par(c[1]) for c in cells)]
        blocks.append((title, lines))
    notes = (r"Model (7) switchers. In $\to$ out and out $\to$ in replace the change in "
             r"outsourcing with move indicators; Sum is zero under a pure job effect. IPW "
             r"rows reweight by the inverse probability of being matched. Standard errors "
             r"clustered by survey month in parentheses.")
    return wrap("Symmetry of switchers, with and without attrition weights", "tab:ipw",
                "llcccc", [r"Occupation & Weights & Pooled & In $\to$ out & Out $\to$ in & Sum \\"],
                panels(blocks, 6), notes)


def oster_fit(e):
    """Short (outsourced with state x year effects) and full (model (1)) regressions on the
    log real wage: model (1)'s coefficients, but R2 does not count inflation as explained."""
    bs, _, _, rs = areg_w(e, "lnwage", ["outsourced"], WEIGHT_XS)
    bf, _, _, rf = areg_w(e, "lnwage", BASE_X, WEIGHT_XS)
    return bs["outsourced"], rs, bf["outsourced"], rf


def oster_delta(b0, r0, b1, r1, rmax):
    """Oster's linear approximation: beta* at delta = 1, and delta*."""
    if r1 - r0 <= 0:
        return np.nan, np.nan
    adj = (b0 - b1) * (rmax - r1) / (r1 - r0)
    return b1 - adj, (b1 / adj if adj != 0 else np.inf)


def selection_oster(d, reps=200, seed=20261128):
    """Oster (2019) coefficient stability, with a cluster bootstrap (by survey month) of
    delta*; the draws run occupation by occupation, period by period."""
    rng = np.random.default_rng(seed)
    lines = {p: [] for p in PERIODS}
    for occ, name in OCCS:
        for a, b in PERIODS:
            e = xs_sample(d[d.year.between(a, b)], occ)
            e = e.dropna(subset=["lnwage_nom", "lnwage"] + BASE_X + [WEIGHT_XS, "state_year", "ym"])
            e = e.reset_index(drop=True)
            b0, r0, b1, r1 = oster_fit(e)
            bstar, dstar = oster_delta(b0, r0, b1, r1, min(1.0, 1.3 * r1))
            ds = []
            months = e["ym"].unique()
            idx = {mo: np.flatnonzero(e["ym"].to_numpy() == mo) for mo in months}
            for _ in range(reps):
                pick = rng.choice(months, size=len(months), replace=True)
                rb = e.iloc[np.concatenate([idx[mo] for mo in pick])]
                try:
                    q0, s0, q1, s1 = oster_fit(rb)
                    dd = oster_delta(q0, s0, q1, s1, min(1.0, 1.3 * s1))[1]
                    if np.isfinite(dd):
                        ds.append(dd)
                except Exception:               # a failed draw is skipped
                    pass
            pgt = float((np.array(ds) > 1).mean())
            cells = [("%.3f", b0), ("%.3f", b1), ("%.3f", r1), ("%.3f", bstar),
                     ("%.2f", dstar), ("%.2f", pgt)]
            lines[a, b].append(name + " & " + " & ".join("$" + f % v + "$" for f, v in cells)
                               + r" \\")
    notes = (r"Model (1) on log real wages. $\mathring{\beta}$: state $\times$ year effects "
             r"only; $\tilde{\beta}$ and $\tilde{R}$: coefficient and $R^{2}$ with all controls. $\beta^{*}$: bias-adjusted "
             r"coefficient at $\delta=1$ and $R_{\max}=1.3\tilde{R}$. $\delta^{*}$: selection "
             r"on unobservables that sets the coefficient to zero; $\Pr(\delta^{*}>1)$ from a "
             r"bootstrap clustered by survey month.")
    header = [r"Occupation & $\mathring{\beta}$ & $\tilde{\beta}$ & $\tilde{R}$ "
              r"& $\beta^{*}$ & $\delta^{*}$ & $\Pr(\delta^{*}>1)$ \\"]
    return wrap("Oster (2019) coefficient stability", "tab:oster", "lcccccc", header,
                panels(list(zip(SEL_PANELS, lines.values())), 7), notes, sig=None)


# --------------------------------------------------------------------- part-time by reason
# Marital status (m/u) x youngest own child: under 6 (c), 6-17 (s), none under 18 (n).
FAM_GROUPS = [("mc", "Married, child under 6"), ("ms", "Married, youngest child 6--17"),
              ("mn", "Married, no child under 18"), ("uc", "Unmarried, child under 6"),
              ("us", "Unmarried, youngest child 6--17")]
FAM_OMIT = "un"                     # omitted: unmarried, no child under 18
CTRL = [x for x in BASE_X if x not in ("outsourced", "female")]
MIN_OUT = 30        # fewest contract workers in a group behind a reported cell


def family_sample(d, occ, a, b):
    """Women in model (1)'s sample whose marital status and child recodes are recorded
    (1984-1993 and November 1999 on), with the family group (fam), the FAM_GROUPS dummies
    and their interactions with outsourced, and the part-time-for-economic-reasons
    (invol_pt) and non-economic-reasons (vol_pt) outcomes.  Women with no child under 6
    are split by ownchild (children under 18).  Both child recodes are family-level before
    1994 (the reference person's children; ownchild is blank outside primary families, and
    those women are dropped) and blank, filled with 0, for members other than the
    reference person and spouse from November 1999 to 2009."""
    s = xs_sample(d[d.year.between(a, b)], occ)
    s = s[s.female.eq(1) & s.child05.notna() & s.married.notna()
          & (s.child05.gt(0) | s.ownchild.notna())].copy()
    s = s.dropna(subset=["lnwage_nom", "earnwt", "state_year", "ym"] + CTRL + ["outsourced"])
    s["fam"] = (s.married.map({1: "m", 0: "u"})
                + np.select([s.child05.gt(0), s.ownchild.gt(0)], ["c", "s"], "n"))
    for g, _ in FAM_GROUPS:
        s["g_" + g] = s.fam.eq(g).astype(float)
        s["o_" + g] = s["outsourced"] * s["g_" + g]
    pt, why = s["parttime"], s["pt_reason"]
    # Part-timers with no recorded reason are missing, not zero.
    known = pt.eq(0) | why.isin(["econ", "nonecon"])
    s["invol_pt"] = (pt.eq(1) & why.eq("econ")).astype(float).where(known & pt.notna())
    s["vol_pt"] = (pt.eq(1) & why.eq("nonecon")).astype(float).where(known & pt.notna())
    return s


def ptreason_model(s, y):
    """LPM of y on outsourced, the family groups and their interactions with outsourced,
    and model (1)'s controls less part-time; contract cells with fewer than MIN_OUT
    contract workers in the group are None (blank)."""
    s = s.dropna(subset=[y])
    keys = ["outsourced"] + ["g_" + g for g, _ in FAM_GROUPS] + ["o_" + g for g, _ in FAM_GROUPS]
    b, se, n, _ = areg_w(s, y, keys + [c for c in CTRL if c != "parttime"], "earnwt")
    out = {k: (b.get(k, np.nan), se.get(k, np.nan)) for k in keys}
    for key, g in [("outsourced", FAM_OMIT)] + [("o_" + g, g) for g, _ in FAM_GROUPS]:
        if s.loc[s.fam.eq(g), "outsourced"].sum() < MIN_OUT:
            out[key] = None
    out["n"] = n
    return out


def family_ptreason(dc):
    fam = pd.read_parquet(DATA / "family_panel.parquet")
    occs = [("clerk", "Bookkeeping clerks", dc), ("janitor", "Janitors", fam),
            ("guard", "Guards", fam)]
    res = {"invol_pt": [], "vol_pt": []}
    for occ, _, src in occs:
        for p in PERIODS:
            s = family_sample(src, occ, *p)
            for y in res:
                res[y].append(ptreason_model(s, y))
    rows = ([("outsourced", "Outsourced")] + [("g_" + g, lab) for g, lab in FAM_GROUPS]
            + [("o_" + g, r"Outsourced $\times$ " + lab[0].lower() + lab[1:])
               for g, lab in FAM_GROUPS])
    body = panels([("A. Dependent variable: part-time for economic reasons",
                    block(res["invol_pt"], rows, r2=False)),
                   ("B. Dependent variable: part-time for non-economic reasons",
                    block(res["vol_pt"], rows, r2=False))], 7)
    notes = (r"Women. Linear probability models of working part-time (under 30 hours) for "
             r"economic (panel A) or non-economic (panel B) reasons, with model (1)'s "
             r"controls. Omitted group: unmarried, no child under 18; blank if fewer than %d "
             r"contract workers. Child status for unmarried women is unobserved before 1999 "
             r"and noisy until 2010. Standard errors clustered by survey month in "
             r"parentheses." % MIN_OUT)
    return wrap("Linear probability models of part-time work for economic and non-economic "
                "reasons: women", "tab:family_ptreason", "lcccccc",
                occ_header([nm for _, nm, _ in occs]), body, notes, small=True)


# --------------------------------------------------------------------- family controls
def family_controls(dc):
    """Model (1) by occupation and sex with dummies for married and a child under 6 added,
    in the years the CPS records both (1984-1993 and November 1999 on)."""
    fam = pd.read_parquet(DATA / "family_panel.parquet")
    occs = [("clerk", "Bookkeeping clerks", dc), ("janitor", "Janitors", fam),
            ("guard", "Guards", fam)]
    xs = ["outsourced", "married", "kid05"] + CTRL
    blocks = []
    for (a, b), title in zip(PERIODS, ["A. Dube and Kaplan's sample", "B. Expanded sample"]):
        res = []
        for occ, _, src in occs:
            s = xs_sample(src[src.year.between(a, b)], occ)
            s = s[s.child05.notna() & s.married.notna()].copy()
            s["kid05"] = s.child05.gt(0).astype(float)
            for fem in (0, 1):
                f = s[s.female.eq(fem)].dropna(subset=["lnwage_nom", "earnwt", "state_year",
                                                       "ym"] + xs)
                bb, se, n, r2 = areg_w(f, "lnwage_nom", xs, WEIGHT_XS)
                res.append({k: (bb[k], se[k]) for k in xs[:3]} | dict(n=n, r2=r2))
        blocks.append(("%s, %d--%d" % (title, a, b),
                       block(res, [("outsourced", "Outsourced"), ("married", "Married"),
                                   ("kid05", "Child under 6")])))
    header = [" & " + " & ".join(r"\multicolumn{2}{c}{%s}" % nm for _, nm, _ in occs) + r" \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
              " & " + " & ".join(["Men & Women"] * len(occs)) + r" \\"]
    return wrap("Model (1) with marital and parental status", "tab:family_controls",
                "lcccccc", header, panels(blocks, 7),
                r"Model (1) by sex, adding married and child-under-6 dummies, in the years "
                r"the CPS records them (1984--1993 and from November 1999). Standard errors "
                r"clustered by survey month in parentheses.")


# --------------------------------------------------------------------- figures
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#6b6a64", "#e6e5e0", "#fcfcfb"
# Stata navy (janitors), cranberry (guards) and dark green (clerks).
COLOR = {"janitor": "#1a476f", "guard": "#c10534", "clerk": "#006400"}


def canvas(size):
    """A figure on the page colour with Dube & Kaplan's years shaded."""
    plt.rcParams.update({"font.size": 10, "font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=size, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axvspan(1982.5, 2000.5, color=GRID, alpha=0.6, lw=0, zorder=0)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("wrote output/%s" % name)


def wstats(x, w):
    """Weighted mean and the variance of the mean from Kish's effective sample size."""
    m = np.average(x, weights=w)
    v = np.average((x - m) ** 2, weights=w)
    return m, v / (w.sum() ** 2 / (w ** 2).sum())


def raw_gap(d):
    """In-house minus contract mean log hourly rate by year, no controls."""
    rows = []
    for occ, _ in OCCS:
        s = d[(d.occupation == occ) & d.in_earn_sample & d.hourly.eq(1)
              & d.wage_nom.gt(0) & d.earnwt.gt(0)]
        s = s.assign(lw=np.log(s.wage_nom))
        for y, g in s.groupby("year"):
            o, i = g[g.outsourced == 1], g[g.outsourced == 0]
            mo, vo = wstats(o.lw.to_numpy(), o.earnwt.to_numpy())
            mi, vi = wstats(i.lw.to_numpy(), i.earnwt.to_numpy())
            rows.append(dict(occupation=occ, year=y, penalty=mi - mo, se=np.sqrt(vo + vi)))
    r = pd.DataFrame(rows)

    fig, ax = canvas((7.5, 4.2))
    ax.text(1983.2, 0.385, "Dube & Kaplan sample", ha="left", va="bottom",
            color=MUTED, fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8, zorder=1)
    for occ, name in OCCS:
        s = r[r.occupation == occ].sort_values("year")
        ax.fill_between(s.year, s.penalty - 1.96 * s.se, s.penalty + 1.96 * s.se,
                        color=COLOR[occ], alpha=0.15, lw=0, zorder=2)
        ax.plot(s.year, s.penalty, color=COLOR[occ], lw=2, ls="-", zorder=3, label=name)
        last = s.iloc[-1]
        ax.text(last.year + 0.6, last.penalty, name, color=INK, va="center", fontsize=9)
    ax.set_xlim(1982.5, 2028)
    ax.set_ylim(-0.15, 0.42)
    ax.set_xticks(range(1985, 2025, 5))
    ax.set_ylabel("Contractor Wage Penalty (log points)", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, "raw_gap_1983_2024.png")


# Three-year periods that straddle neither the 1992 nor the 2001 code change.
BLOCKS = ([(y, y + 2) for y in range(1983, 1992, 3)]
          + [(y, y + 2) for y in range(1992, 2001, 3)]
          + [(y, min(y + 2, 2024)) for y in range(2001, 2025, 3)])


def lighten(hex_, f=0.3):
    """Blend a colour toward white by fraction f."""
    rgb = [int(hex_[k:k + 2], 16) for k in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(round(c + (255 - c) * f)) for c in rgb)


def penalty_by_gender(d, dc):
    """Model (1) by sex within three-year periods, plotted as minus the coefficient."""
    occs = [("janitor", "Janitors", d), ("guard", "Guards", d), ("clerk", "Bookkeeping clerks", dc)]
    X = [x for x in BASE_X if x != "female"]
    rows = []
    for occ, _, src in occs:
        s = src[(src.occupation == occ) & src.in_earn_sample.astype(bool) & src.hourly.eq(1)
                & src.wage_nom.gt(0) & src.earnwt.gt(0)].copy()
        s["lnwage_nom"] = np.log(s["wage_nom"])
        s["state_year"] = s["state"].astype(str) + "_" + s["year"].astype(str)
        for fem in (1, 0):
            for a, b in BLOCKS:
                g = s[s.year.between(a, b) & s.female.eq(fem)]
                if int(g.outsourced.sum()) < MIN_OUT:   # no period of male clerks reaches it
                    continue
                bb, _, _, _ = areg_w(g, "lnwage_nom", X, "earnwt")
                rows.append(dict(occupation=occ, female=fem, mid=(a + b) / 2,
                                 effect=bb["outsourced"]))
    r = pd.DataFrame(rows)

    fig, ax = canvas((9, 5.6))
    ax.axhline(0, color=MUTED, lw=1.0, zorder=1)
    handles = []
    for occ, name, _ in occs:
        for fem, sex in ((0, "men"), (1, "women")):
            s = r[(r.occupation == occ) & (r.female == fem)].sort_values("mid")
            if s.empty:
                continue
            # A period below the floor stays a gap rather than being bridged.
            s = s.set_index("mid").reindex(sorted(r.mid.unique())).reset_index()
            col = lighten(COLOR[occ]) if fem else COLOR[occ]
            h, = ax.plot(s.mid, -s.effect, "--" if fem else "-", color=col, lw=2,
                         marker="o" if fem else "s", ms=4.5, mec=SURFACE, mew=1.0,
                         zorder=3, label="%s, %s" % (name, sex))
            handles.append(h)
    ylo, yhi = ax.get_ylim()
    ax.text(1983.2, ylo + 0.008, "Dube & Kaplan sample", ha="left", va="bottom",
            color=MUTED, fontsize=8.5)
    ax.set_ylabel("Contractor Wage Penalty (log points)", color=INK)
    ax.set_xlim(1982.5, 2024.5)
    ax.set_xticks(range(1985, 2025, 5))
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08),
              ncol=3, frameon=False, fontsize=9.5, handlelength=3)
    fig.text(0.01, 0.005, "Positive = contractor workers paid less. Men solid, women "
             "dashed and lighter. Male bookkeeping clerks omitted: too few contract "
             "workers.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "penalty_by_gender.png")


# --------------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    d = pd.read_parquet(DATA / "dk2010_panel.parquet")
    m = pd.read_parquet(DATA / "dk2010_matched.parquet")
    dc = pd.read_parquet(DATA / "clerk_panel.parquet")
    write("table3_prepost.tex", table3_prepost(d, m))
    write("clerk_summary.tex", clerk_summary(dc))
    write("clerk_main.tex", clerk_main(dc))
    write("selection_ipw.tex", selection_ipw(d, m))
    write("selection_oster.tex", selection_oster(d))
    write("family_ptreason.tex", family_ptreason(dc))
    write("family_controls.tex", family_controls(dc))
    raw_gap(d)
    penalty_by_gender(d, dc)


if __name__ == "__main__":
    main()
