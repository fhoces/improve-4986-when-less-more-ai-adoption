"""From the firm's query log and monthly personnel roster to Table 1, columns 1 to 3.

Our code, written from the paper; never run on the authors' data.
Section 3.1 (data and sample), section 3.2 (equation 1), Table 1 and its notes (page 19).
"""
import os
import sys

import numpy as np
import pandas as pd

import settings as S


def stop(msg):
    sys.exit("STOP: " + msg)


def read_input(folder, key, required_cols):
    path = os.path.join(folder, S.FILES[key])
    if not os.path.exists(path):
        stop(f"input '{key}' missing: expected {S.FILES[key]} in the inputs folder (see log/frozen.txt)")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        stop(f"input '{key}' lacks column(s) {missing}; set their names in code/settings.py COL")
    return df


def build_sample(folder, notes):
    """Eligible employee-months (section 3.1, page 8) with branch and LowerTarget."""
    C = S.COL
    per = read_input(folder, "personnel", [C["employee_id"], C["month"], C["branch_id"], C["department"], C["job_family"]])
    br = read_input(folder, "branches", [C["branch_id"], C["is_hq"]])
    ro = read_input(folder, "rollout", [C["branch_id"], C["switch_month"]])

    per = per[per[C["month"]].isin(S.PANEL_MONTHS)].copy()
    notes["roster rows in panel months"] = len(per)
    if per.duplicated([C["employee_id"], C["month"]]).any():
        stop("the roster has more than one row for an employee in a month")
    hq = set(br.loc[br[C["is_hq"]].astype(int) == 1, C["branch_id"]])
    unknown = set(per[C["branch_id"]]) - set(br[C["branch_id"]])
    if unknown:
        stop(f"roster branches not in the branch file: {sorted(unknown)[:5]}")

    keep = ~per[C["branch_id"]].isin(hq)
    notes["dropped: headquarters rows"] = int((~keep).sum())
    k2 = per[C["department"]] != S.AI_DEPARTMENT
    notes["dropped: AI department rows (outside headquarters)"] = int((keep & ~k2).sum())
    keep &= k2
    k3 = per[C["job_family"]] == S.NON_PRODUCTION
    notes["dropped: production rows (rest)"] = int((keep & ~k3).sum())
    keep &= k3
    per = per[keep]

    if S.SMALL_BRANCH_RULE != "distinct_ever":
        stop("unknown SMALL_BRANCH_RULE")
    size = per.groupby(C["branch_id"])[C["employee_id"]].nunique()
    small = sorted(size[size < S.SMALL_BRANCH_MIN].index)
    notes["small branches dropped"] = ";".join(f"{b}({size[b]})" for b in small)
    notes["smallest kept branch size"] = int(size[size >= S.SMALL_BRANCH_MIN].min())
    per = per[~per[C["branch_id"]].isin(small)]
    notes["branches in sample"] = per[C["branch_id"]].nunique()

    ro = ro.set_index(C["branch_id"])[C["switch_month"]]
    missing = set(per[C["branch_id"]]) - set(ro.index)
    if missing:
        stop(f"branches with no rollout row: {sorted(missing)[:5]}")
    sw = per[C["branch_id"]].map(ro)
    if S.TREAT_FROM_SWITCH_MONTH:
        treat = sw.notna() & (per[C["month"]] >= sw.fillna("9999-99"))
    else:
        treat = sw.notna() & (per[C["month"]] > sw.fillna("9999-99"))
    out = pd.DataFrame({
        "employee_id": per[C["employee_id"]].values,
        "month": per[C["month"]].values,
        "branch_id": per[C["branch_id"]].values,
        "lower_target": treat.astype(float).values,
    })
    notes["eligible employee-months before singletons"] = len(out)
    return out


def query_counts(folder, sample, notes, with_quality):
    """Counted queries per employee-month (column 1) and the split of columns 2 and 3."""
    C = S.COL
    cols = [C["query_id"], C["employee_id"], C["submitted_at"], C["counted_flag"]]
    if with_quality:
        cols.append(C["query_text"])
    path = os.path.join(folder, S.FILES["query_log"])
    if not os.path.exists(path):
        stop("input 'query_log' missing (see log/frozen.txt)")
    head = pd.read_csv(path, nrows=0).columns
    if C["counted_flag"] not in head:
        stop(f"the query log has no column '{C['counted_flag']}'. The paper's outcome is the platform's "
             "compliance-counted query measure (section 3.1) and its rule is not stated: supply the platform's "
             "flag; this code never counts all logged queries in its place")
    q = read_input(folder, "query_log", cols)
    notes["query rows in log"] = len(q)
    flag = q[C["counted_flag"]]
    if flag.isna().any() or not flag.isin(["0", "1"]).all():
        stop("the compliance flag must be 0 or 1 on every row")
    ts = pd.to_datetime(q[C["submitted_at"]], format="%Y-%m-%d %H:%M:%S")
    q["month"] = ts.dt.strftime("%Y-%m")
    q["ts"] = ts
    if S.REPEAT_LOOKUP not in ("counted", "all_logged"):
        stop("unknown REPEAT_LOOKUP")
    if with_quality and S.REPEAT_LOOKUP == "all_logged":
        q = q.sort_values([C["employee_id"], "month", "ts", C["query_id"]], kind="mergesort")
        q["rep_all"] = q.duplicated([C["employee_id"], "month", C["query_text"]], keep="first")
    q = q[q[C["counted_flag"]] == "1"]
    notes["counted query rows"] = len(q)

    key = sample[["employee_id", "month"]]
    q = q.rename(columns={C["employee_id"]: "employee_id"})
    q = q.merge(key, on=["employee_id", "month"], how="inner")
    notes["counted queries outside the eligible roster (not used)"] = notes["counted query rows"] - len(q)

    if with_quality:
        rel = read_input(folder, "relevance", [C["query_id"], C["category"]])
        rel = rel.rename(columns={C["query_id"]: "qid", C["category"]: "cat"})
        bad = set(rel["cat"].dropna()) - set(S.CATEGORY_LABELS)
        if bad:
            stop(f"unknown relevance categories {sorted(bad)}; set CATEGORY_LABELS in settings.py")
        q = q.merge(rel, left_on=C["query_id"], right_on="qid", how="left")
        notes["counted queries with blank category"] = int(q["cat"].isna().sum())
        if S.BLANK_RELEVANCE != "not_offtask":
            stop("unknown BLANK_RELEVANCE")
        text = q[C["query_text"]]
        if S.REPEAT_NORMALIZE != "none":
            stop("unknown REPEAT_NORMALIZE")
        q = q.assign(text=text).sort_values(["employee_id", "month", "ts", C["query_id"]], kind="mergesort")
        if S.REPEAT_LOOKUP == "counted":
            repeated = q.duplicated(["employee_id", "month", "text"], keep="first")
        else:
            repeated = q["rep_all"]
        low = repeated | (q["cat"] == S.OFFTASK_LABEL)
        q["low"] = low.astype(int)
    else:
        q["low"] = 0

    agg = q.groupby(["employee_id", "month"]).agg(y1=("low", "size"), y2=("low", "sum")).reset_index()
    panel = sample.merge(agg, on=["employee_id", "month"], how="left")
    panel[["y1", "y2"]] = panel[["y1", "y2"]].fillna(0).astype(float)
    panel["y3"] = panel["y1"] - panel["y2"]
    return panel


def drop_singletons(panel, notes):
    n = panel.groupby("employee_id")["month"].transform("size")
    notes["singleton employee-months dropped"] = int((n == 1).sum())
    if S.DROP_SINGLETONS:
        panel = panel[n > 1]
    return panel.reset_index(drop=True)


def demean_twoway(x, g1, g2, n1, n2):
    """Alternating projections: residual of x on two sets of dummies."""
    c1 = np.bincount(g1, minlength=n1)
    c2 = np.bincount(g2, minlength=n2)
    r = x.astype(float).copy()
    for it in range(S.FE_MAXITER):
        r -= (np.bincount(g1, r, n1) / c1)[g1]
        m2 = (np.bincount(g2, r, n2) / c2)[g2]
        r -= m2
        if np.max(np.abs(m2)) < S.FE_TOL * max(1.0, np.max(np.abs(x))):
            return r, it + 1
    stop("fixed effects did not converge")


def twfe(panel, yname):
    """Equation 1: y = employee FE + month FE + beta LowerTarget; CR1 SE clustered by branch."""
    emp = pd.factorize(panel["employee_id"])[0]
    mon = pd.factorize(panel["month"])[0]
    cl = pd.factorize(panel["branch_id"])[0]  # page 12: clustered at the branch level
    ne, nm, G = emp.max() + 1, mon.max() + 1, cl.max() + 1
    yt, it1 = demean_twoway(panel[yname].values, emp, mon, ne, nm)
    dt, it2 = demean_twoway(panel["lower_target"].values, emp, mon, ne, nm)
    beta = (dt @ yt) / (dt @ dt)
    e = yt - beta * dt
    score = np.bincount(cl, dt * e, G)
    N = len(panel)
    nested = (pd.Series(cl).groupby(emp).nunique() == 1).all()
    if S.SE_DOF not in ("reghdfe", "all_fe"):
        stop("unknown SE_DOF")
    count_emp = (not nested) or S.SE_DOF == "all_fe"
    K = 1 + (nm - 1) + 1 + (ne - 1 if count_emp else 0)
    q = G / (G - 1) * (N - 1) / (N - K)
    se = np.sqrt(q * (score @ score)) / (dt @ dt)
    return {"beta": beta, "se": se, "N": N, "G": int(G), "employees": int(ne), "months": int(nm),
            "employee_fe_nested_in_cluster": bool(nested), "K": K, "iterations": max(it1, it2),
            "mean_y": float(panel[yname].mean())}


def pct_base(panel, yname):
    """Diagnostics for the base of the '30%' (page 19); the default is the estimation-sample mean."""
    ever = panel.groupby("branch_id")["lower_target"].transform("max") == 1
    return {
        "estimation_sample_mean": float(panel[yname].mean()),
        "untreated_employee_months_mean": float(panel.loc[panel["lower_target"] == 0, yname].mean()),
        "pre_july_mean_ever_switching": float(panel.loc[ever & (panel["month"] < "2025-07"), yname].mean()),
    }
