"""A second, separate computation of Table 1 columns 1 to 3 on the same input files.

python3 test/independent_twfe.py <inputs folder> <out json>

It shares no code with code/: its own reading of the files, its own sample rules (from log/frozen.txt),
counts by value_counts, repetition by cumcount, and an exact estimator: within-employee demeaning,
explicit month dummies, OLS by least squares on 10 regressors, and the full cluster sandwich by branch
(CR1, reghdfe's K with employee effects nested in branches).
"""
import json
import sys

import numpy as np
import pandas as pd

MONTHS = [f"2025-{m:02d}" for m in range(3, 13)]


def main(folder, out):
    per = pd.read_csv(f"{folder}/personnel_monthly.csv", dtype=str)
    br = pd.read_csv(f"{folder}/branches.csv", dtype=str)
    ro = pd.read_csv(f"{folder}/branch_rollout.csv", dtype=str, keep_default_na=False)
    per = per[per.month.isin(MONTHS)]
    hq = br.loc[br.is_headquarters == "1", "branch_id"].tolist()
    per = per.query("branch_id not in @hq and department != 'AI' and job_family == 'non-production'")
    nb = per.drop_duplicates(["branch_id", "employee_id"]).branch_id.value_counts()
    per = per[per.branch_id.isin(nb[nb >= 30].index)]
    swm = dict(zip(ro.branch_id, ro.switch_month))
    per = per.assign(D=[1.0 if swm[b] and m >= swm[b] else 0.0 for b, m in zip(per.branch_id, per.month)])

    q = pd.read_csv(f"{folder}/query_log.csv.gz", dtype=str, usecols=["query_id", "employee_id", "submitted_at", "query_text", "compliance_counted"])
    q = q[q.compliance_counted.astype(int) == 1]
    q["month"] = q.submitted_at.str.slice(0, 7)
    rel = pd.read_csv(f"{folder}/query_relevance.csv.gz", dtype=str)
    q = q.merge(rel, on="query_id", how="left")
    q = q.sort_values(["submitted_at", "query_id"])
    q["nth"] = q.groupby(["employee_id", "month", "query_text"]).cumcount()
    q["low"] = (q.nth > 0) | (q.work_relevance_category == "personal_or_off_task")
    key = list(zip(q.employee_id, q.month))
    tot = pd.Series(1, index=pd.MultiIndex.from_tuples(key)).groupby(level=[0, 1]).sum()
    low = pd.Series(q.low.values.astype(int), index=pd.MultiIndex.from_tuples(key)).groupby(level=[0, 1]).sum()
    idx = list(zip(per.employee_id, per.month))
    per = per.assign(y1=tot.reindex(idx).fillna(0).values, y2=low.reindex(idx).fillna(0).values)
    per["y3"] = per.y1 - per.y2

    cnt = per.employee_id.map(per.employee_id.value_counts())
    per = per[cnt > 1].reset_index(drop=True)

    res = {}
    Mdum = pd.get_dummies(per.month).astype(float).values[:, 1:]
    for y in ["y1", "y2", "y3"]:
        X = np.column_stack([per.D.values, Mdum])
        Z = np.column_stack([per[y].values, X])
        Zd = Z - pd.DataFrame(Z).groupby(per.employee_id.values).transform("mean").values
        yd, Xd = Zd[:, 0], Zd[:, 1:]
        b, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
        e = yd - Xd @ b
        XtXi = np.linalg.inv(Xd.T @ Xd)
        meat = np.zeros((Xd.shape[1],) * 2)
        for _, ix in pd.Series(range(len(per))).groupby(per.branch_id.values):
            s = Xd[ix.values].T @ e[ix.values]
            meat += np.outer(s, s)
        G = per.branch_id.nunique()
        N = len(per)
        K = Xd.shape[1] + 1
        V = G / (G - 1) * (N - 1) / (N - K) * XtXi @ meat @ XtXi
        res[y] = {"beta": float(b[0]), "se": float(np.sqrt(V[0, 0])), "N": N, "G": G, "mean_y": float(per[y].mean())}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
