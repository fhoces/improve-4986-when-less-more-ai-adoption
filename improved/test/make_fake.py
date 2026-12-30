"""Made-up files shaped like the firm's records as the paper describes them. NOT DATA OF THE STUDY.

python3 test/make_fake.py <out folder> [--seed 4986]

Shape taken from the paper's description only (section 2.3, section 3.1, Figure A1): a monthly roster of
non-production and production employees in 46 branches plus headquarters (with an AI department), four
branches with fewer than 30 non-production employees, the others with at least 80, turnover (so the panel
is unbalanced and has singletons), a query log with timestamps, text and the platform's compliance flag,
a classifier output with a few blanks, and the branch rollout of the 100 target with the monthly counts of
Figure A1 (19, 2, 3, 0, 2, 1 switching from July to December; 15 never). Usage parameters are ours; no
number printed in the paper as a result is used here.

Besides the inputs it writes fake_truth.json: the eligible employee-months by construction and the effect
planted in the made-up panel (mean of the two potential outcomes' difference over treated employee-months),
for the tests only.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

MONTHS = ["2025-03", "2025-04", "2025-05", "2025-06", "2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12"]
DAYS = [31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
ROLLOUT_COUNTS = {"2025-07": 19, "2025-08": 2, "2025-09": 3, "2025-10": 0, "2025-11": 2, "2025-12": 1, None: 15}
NP_DEPTS = ["Sales", "R&D", "Finance", "HR", "Admin", "Quality", "Marketing", "Regulatory"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=4986)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    # ---------- branches ----------
    codes = rng.choice(np.arange(100, 999), 46, replace=False)
    branches = [f"BR{c}" for c in codes]
    small = branches[:4]
    regular = branches[4:]
    np_size = {b: int(rng.integers(12, 28)) for b in small}
    np_size.update({b: 80 + int(round(rng.lognormal(np.log(18), 0.9))) for b in regular})
    np_size["HQ01"] = 380
    br = pd.DataFrame({"branch_id": ["HQ01"] + branches, "is_headquarters": [1] + [0] * 46,
                       "region": ["Head office"] + list(rng.choice(["North", "East", "South", "West", "Central"], 46))})

    # rollout: Figure A1 counts over the 42 regular branches, random assignment; small branches also switch
    order = list(rng.permutation(regular))
    switch = {}
    for m, k in ROLLOUT_COUNTS.items():
        for _ in range(k):
            switch[order.pop()] = m
    for b in small:
        switch[b] = rng.choice(["2025-07", "2025-09", None])
    switch["HQ01"] = None  # headquarters appears in the firm's rollout list, never switched
    ro = pd.DataFrame({"branch_id": list(switch), "switch_month": [switch[b] or "" for b in switch]})
    ro = ro.sample(frac=1, random_state=a.seed).reset_index(drop=True)

    # ---------- roster with turnover ----------
    rows = []
    next_id = iter(rng.permutation(np.arange(100000, 999999))[:40000])

    def new_emp(branch, dept, fam, start_idx):
        return {"employee_id": f"E{next(next_id)}", "branch_id": branch, "department": dept, "job_family": fam,
                "start": start_idx, "female": int(rng.random() < 0.51),
                "birth_year": int(rng.integers(1965, 2002)),
                "education_years": "" if rng.random() < 0.03 else int(rng.choice([12, 15, 16, 16, 16, 19, 22])),
                "hire_date": "" if rng.random() < 0.01 else
                f"{int(rng.integers(2005, 2025))}-{int(rng.integers(1, 13)):02d}-{int(rng.integers(1, 29)):02d}"}

    emps = []
    for b in ["HQ01"] + branches:
        for _ in range(np_size[b]):
            dept = "AI" if (b == "HQ01" and rng.random() < 0.15) else str(rng.choice(NP_DEPTS))
            emps.append(new_emp(b, dept, "non-production", 0))
        if b != "HQ01":
            if rng.random() < 0.3:  # a few AI-department staff posted in branches
                for _ in range(int(rng.integers(1, 4))):
                    emps.append(new_emp(b, "AI", "non-production", 0))
            for _ in range(int(np_size[b] * rng.uniform(0.6, 1.4))):
                emps.append(new_emp(b, "Production", "production", 0))
    # monthly exits (about 1.5 percent) replaced by hires in the same branch and job
    active = list(range(len(emps)))
    for e in emps:
        e["end"] = len(MONTHS) - 1
    for t in range(len(MONTHS)):
        for i in list(active):
            if t > 0 and rng.random() < 0.015:
                emps[i]["end"] = t - 1
                active.remove(i)
                h = new_emp(emps[i]["branch_id"], emps[i]["department"], emps[i]["job_family"], t)
                h["end"] = len(MONTHS) - 1
                emps.append(h)
                active.append(len(emps) - 1)
    for e in emps:
        for t in range(e["start"], e["end"] + 1):
            rows.append((e["employee_id"], MONTHS[t], t, e["branch_id"], e["department"], e["job_family"],
                         e["female"], e["birth_year"], e["education_years"], e["hire_date"]))
    per = pd.DataFrame(rows, columns=["employee_id", "month", "t", "branch_id", "department", "job_family",
                                      "female", "birth_year", "education_years", "hire_date"])
    per["position"] = np.where(rng.random(len(per)) < 0.13, "Manager", "Staff")

    # ---------- usage per employee-month ----------
    n = len(per)
    emp_codes, emp_idx = np.unique(per["employee_id"], return_inverse=True)
    lam_emp = rng.gamma(1.3, 22.0, len(emp_codes))          # organic need of each employee
    complier_emp = rng.random(len(emp_codes)) < 0.8           # meets the target when using the tool
    br_codes, br_idx = np.unique(per["branch_id"], return_inverse=True)
    shock = rng.normal(0, 0.07, (len(br_codes), len(MONTHS)))  # branch-month shock to use
    base_use = np.array([0.15, 0.48, 0.55, 0.60, 0.62, 0.62, 0.62, 0.62, 0.62, 0.62])
    t = per["t"].values
    p_use = np.clip(base_use[t] + shock[br_idx, t], 0.02, 0.98)
    fam = per["job_family"].values
    dept = per["department"].values
    is_np = fam == "non-production"
    p_use = np.where(is_np, p_use, 0.08)
    user = rng.random(n) < p_use
    lam = lam_emp[emp_idx] * np.where(dept == "AI", 4.0, 1.0) * np.where(is_np, 1.0, 0.2)
    organic = np.where(user, rng.poisson(lam), 0)

    sw = per["branch_id"].map(dict(zip(ro["branch_id"], ro["switch_month"]))).fillna("").values
    treated = (sw != "") & (per["month"].values >= np.where(sw == "", "9999", sw))
    mandated = is_np & (t >= 1)
    overshoot = np.where(rng.random(n) < 0.5, 0, rng.poisson(9, n))
    gamer = user & complier_emp[emp_idx] & mandated

    def counted_under(target):
        return np.where(gamer, np.maximum(organic, target + overshoot), organic)

    y200 = counted_under(200)
    y100 = counted_under(100)
    counted = np.where(treated & mandated, y100, y200)
    gaming = counted - organic
    uncounted = rng.binomial(gaming, 0.12) + rng.binomial(organic, 0.02)
    # stray queries logged in a month after the employee left (not on the roster)
    per["counted"], per["organic"], per["gaming"], per["uncounted"] = counted, organic, gaming, uncounted

    # ---------- query log ----------
    rep = np.repeat
    em = per[["employee_id", "month", "t"]].to_numpy()
    parts = []

    def block(kind, k, flag):
        idx = rep(np.arange(n), k)
        return pd.DataFrame({"row": idx, "kind": kind, "flag": flag})

    parts.append(block("organic", organic, 1))
    parts.append(block("gaming", gaming, 1))
    parts.append(block("uncounted", uncounted, 0))
    q = pd.concat(parts, ignore_index=True)
    m = len(q)
    row = q["row"].values
    kind = q["kind"].values
    tt = t[row]
    days = np.array(DAYS)[tt]
    late = rng.beta(1.0, 3.0, m)
    day = np.where(kind == "gaming", days - np.floor(late * days), 1 + np.floor(rng.random(m) * days)).astype(int)
    day = np.clip(day, 1, days)
    sec = rng.integers(8 * 3600, 20 * 3600, m)
    start = np.array([np.datetime64(mm + "-01") for mm in MONTHS])
    stamp = start[tt] + (day - 1).astype("timedelta64[D]") + sec.astype("timedelta64[s]")
    q["submitted_at"] = np.char.replace(np.datetime_as_string(stamp, unit="s").astype(str), "T", " ")

    u = rng.random(m)
    num = rng.integers(0, 10**9, m).astype(str)
    cat = np.empty(m, dtype=object)
    text = np.empty(m, dtype=object)
    org = kind == "organic"
    w = org & (u < 0.93)
    g = org & (u >= 0.93) & (u < 0.97)
    p = org & (u >= 0.97)
    text[w], cat[w] = np.char.add("w", num[w]), "clearly_work_related"
    text[g], cat[g] = np.char.add("g", num[g]), "generic_or_weakly_work_related"
    text[p], cat[p] = np.char.add("p", num[p]), "personal_or_off_task"
    gm = kind == "gaming"
    r = gm & (u < 0.55)   # trivial prompts repeated within the month
    o = gm & (u >= 0.55) & (u < 0.85)
    k = gm & (u >= 0.85)
    emp_month = np.char.add(np.char.add(em[row, 0].astype(str), "-"), em[row, 1].astype(str))
    text[r] = np.char.add(np.char.add("hi-", emp_month[r]), np.char.add("-", rng.integers(0, 6, m)[r].astype(str)))
    cat[r] = np.where(rng.random(r.sum()) < 0.5, "personal_or_off_task", "generic_or_weakly_work_related")
    text[o], cat[o] = np.char.add("p", num[o]), "personal_or_off_task"
    text[k], cat[k] = np.char.add("g", num[k]), "generic_or_weakly_work_related"
    un = kind == "uncounted"
    text[un] = np.char.add("x", num[un])
    cat[un] = np.where(rng.random(un.sum()) < 0.5, "personal_or_off_task", "clearly_work_related")
    blank = rng.random(m) < 0.006
    cat[blank] = None
    q["query_text"], q["category"] = text, cat
    q["employee_id"] = em[row, 0]
    q["compliance_counted"] = q["flag"]
    q["channel"] = np.where(rng.random(m) < 0.7, "desktop", "mobile")

    # strays: a few queries of leavers dated in the month after they left
    leavers = [e for e in emps if e["end"] < len(MONTHS) - 1][:60]
    stray = pd.DataFrame({
        "employee_id": [e["employee_id"] for e in leavers],
        "submitted_at": [f"{MONTHS[e['end'] + 1]}-02 09:15:00" for e in leavers],
        "query_text": [f"w{i}" for i in range(len(leavers))], "category": "clearly_work_related",
        "compliance_counted": 1, "channel": "desktop"})
    q = pd.concat([q[stray.columns], stray], ignore_index=True)
    q = q.sort_values("submitted_at", kind="mergesort").reset_index(drop=True)
    q.insert(0, "query_id", [f"Q{i:08d}" for i in range(1, len(q) + 1)])

    q[["query_id", "employee_id", "submitted_at", "query_text", "compliance_counted", "channel"]].to_csv(
        os.path.join(a.out, "query_log.csv.gz"), index=False, compression="gzip")
    q[["query_id", "category"]].rename(columns={"category": "work_relevance_category"}).to_csv(
        os.path.join(a.out, "query_relevance.csv.gz"), index=False, compression="gzip")
    per[["employee_id", "month", "branch_id", "department", "job_family", "position", "female", "birth_year",
         "education_years", "hire_date"]].to_csv(os.path.join(a.out, "personnel_monthly.csv"), index=False)
    br.to_csv(os.path.join(a.out, "branches.csv"), index=False)
    ro.to_csv(os.path.join(a.out, "branch_rollout.csv"), index=False)

    # ---------- truth for the tests (by construction, not by the pipeline's rules) ----------
    elig = (per["branch_id"].isin(regular) & (per["department"] != "AI") & (per["job_family"] == "non-production")).values
    nmonths = per[elig].groupby("employee_id")["month"].transform("size")
    keep = elig.copy()
    keep[np.where(elig)[0][(nmonths == 1).values]] = False
    tr = keep & treated
    truth = {"eligible_before_singletons": int(elig.sum()), "eligible_after_singletons": int(keep.sum()),
             "planted_effect_counted": float(np.mean(y100[tr] - y200[tr])),
             "treated_employee_months": int(tr.sum()), "small_branches": small, "query_rows": int(len(q)),
             "seed": a.seed}
    with open(os.path.join(a.out, "fake_truth.json"), "w") as f:
        json.dump(truth, f, indent=1)
    print(json.dumps(truth))


if __name__ == "__main__":
    main()
