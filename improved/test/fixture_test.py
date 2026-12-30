"""A small hand-made fixture with known answers, for the cases the large made-up files do not hold.

python3 test/fixture_test.py <code folder>     prints a JSON list of [ok, check, ours, expected]

Added at the second check. The large made-up files have no employee who moves between branches and no
uncounted query that repeats a counted one, and the base of the percent effect was not checked. This
fixture holds: an employee who moves from a never-switching branch to a switching one, a hire, a leaver
with a stray query after the exit, a singleton, a branch that is small by non-production staff but not by
all staff, headquarters, the AI department, production workers, a query at the last second of a month,
exact repeats, an uncounted query that the next counted query repeats, an uncounted off-task query and a
blank label. Every expected value is written by hand from the construction, not by the code's rules.
No number here is a result of the study.
"""
import json
import os
import subprocess
import sys
import tempfile

import pandas as pd

M = [f"2025-{m:02d}" for m in range(3, 13)]


def write_fixture(d):
    per, ql = [], []
    expected = {}  # (employee, month) -> [branch, D, y1, y2]
    switch = {"BA": "2025-07", "BB": "", "BC": "2025-09", "BS": "", "HQ01": ""}

    def D(b, m):
        return 1.0 if switch[b] and m >= switch[b] else 0.0

    def emp(e, b, months, dept="Sales", fam="non-production"):
        for m in months:
            per.append((e, m, b, dept, fam))

    def query(e, stamp, text, flag=1, cat="clearly_work_related"):
        ql.append([e, stamp, text, flag, cat])

    # filler: 30 non-production employees in each of BA, BB, BC, all months; (i + t) mod 4 counted queries
    for b in ["BA", "BB", "BC"]:
        for i in range(30):
            e = f"F{b}{i:02d}"
            emp(e, b, M)
            for t, m in enumerate(M):
                k = (i + t + (1 if b == "BB" else 0)) % 4 + (3 if D(b, m) == 0 else 0)
                for j in range(k):
                    query(e, f"{m}-1{j} 10:00:00", f"{e}-{m}-{j}")
                query(e, f"{m}-20 11:00:00", f"{e}-{m}-u", flag=0, cat="personal_or_off_task")
                expected[(e, m)] = [b, D(b, m), k, 0]
    # BS: 20 non-production and 40 production employees: small by non-production staff only
    for i in range(20):
        emp(f"FBS{i:02d}", "BS", M)
        query(f"FBS{i:02d}", "2025-05-03 09:00:00", "s")
    for i in range(40):
        emp(f"PBS{i:02d}", "BS", M, dept="Production", fam="production")
    # headquarters, AI department, production workers in BA: all excluded
    for i in range(5):
        emp(f"HQ{i}", "HQ01", M)
        query(f"HQ{i}", "2025-08-03 09:00:00", "h")
    for i in range(2):
        emp(f"AI{i}", "BA", M, dept="AI")
        query(f"AI{i}", "2025-08-03 09:00:00", "ai")
    for i in range(10):
        emp(f"PBA{i}", "BA", M, dept="Production", fam="production")
        query(f"PBA{i}", "2025-08-03 09:00:00", "p")
    # mover: BB (never switches) from March to August, BA (switched in July) from September
    emp("MOV", "BB", M[:6])
    emp("MOV", "BA", M[6:])
    for t, m in enumerate(M):
        query("MOV", f"{m}-05 09:00:00", "m" + m)
        expected[("MOV", m)] = ["BB" if t < 6 else "BA", 0.0 if t < 6 else 1.0, 1, 0]
    # hire in June in BA, with a counted query in May before the hire (not used)
    emp("HIRE", "BA", M[3:])
    query("HIRE", "2025-05-20 09:00:00", "early")
    for m in M[3:]:
        query("HIRE", f"{m}-07 09:00:00", "h" + m)
        query("HIRE", f"{m}-08 09:00:00", "h2" + m)
        expected[("HIRE", m)] = ["BA", D("BA", m), 2, 0]
    # leaver: BC March to May, with a stray counted query in July (not used)
    emp("LEAVE", "BC", M[:3])
    for m in M[:3]:
        expected[("LEAVE", m)] = ["BC", 0.0, 0, 0]
    query("LEAVE", "2025-07-02 09:15:00", "stray")
    # singleton: one month in BB (dropped)
    emp("SING", "BB", ["2025-10"])
    query("SING", "2025-10-03 09:00:00", "x")
    # repeats in BA
    emp("REP", "BA", M)
    for m in M:
        expected[("REP", m)] = ["BA", D("BA", m), 0, 0]
    query("REP", "2025-07-31 23:59:59", "a")                                      # July, not a repeat in August
    expected[("REP", "2025-07")] = ["BA", 1.0, 1, 0]
    query("REP", "2025-08-03 09:00:00", "dup", flag=0, cat="personal_or_off_task")  # uncounted
    query("REP", "2025-08-04 09:00:00", "dup")                                    # counted; repeats only an uncounted query
    query("REP", "2025-08-05 09:00:00", "a")
    query("REP", "2025-08-06 09:00:00", "a")                                      # repeat
    query("REP", "2025-08-07 09:00:00", "b", cat="personal_or_off_task")          # off-task
    query("REP", "2025-08-08 09:00:00", "c", flag=0, cat="personal_or_off_task")  # uncounted off-task
    expected[("REP", "2025-08")] = ["BA", 1.0, 4, 2]
    query("REP", "2025-09-02 09:00:00", "z", cat="")                              # blank label: not off-task
    expected[("REP", "2025-09")] = ["BA", 1.0, 1, 0]

    pd.DataFrame(per, columns=["employee_id", "month", "branch_id", "department", "job_family"]).to_csv(
        os.path.join(d, "personnel_monthly.csv"), index=False)
    pd.DataFrame({"branch_id": list(switch), "is_headquarters": [1 if b == "HQ01" else 0 for b in switch]}).to_csv(
        os.path.join(d, "branches.csv"), index=False)
    pd.DataFrame({"branch_id": list(switch), "switch_month": list(switch.values())}).to_csv(
        os.path.join(d, "branch_rollout.csv"), index=False)
    q = pd.DataFrame(ql, columns=["employee_id", "submitted_at", "query_text", "compliance_counted", "cat"])
    q = q.sort_values("submitted_at", kind="mergesort").reset_index(drop=True)
    q.insert(0, "query_id", [f"Q{i:06d}" for i in range(1, len(q) + 1)])
    q.drop(columns="cat").to_csv(os.path.join(d, "query_log.csv.gz"), index=False, compression="gzip")
    q[["query_id", "cat"]].rename(columns={"cat": "work_relevance_category"}).to_csv(
        os.path.join(d, "query_relevance.csv.gz"), index=False, compression="gzip")
    return expected


def main(code_dir):
    code_dir = os.path.abspath(code_dir)
    tmp = tempfile.mkdtemp(prefix="fix4986-")
    exp = write_fixture(tmp)
    sys.path.insert(0, code_dir)
    import pipeline as P
    import settings as S
    out = []

    def add(name, ours, target, ok):
        out.append([bool(ok), name, str(ours), str(target)])

    notes = {}
    sample = P.build_sample(tmp, notes)
    panel = P.drop_singletons(P.query_counts(tmp, sample, notes, True), notes)
    add("fixture: small branches dropped = BS only", notes.get("small branches dropped"), "BS(20)",
        notes.get("small branches dropped") == "BS(20)")
    got = {(r.employee_id, r.month): [r.branch_id, r.lower_target, r.y1, r.y2] for r in panel.itertuples()}
    add("fixture: employee-months = those made eligible (mover, hire, leaver kept; singleton, HQ, AI, production, BS out)",
        len(got), len(exp), set(got) == set(exp))
    for what, k in [("branch", 0), ("LowerTarget", 1), ("column 1 count", 2), ("column 2 count", 3)]:
        bad = [key for key in exp if key in got and got[key][k] != exp[key][k]]
        add(f"fixture: {what} of every employee-month", f"{len(bad)} wrong {bad[:2]}", "0 wrong", not bad)
    add("fixture: mover in BA from September is treated, in BB before is not",
        [got.get(("MOV", m), [None, None])[1] for m in M], [0.0] * 6 + [1.0] * 4,
        [got.get(("MOV", m), [None, None])[1] for m in M] == [0.0] * 6 + [1.0] * 4)
    # the percent effect and the small-sample factor, through the one command
    o = os.path.join(tmp, "out")
    p = subprocess.run([sys.executable, os.path.join(code_dir, "run_all.py"), tmp, "--out", o],
                       capture_output=True, text=True)
    if p.returncode != 0:
        add("fixture: run_all runs", p.stderr.strip()[-200:], "runs", False)
    else:
        r = json.load(open(os.path.join(o, "estimates.json")))["estimates"]["y1"]
        mean = sum(v[2] for v in exp.values()) / len(exp)
        add("fixture: base of the percent effect = mean of column 1 over the estimation sample",
            f"{r['beta'] / r['pct_of_base']:.6f}", f"{mean:.6f}", abs(r["beta"] / r["pct_of_base"] - mean) < 1e-9)
        ne = len({k[0] for k in exp})
        k_exp = 1 + 9 + 1 + (ne - 1)  # the mover makes employee effects non-nested in branches: counted
        add("fixture: K of the small-sample factor counts employee effects (a mover)", int(r["K"]), k_exp, int(r["K"]) == k_exp)
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
