"""Checks on made-up files, then planted errors that must fail them.

python3 test/run_tests.py <made-up inputs folder> <out folder>

1. Runs code/run_all.py and test/independent_twfe.py on the made-up files; compares them with each other and
   with the generator's own truth (fake_truth.json). Writes <out>/checks.txt.
2. Copies code/ to a temporary folder once per planted error, changes one line, runs it, and records which
   checks fail. An error that passes every check is a FAILED TEST of the test suite.
3. Checks the stop when the compliance flag column is missing.
Added at the second check: test/fixture_test.py (a hand-made fixture with a mover, a hire, a leaver, a singleton, a
branch small only by non-production staff, repeats of uncounted queries; run on the clean code and on every planted
error), checks of the mean and the percent effect against the separate computation, nine more planted errors, and the
stop of the classifier step while its prompt file holds the placeholder.
No number here is a result of the study.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "code")
ENV = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
           NUMEXPR_MAX_THREADS="2", POLARS_MAX_THREADS="2")

PLANTS = [
    ("a1 timing one month late (switch month untreated)", "settings.py",
     "TREAT_FROM_SWITCH_MONTH = True", "TREAT_FROM_SWITCH_MONTH = False"),
    ("a2 timing one month early", "pipeline.py",
     'sw = per[C["branch_id"]].map(ro)',
     'sw = per[C["branch_id"]].map(ro).map(lambda s: s if pd.isna(s) else f"2025-{int(s[5:]) - 1:02d}")'),
    ("b  wrong fixed effects (branch in place of employee)", "pipeline.py",
     'emp = pd.factorize(panel["employee_id"])[0]', 'emp = pd.factorize(panel["branch_id"])[0]'),
    ("c  clustering by employee in place of branch", "pipeline.py",
     'cl = pd.factorize(panel["branch_id"])[0]', 'cl = pd.factorize(panel["employee_id"])[0]'),
    ("d1 headquarters kept", "pipeline.py",
     'keep = ~per[C["branch_id"]].isin(hq)', 'keep = per[C["branch_id"]].notna()'),
    ("d2 small branches kept", "settings.py", "SMALL_BRANCH_MIN = 30", "SMALL_BRANCH_MIN = 0"),
    ("d3 production workers kept", "pipeline.py",
     'k3 = per[C["job_family"]] == S.NON_PRODUCTION', 'k3 = per[C["job_family"]].notna()'),
    ("d4 AI department kept", "pipeline.py",
     'k2 = per[C["department"]] != S.AI_DEPARTMENT', 'k2 = per[C["department"]].notna()'),
    ("e  all logged queries counted, not the compliance-counted ones", "pipeline.py",
     'q = q[q[C["counted_flag"]] == "1"]', 'q = q'),
    # planted at the second check
    ("m1 an employee who moves branch keeps the first branch's timing and cluster", [
        ("pipeline.py", 'sw = per[C["branch_id"]].map(ro)',
         'per[C["branch_id"]] = per.groupby(C["employee_id"])[C["branch_id"]].transform("first"); sw = per[C["branch_id"]].map(ro)')]),
    ("m2 months before hire and after exit filled with zeros", [
        ("pipeline.py", 'notes["eligible employee-months before singletons"] = len(out)',
         'out = out.set_index(["employee_id", "month"]).reindex(pd.MultiIndex.from_product([out["employee_id"].unique(), S.PANEL_MONTHS], names=["employee_id", "month"])).reset_index(); '
         'out[["branch_id", "lower_target"]] = out.groupby("employee_id")[["branch_id", "lower_target"]].transform(lambda s: s.ffill().bfill()); '
         'notes["eligible employee-months before singletons"] = len(out)')]),
    ("m3 percent base taken from the untreated (control) employee-months", [
        ("run_all.py", 'r["pct_of_base"] = r["beta"] / r["mean_y"]',
         'r["pct_of_base"] = r["beta"] / P.pct_base(panel, y)["untreated_employee_months_mean"]')]),
    ("m4 percent base taken from the pre-July months of switching branches", [
        ("run_all.py", 'r["pct_of_base"] = r["beta"] / r["mean_y"]',
         'r["pct_of_base"] = r["beta"] / P.pct_base(panel, y)["pre_july_mean_ever_switching"]')]),
    ("m5 singletons kept", [("settings.py", "DROP_SINGLETONS = True", "DROP_SINGLETONS = False")]),
    ("m6 small branch counted by all its employees (production included)", [
        ("pipeline.py", "    per = per[keep]\n", "    per_all = per[~per[C['branch_id']].isin(hq)]\n    per = per[keep]\n"),
        ("pipeline.py", 'size = per.groupby(C["branch_id"])', 'size = per_all.groupby(C["branch_id"])')]),
    ("m7 column 2 counted over all logged queries (uncounted ones included)", [
        ("pipeline.py", 'q = q[q[C["counted_flag"]] == "1"]', 'q["cnt"] = (q[C["counted_flag"]] == "1").astype(int)'),
        ("pipeline.py", 'y1=("low", "size")', 'y1=("cnt", "sum")')]),
    ("m8 percent base taken over the panel before singletons are dropped", [
        ("run_all.py", "panel = P.drop_singletons(panel, notes)", "full = panel; panel = P.drop_singletons(panel, notes)"),
        ("run_all.py", 'r["pct_of_base"] = r["beta"] / r["mean_y"]', 'r["pct_of_base"] = r["beta"] / full[y].mean()')]),
    ("m9 repeats looked up against uncounted queries too, while the frozen default is counted ones only", [
        ("settings.py", 'REPEAT_LOOKUP = "counted"', 'REPEAT_LOOKUP = "all_logged"')]),
]


def run_pipeline(code_dir, inputs, out):
    p = subprocess.run([sys.executable, os.path.join(code_dir, "run_all.py"), inputs, "--out", out],
                       capture_output=True, text=True, env=ENV)
    if p.returncode != 0:
        return None, p.stdout + p.stderr
    return json.load(open(os.path.join(out, "estimates.json"))), p.stdout


def extra_checks(code_dir):
    """The hand-made fixture (test/fixture_test.py), run on the given code folder."""
    p = subprocess.run([sys.executable, os.path.join(HERE, "fixture_test.py"), code_dir], capture_output=True, text=True, env=ENV)
    if p.returncode != 0:
        return [(False, "fixture: the code runs on the fixture", (p.stderr.strip().splitlines() or ["?"])[-1], "runs")]
    return [tuple(r) for r in json.loads(p.stdout.strip().splitlines()[-1])]


def checks(est, ind, truth):
    E, N = est["estimates"], est["notes"]
    out = []

    def add(name, ours, target, ok):
        out.append((ok, name, ours, target))
    add("N in estimation = eligible employee-months by construction", E["y1"]["N"], truth["eligible_after_singletons"],
        E["y1"]["N"] == truth["eligible_after_singletons"])
    add("N before singletons = eligible by construction", N["eligible employee-months before singletons"],
        truth["eligible_before_singletons"], N["eligible employee-months before singletons"] == truth["eligible_before_singletons"])
    add("small branches dropped = the four made small", N["small branches dropped"].count("(") ,
        len(truth["small_branches"]), all(b in N["small branches dropped"] for b in truth["small_branches"])
        and N["small branches dropped"].count("(") == len(truth["small_branches"]))
    for y in ["y1", "y2", "y3"]:
        if y not in E:
            add(f"{y} present", "absent", "present", False)
            continue
        d = abs(E[y]["beta"] - ind[y]["beta"])
        add(f"{y} coefficient: ours against the separate computation (gap)", f"{E[y]['beta']:.6f} vs {ind[y]['beta']:.6f}",
            "gap < 5e-6", d < 5e-6)
        r = abs(E[y]["se"] / ind[y]["se"] - 1)
        add(f"{y} clustered SE: ours against the separate computation (relative gap)", f"{E[y]['se']:.6f} vs {ind[y]['se']:.6f}",
            "rel. gap < 1e-6", r < 1e-6)
        add(f"{y} N: ours against the separate computation", E[y]["N"], ind[y]["N"], E[y]["N"] == ind[y]["N"])
    b, s = E["y1"]["beta"], E["y1"]["se"]
    add("y1 mean of the outcome: ours against the separate computation", f"{E['y1']['mean_y']:.6f}",
        f"{ind['y1']['mean_y']:.6f}", abs(E["y1"]["mean_y"] - ind["y1"]["mean_y"]) < 1e-9)
    pct_ind = ind["y1"]["beta"] / ind["y1"]["mean_y"]
    add("y1 percent effect: ours against coefficient / estimation-sample mean of the separate computation",
        f"{E['y1']['pct_of_base']:.6f}", f"{pct_ind:.6f}", abs(E["y1"]["pct_of_base"] - pct_ind) < 1e-6)
    add("y1 coefficient within 3 SE of the effect planted in the made-up panel", f"{b:.4f} (SE {s:.4f})",
        f"{truth['planted_effect_counted']:.4f}", abs(b - truth["planted_effect_counted"]) < 3 * s)
    if "y2" in E:
        add("columns 2 + 3 = column 1 (identity)", f"{E['y2']['beta'] + E['y3']['beta']:.6f}", f"{b:.6f}",
            abs(E["y2"]["beta"] + E["y3"]["beta"] - b) < 1e-6)
    add("clusters = 42 branches", E["y1"]["G"], 42, E["y1"]["G"] == 42)
    return out


def fmt(rows):
    return "\n".join(f"{'PASS' if ok else 'FAIL'}\t{n}\tours {o}\ttarget {t}" for ok, n, o, t in rows)


def main(inputs, outdir):
    os.makedirs(outdir, exist_ok=True)
    truth = json.load(open(os.path.join(inputs, "fake_truth.json")))
    ind_path = os.path.join(outdir, "independent.json")
    subprocess.run([sys.executable, os.path.join(HERE, "independent_twfe.py"), inputs, ind_path],
                   check=True, capture_output=True, env=ENV)
    ind = json.load(open(ind_path))
    est, log = run_pipeline(CODE, inputs, os.path.join(outdir, "clean"))
    if est is None:
        sys.exit("pipeline failed on the made-up files:\n" + log)
    rows = checks(est, ind, truth) + extra_checks(CODE)
    lines = ["MADE-UP DATA (test/fake, seed %d). These checks test the code; no number here is a result of the study." % truth["seed"],
             "", "1. Clean run", fmt(rows), "", "2. Planted errors (each must fail at least one check)"]
    suite_ok = all(ok for ok, *_ in rows)
    for plant in PLANTS:
        name, edits = (plant[0], [plant[1:]]) if len(plant) == 4 else plant
        tmp = tempfile.mkdtemp(prefix="plant4986-")
        cdir = os.path.join(tmp, "code")
        shutil.copytree(CODE, cdir, ignore=shutil.ignore_patterns("__pycache__"))
        for fname, old, new in edits:
            path = os.path.join(cdir, fname)
            src = open(path).read()
            assert src.count(old) == 1, f"plant '{name}': line not found once in {fname}"
            open(path, "w").write(src.replace(old, new))
        e, plog = run_pipeline(cdir, inputs, os.path.join(tmp, "out"))
        if e is None:
            failed = ["pipeline stopped: " + plog.strip().splitlines()[-1]]
        else:
            failed = [n for ok, n, *_ in checks(e, ind, truth) if not ok]
            b1 = e["estimates"]["y1"]
        failed += [n for ok, n, *_ in extra_checks(cdir) if not ok]
        caught = len(failed) > 0
        suite_ok &= caught
        extra = f" (coef {b1['beta']:.4f}, SE {b1['se']:.4f}, N {b1['N']})" if e is not None else ""
        lines.append(f"{'CAUGHT' if caught else 'MISSED'}\t{name}{extra}\tfailed checks: {len(failed)}: " + " | ".join(failed))
        shutil.rmtree(tmp)

    # 3. the stop when the platform's compliance flag is missing
    tmp = tempfile.mkdtemp(prefix="flag4986-")
    for f in ["personnel_monthly.csv", "branches.csv", "branch_rollout.csv"]:
        shutil.copy(os.path.join(inputs, f), tmp)
    import pandas as pd
    q = pd.read_csv(os.path.join(inputs, "query_log.csv.gz"), nrows=2000).drop(columns=["compliance_counted"])
    q.to_csv(os.path.join(tmp, "query_log.csv.gz"), index=False, compression="gzip")
    e, plog = run_pipeline(CODE, tmp, os.path.join(tmp, "out"))
    stopped = e is None and "compliance-counted" in plog
    suite_ok &= stopped
    lines += ["", "3. Missing compliance flag", f"{'PASS' if stopped else 'FAIL'}\tthe run stops and names the platform's flag when the column is missing"]
    shutil.rmtree(tmp)
    # 4. the classifier step stops while its prompt file holds the placeholder (no text of the authors here)
    tmp = tempfile.mkdtemp(prefix="prompt4986-")
    p = subprocess.run([sys.executable, os.path.join(CODE, "classify_queries.py"), os.path.join(inputs, "query_log.csv.gz"),
                        "--out", tmp], capture_output=True, text=True, env=ENV)
    stopped = p.returncode != 0 and "placeholder" in p.stderr and not os.listdir(tmp)
    suite_ok &= stopped
    lines += ["", "4. Classifier prompt file", f"{'PASS' if stopped else 'FAIL'}\tthe classifier step stops and writes nothing while code/classifier_prompt.txt holds its placeholder"]
    shutil.rmtree(tmp)
    lines += ["", "SUITE " + ("PASSED: clean run passes every check, every planted error is caught" if suite_ok else "FAILED")]
    txt = "\n".join(lines) + "\n"
    open(os.path.join(outdir, "checks.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
