"""One command: python3 code/run_all.py <inputs folder> [--out <folder>]

Builds the employee-month panel from the firm's files and estimates equation 1 for Table 1,
columns 1 to 3 (column 1 is the main number). Our code, written from the paper; never run on the
authors' data. Columns 2 and 3 run only when the relevance file (the classifier's output) is present.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402
import settings as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    notes = {}
    with_quality = os.path.exists(os.path.join(a.inputs, S.FILES["relevance"]))
    sample = P.build_sample(a.inputs, notes)
    panel = P.query_counts(a.inputs, sample, notes, with_quality)
    panel = P.drop_singletons(panel, notes)
    notes["employee-months in estimation"] = len(panel)

    cols = [("y1", "(1) monthly number of queries")]
    if with_quality:
        cols += [("y2", "(2) repeated or off-task queries"), ("y3", "(3) non-repeated work-related queries")]
    else:
        notes["columns 2 and 3"] = "not run: no relevance file (classifier output) in the inputs folder"
    res = {}
    for y, label in cols:
        r = P.twfe(panel, y)
        r["label"] = label
        r["pct_of_base"] = r["beta"] / r["mean_y"]
        r["pct_bases"] = P.pct_base(panel, y)
        res[y] = r

    with open(os.path.join(a.out, "estimates.json"), "w") as f:
        json.dump({"estimates": res, "notes": notes}, f, indent=1, default=str)
    with open(os.path.join(a.out, "table1.tsv"), "w") as f:
        f.write("column\tbeta\tse\tN\tclusters\tmean_y\tbeta_over_mean\n")
        for y, r in res.items():
            f.write(f"{r['label']}\t{r['beta']:.6f}\t{r['se']:.6f}\t{r['N']}\t{r['G']}\t{r['mean_y']:.4f}\t{r['pct_of_base']:.4f}\n")
    with open(os.path.join(a.out, "sample_notes.tsv"), "w") as f:
        for k, v in notes.items():
            f.write(f"{k}\t{v}\n")
    r = res["y1"]
    print(f"Table 1 col 1: beta {r['beta']:.4f} (SE {r['se']:.4f}), N {r['N']}, clusters {r['G']}, "
          f"mean {r['mean_y']:.3f}, beta/mean {r['pct_of_base']:.4f}")
    for k, v in notes.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
