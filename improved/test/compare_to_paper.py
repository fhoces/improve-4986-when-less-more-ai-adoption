"""For whoever runs code/run_all.py on the firm's records: compare out/table1.tsv with the printed Table 1.

python3 test/compare_to_paper.py <out folder>

Match rule (log/frozen.txt): within 4 percent in levels and the same direction, AND rounding to the printed
digits (the numbers have few digits and the band would pass wrong variants). N is the first gate.
On made-up files the result means nothing.
"""
import csv
import os
import sys

out = sys.argv[1]
ours = {r["column"]: r for r in csv.DictReader(open(os.path.join(out, "table1.tsv")), delimiter="\t")}
key = {"beta": "beta", "se": "se", "N": "N", "beta_over_mean": "beta_over_mean"}
for t in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "targets.tsv")), delimiter="\t"):
    r = ours.get(t["column"])
    if r is None:
        print(f"ABSENT\t{t['column']} {t['quantity']}")
        continue
    o, p, d = float(r[key[t["quantity"]]]), float(t["printed"]), int(t["decimals"])
    if t["quantity"] == "N":
        ok = int(o) == int(p)
    else:
        ok = abs(o - p) <= 0.04 * abs(p) and o * p > 0 and round(o, d) == round(p, d)
    print(f"{'MATCH' if ok else 'MISS'}\t{t['column']} {t['quantity']}\tours {o:.{max(d, 0)}f}\tprinted {t['printed']}\t{t['place']}")
