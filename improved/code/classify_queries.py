"""The work-relevance classifier of Appendix B.6, behind one argument. It calls no model.

python3 code/classify_queries.py <query log> --out <folder> [--prompt code/classifier_prompt.txt] [--model NAME]

The system prompt is the authors' text and is not in this repository. The user pastes it into
code/classifier_prompt.txt (Appendix B.6 of the paper, pages A25 and A26); the step stops while that
file still holds its placeholder. The paper's prompt is an English translation of a Chinese prompt,
with few-shot examples (Table B5) that are not printed in full, so this step cannot give the authors'
labels. It writes the requests for the first queries, with the prompt named by its file and sha256
(never copied), then stops: this code makes no model call. The pipeline reads the classifier's
output as an input file (query_id, work_relevance_category).
"""
import argparse
import hashlib
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def read_prompt(path):
    if not os.path.exists(path):
        sys.exit(f"STOP: prompt file {path} not found; paste the system prompt of Appendix B.6 (pages A25 and A26) into it")
    t = open(path, encoding="utf-8").read()
    if t.startswith("PASTE HERE") or not t.strip():
        sys.exit("STOP: code/classifier_prompt.txt still holds its placeholder; paste the system prompt of the "
                 "paper's Appendix B.6 (pages A25 and A26) first")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query_log")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default=os.path.join(HERE, "classifier_prompt.txt"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    prompt = read_prompt(a.prompt)
    os.makedirs(a.out, exist_ok=True)
    sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    q = pd.read_csv(a.query_log, nrows=a.n, dtype=str)
    reqs = [{"system": f"<the prompt file, sha256 {sha}>",
             "user": {"message": m, "job_context": "<position, branch, department, line of business from the roster>"}}
            for m in q["query_text"]]
    with open(os.path.join(a.out, "classifier_requests_sample.json"), "w") as f:
        json.dump(reqs, f, ensure_ascii=False, indent=1)
    if a.model is None:
        print("no model given: sample requests written; no classification made")
    else:
        print(f"model '{a.model}' named, but this code makes no model call; no classification made")


if __name__ == "__main__":
    main()
