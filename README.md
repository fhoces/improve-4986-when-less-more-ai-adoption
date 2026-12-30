# Improvement of "When Less Is More: Managing AI Adoption with Adaptive Incentive Design" (Gong, Hou, Li, Pu and Yao)

arXiv 2609.32859, version 1 (title page dated September 29, 2026).

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, from the firm's query log and monthly personnel roster to the main estimate of Table 1 (column 1, the effect of lowering
the monthly usage target from 200 to 100 queries), with columns 2 and 3. It was tested only on made-up files and has never been run on the
authors' data, so it reproduces no number of the paper. Everything is in `improved/`. It holds none of the authors' materials and no input data.

## Where to get the original materials

- **The paper**: https://arxiv.org/abs/2609.32859. The authors published no code and no data for it. Section 2 of the report lists the places
  searched.
- **The firm's records** (query log with the platform's compliance flag, monthly personnel roster, branch list, the month each branch switched
  to the 100-query target, and the classifier's labels for columns 2 and 3): private. The paper names the firm only by a pseudonym and states
  no access route. The expected files and columns are in `improved/code/settings.py` and `improved/inputs/README.txt`.
- **The classifier prompt** (only for the classifier step): printed in Appendix B.6 of the paper, pages A25 and A26. Paste it into
  `improved/code/classifier_prompt.txt`; the step stops until that file is filled.

## Running

Python 3.11 with numpy and pandas. From `improved/`:

    python3 code/run_all.py <folder with the firm's files> --out out    # Table 1, columns 1 to 3
    python3 test/compare_to_paper.py out                                # compares out/table1.tsv with Table 1
    python3 test/make_fake.py test/fake                                 # made-up files (seed 4986)
    python3 test/run_tests.py test/fake out                             # checks and planted errors, about 15 minutes

Every choice the paper does not settle is a switch in `improved/code/settings.py`, listed with its place in the paper in `improved/out/choices.tsv`.
