# Improvement report: When Less Is More (code for the effect of a lower AI usage target)

| | |
|---|---|
| Study | When Less Is More: Managing AI Adoption with Adaptive Incentive Design |
| Authors | Jie Gong, Jiayi Hou, Jin Li, Fei Pu and Xinjue Yao, 2026 |
| Version used | arXiv 2609.32859 version 1, 26 September 2026 (title page dated 29 September 2026), https://arxiv.org/abs/2609.32859 |
| Census score before | 2 of 6: method described in detail (the logs of queries and the personnel records of one company, with the sample, the exclusions and a regression with fixed effects stated); no code or data published |
| Census score after | 3 of 6: code written from the paper, from the firm's records to the main estimate, tested on made-up files; mark "our code, never run on the authors' data" |
| Date | 29 December 2026 |
| Done by | Claude Opus 5.5, under the census project's improvement protocol |
| Cost | 6.88 dollars at API list prices: 2.95 for the searches, the code and its checks and 3.93 for the second check and this repository |

## 1. Summary
The authors published no code and no data, and the firm's records are private. This repository adds code, written from the paper, that goes from the firm's query log and monthly personnel roster to the main estimate of Table 1, column 1 (the effect of lowering the monthly target from 200 to 100 queries on the number of queries per employee-month), and to columns 2 and 3. The code was tested only on made-up files, so it has never produced a number of the study: no number printed in the paper is reproduced here.

## 2. What the authors published
The paper only. Searched on 29 December 2026: the arXiv page (version 1 has no code or data link and no ancillary files; there is no version 2), the working-paper pages of Jin Li and Jie Gong (each lists the paper with a PDF only), GitHub repository search (no result) and DataCite (no candidate). The census reading of 25 December 2026 had already searched the authors' research center, code and data archives and the web, with no code or data found. The paper has no data availability statement.

## 3. What was improved
`code/` holds the chain. It reads the firm's monthly roster and keeps non-production employees outside headquarters and the AI department, in branches with at least 30 non-production employees (section 3.1). It counts each employee's queries in each month from the query log, using the platform's own compliance flag, and gives zero to months with no query. It sets the lower-target indicator from each branch's switch month, and estimates equation 1 with employee and month fixed effects and standard errors clustered by branch. Columns 2 and 3 split the counted queries into repeated or off-task queries and the rest, from the text of the queries and the classifier's output.

`code/classify_queries.py` is the classifier step of Appendix B. The prompt is the authors' text and is not in this repository: the user pastes the system prompt printed in Appendix B.6 (pages A25 and A26) into `code/classifier_prompt.txt`, and the step stops while that file holds its placeholder. It calls no language model. The classifier's labels are an input file.

`test/` holds the generator of made-up files, a second computation written apart from the code, the checks, the planted errors, the printed targets and a script that compares a real run with Table 1.

## 4. How it was checked
All checks ran on made-up files shaped like the records the paper describes: 46 branches plus headquarters, four small branches, production workers, an AI department, turnover, the rollout counts of Figure A1, about 4 million logged queries with timestamps, text, a compliance flag and a few blank labels. The checks:
- The number of employee-months used equals the number the generator made eligible (43,880 on the made-up files, 43,990 before employees with a single month are dropped).
- A second computation, written apart from the code, builds its own panel from the same files and estimates the model exactly (demeaning within employee, explicit month dummies, a full cluster sandwich). Coefficients agree to better than 0.000005 and standard errors to a relative gap below one in a million, for columns 1 to 3.
- The column 1 coefficient lies within 3 standard errors of the effect planted in the made-up data.
- Nine planted errors were each applied to a copy of the code. Each one failed at least one check: treatment one month late, treatment one month early, branch in place of employee fixed effects, clustering by employee, headquarters kept, small branches kept, production workers kept, the AI department kept, and all logged queries counted in place of the compliance-counted ones.
- The run stops with a message when the compliance flag is missing.
- A run from a clean copy gave the same outputs.
These checks were run by the builder. A second check by a separate agent then:
- wrote its own short program for column 1 from the paper and the frozen note, before reading this code, and ran it on the same made-up files: the coefficient, standard error, number of observations and mean agree to every printed digit;
- planted nine errors of its own. Five passed the builder's checks: an employee who moves branch keeping the first branch's timing (the made-up files had no such employee), the base of the percent effect taken from untreated months, from the months before July, or from the panel before single-month employees are dropped (the percent effect was not checked), and repeats looked up among uncounted queries (the made-up files had no such repeat);
- added a small hand-made fixture with known answers (an employee who moves branch, a hire, a leaver, a single-month employee, a branch small only by non-production staff, repeats of uncounted queries, a blank label) and checks of the mean and the percent effect. All eighteen planted errors now fail at least one check;
- changed the classifier step so that it no longer reads the paper's text (see section 3) and added two switches for open choices (section 6). The main computation and its outputs on the made-up files did not change.

## 5. What it does not do
It gives no number of the study: the firm's records are private, and made-up data mean nothing. It does not classify queries: the classifier's few-shot examples are not printed in full and no model was called. It does not build column 4 (log sales of sales employees in eight branches), the event study, or the robustness tables. It does not say what makes a query count on the firm's platform; that is the firm's flag.

## 6. Choices the paper does not state
Each is a named switch in `code/settings.py`, listed with its place in the paper in `out/choices.tsv`. The ones that could matter: the rule that makes a query count (taken from the platform's flag, never set by us); whether the switch month is treated (yes, as July switchers are said to switch immediately); how the small branches are counted; whether employees with a single month are dropped (yes, as Stata's reghdfe does by default; this changes the number of observations, not the coefficient); the small-sample factor of the clustered standard errors (switch `SE_DOF`: the default follows Stata's reghdfe; counting every employee effect, as Stata's areg does, raises the standard error by about 6 percent on the made-up files, enough to change its printed digits); the branch of an employee who moves (the roster's branch each month; one such employee makes the reghdfe rule count every employee effect too); whether a repeat may repeat an uncounted query (switch `REPEAT_LOOKUP`, default no); the base of the "30 percent" (the mean of the outcome over the estimation sample); and how a blank classifier label is treated.

## 7. How to get the data
The query logs, personnel records and branch rollout dates belong to the firm, which the paper names only by a pseudonym. No access route is stated in the paper. This repository holds no data. The expected files and columns are listed in `code/settings.py` and in the frozen note in `log/`.

## 8. How to run it
Python 3.11 with numpy (1.26) and pandas (2.2). From the folder `improved/`, with the firm's files in one folder:
`python3 code/run_all.py <inputs folder> --out out` writes `out/table1.tsv`, then `python3 test/compare_to_paper.py out` compares it with Table 1.
On made-up files: `python3 test/make_fake.py test/fake` then `python3 test/run_tests.py test/fake out` (about 15 minutes). The classifier step, once its prompt file is filled: `python3 code/classify_queries.py <query log> --out <folder>` (it writes sample requests and calls no model).

## 9. Files
`code/` (settings, pipeline, run_all, classifier step, placeholder for the classifier prompt), `test/` (generator, second computation, hand-made fixture, checks with planted errors, targets, comparison), `log/` (frozen note written before any run, logs of the generator and of the tests), `out/` (checks, choices, and the outputs of the code and of the second computation on the made-up files; they are not results of the study), `inputs/` (what the inputs are; no data). All of these are in `improved/`. There is no `original/` folder: the authors published no code.
