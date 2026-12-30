"""Every open choice of the build, as a named switch, with its place in the paper.

Paper: Gong, Hou, Li, Pu and Yao (2026), "When Less Is More: Managing AI Adoption with Adaptive
Incentive Design", arXiv 2609.32859 version 1. Pages are those printed in the paper.
The full reasoning for each default is in log/frozen.txt and out/choices.tsv.
"""

# Input file names inside the inputs folder (CSV, gzip allowed).
FILES = {
    "query_log": "query_log.csv.gz",      # one row per query
    "personnel": "personnel_monthly.csv",  # one row per employee and month (roster)
    "branches": "branches.csv",            # branch_id, is_headquarters
    "rollout": "branch_rollout.csv",       # branch_id, switch_month (blank = never)
    "relevance": "query_relevance.csv.gz", # query_id, work_relevance_category (columns 2-3 only)
}

# Column names (point these at the firm's names without editing the code).
COL = {
    "query_id": "query_id",
    "employee_id": "employee_id",
    "submitted_at": "submitted_at",
    "query_text": "query_text",
    # The platform's own compliance flag (0/1). Section 3.1, page 8: "the platform's compliance-counted
    # query measure". What makes a query count is NOT stated in the paper, so this is a required input:
    # the run stops if the column is missing. There is no switch that counts all logged queries.
    "counted_flag": "compliance_counted",
    "month": "month",
    "branch_id": "branch_id",
    "department": "department",
    "job_family": "job_family",
    "is_hq": "is_headquarters",
    "switch_month": "switch_month",
    "category": "work_relevance_category",
}

# Section 3.1, page 8: the panel runs from March through December 2025.
PANEL_MONTHS = ["2025-03", "2025-04", "2025-05", "2025-06", "2025-07",
                "2025-08", "2025-09", "2025-10", "2025-11", "2025-12"]

# Section 3.1, page 8: exclusions.
AI_DEPARTMENT = "AI"                 # department value of the AI department
NON_PRODUCTION = "non-production"    # job_family value kept
SMALL_BRANCH_MIN = 30                # footnote 3: branches with fewer than 30 non-production employees dropped
SMALL_BRANCH_RULE = "distinct_ever"  # distinct non-production employees ever on the roster in the panel

# Equation 1, page 11: LowerTarget = 1 if the branch operates under the 100 target in month t.
# Page 7: July switchers are treated in July, so the switch month itself is treated.
TREAT_FROM_SWITCH_MONTH = True

# Stata reghdfe default (the paper names no software): drop employees with one observation.
DROP_SINGLETONS = True

# Page 12: standard errors clustered at the branch level. CR1 small-sample factor, reghdfe rule.
# K in G/(G-1) x (N-1)/(N-K). "reghdfe": D, the month effects and a constant; employee effects are counted only
# when they are not nested in branches (an employee seen in two branches). "all_fe": every employee effect is
# counted, as Stata's areg does; on made-up files it raises the SE by about 6 percent. The paper names no software.
SE_DOF = "reghdfe"
FE_TOL = 1e-13
FE_MAXITER = 10000

# Page 19: "a 30% decline relative to the sample mean". Default: mean of y over the estimation sample.
PCT_BASE = "estimation_sample_mean"

# Columns 2 and 3 (page 9 and Table 1 notes).
REPEAT_NORMALIZE = "none"              # exact duplicate of the text, no normalisation
# Page 9: a query is repeated when its text is the same as an earlier query of the same employee in that month. The paper does not say
# whether the earlier query must itself be counted. "counted": earlier counted queries only; "all_logged": any earlier
# logged query of the month, counted or not. The total of columns 2 and 3 is the counted queries either way.
REPEAT_LOOKUP = "counted"
BLANK_RELEVANCE = "not_offtask"        # a blank category stays in the total and is not off-task
OFFTASK_LABEL = "personal_or_off_task"  # Appendix B.6 output field value
CATEGORY_LABELS = ["clearly_work_related", "generic_or_weakly_work_related", "personal_or_off_task"]
