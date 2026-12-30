# When Less Is More (Gong, Hou, Li, Pu and Yao, 2026): code written from the paper

Code of the census project, from the firm's query log and monthly personnel roster to Table 1, columns 1 to 3, tested on made-up files only.
The report is [../IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md).

- `code/run_all.py`: the one command; `code/pipeline.py`: sample, counts, fixed-effects estimate; `code/settings.py`: every open choice as a switch.
- `code/classify_queries.py`: the classifier step, behind one argument, with no model call; `code/classifier_prompt.txt`: a placeholder for the prompt of Appendix B.6.
- `test/`: the generator of made-up files, a second computation, a hand-made fixture, the checks with planted errors, the printed targets and the comparison script.
- `log/frozen.txt`: the frozen note, written before any run. `out/`: checks, choices and outputs on the made-up files (not results of the study).
