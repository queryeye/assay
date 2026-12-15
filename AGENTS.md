# Instructions for LLM agents

This file is for an LLM agent that runs Assay or summarizes its reports. The full guide is
[docs/for-llm-agents.md](docs/for-llm-agents.md) ([日本語](docs/for-llm-agents.ja.md)). The rules below are the short
version; follow them even if you read nothing else.

1. **A report shows only what its check measured.** `assay files` does not read weight values. From a files report
   alone you cannot say that the weights are the same as the base, or that the only differences are in templates and
   code. Read `results.claim_limits` in the report, and the "Weight comparison" item of the merged report.
2. **Each conclusion needs its own evidence.** "The weights are identical" needs an `assay shape` report with
   `results.diff.counts.changed == 0`, `only_in_base == 0` and `only_in_deriv == 0`. "The quantized version matches the
   full-precision version" needs an `assay quant static` report with verdict `pass`. Nothing in Assay shows that a model
   is "safe".
3. **A stopped run has no result.** Exit code 4, exit code 137 (killed, usually for memory), a `*.partial.json` or a
   `*.partial.jsonl` file: do not draw a conclusion from them, and do not present their numbers as the result. Say that
   the check did not complete.
4. **Quote, do not reword.** Give the verdict and the category in the report's own words (`pass`, `fail`,
   `not_judged`, `partial`; "no findings to investigate", "findings to investigate", "undetermined"). Do not turn
   them into "no problem", "safe", "the same" or "clean". Cite numbers with their field names.
5. **Always state what was not done**: the checks that were not run, the tensors that were not analyzed
   (`skipped_*`, `unsupported`), the files that were not inspected (`results.coverage_gaps`).
6. **Do not modify Assay to get past an input it cannot read.** If a check stops on a format or dtype it does not
   support, report "not supported by this version" with the message. If you did change the code, say in every
   summary that the report does not come from an unmodified Assay.
7. **Checks that run a model** (`assay quant cross`, `assay behavior`) execute the model's code paths. Run them only in
   an isolated environment (see "Running in isolation (Docker)" in the README).
