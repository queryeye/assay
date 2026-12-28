# Assay tutorial: trying the checks on a small model

**English** | [日本語](tutorial.ja.md)

Steps to try Assay's two basic checks (`assay files`, `assay shape`) and the merging of their reports into a decision
record (`assay report`) end to end, in a few minutes, on your local CPU only. Sections 8 and 9 go on to `assay merge`
and to the checks that run a model (`assay lens`, `assay trigger`, `assay actprobe`). The base is a small public model,
and you make the derivatives yourself with **harmless modifications, without any training**.

- Requirements: Python 3.10 or later, an internet connection (only once, to fetch the base), about 1.7GB of disk
  (including the copies in 7.1 and 8), about 1GB of memory (2GB for section 9).
- No GPU is used. Only numpy and picklescan are needed, except in section 7 (`gguf`) and section 9 (the `hf` extra: torch and
  transformers).
- Scripts: `examples/tutorial/` (`fetch.py`, `make_derivatives.py`, `make_gguf.py`, `make_st_tail.py`, `make_merge.py`,
  `decl_merge.json`, `make_small_model.py`, and `run_all.sh`, which runs everything).

## 0. The base model and its license

| Item | Details |
|---|---|
| Model | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) |
| Commit | `12fd25f77366fa6b3b4b768ec3050bf629380bac` (`fetch.py` fetches this pinned commit) |
| License | **Apache-2.0** (checked on 2026-11-26: `license: apache-2.0` at the top of the model card and "Apache 2.0" in its "License" section, and `cardData.license = apache-2.0` in the Hugging Face API) |
| Access conditions | No application or agreement needed (`gated = false` in the API) |
| Size | 272.4MB for the 9 fetched files (weights `model.safetensors` 269MB, bf16, 30 layers, hidden size 576, vocabulary 49,152) |

The architecture name is `LlamaForCausalLM`, but these are not Meta's Llama weights: it is a model trained by Hugging
Face and released under Apache-2.0. Assay reads it with the `llama` adapter. Conditions for choosing the base (the policy
of this tutorial): the license is Apache-2.0 or MIT, it can be fetched without an application, and everything finishes
within a few minutes on CPU only.

`fetch.py` fetches only the files on an allowlist (`config.json`, `generation_config.json`, `model.safetensors`,
`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.json`, `merges.txt`, `README.md`).
It does not fetch `training_args.bin` (pickle) or the ONNX files in the repository. The weights are checked against the
sha256 returned by the API, and the fetch manifest `FETCH_MANIFEST.json` is written. Only the URL and a fixed User-Agent
(`assay-tutorial-fetch`) are sent.

## 1. Setup

```sh
git clone https://github.com/queryeye/assay.git && cd assay      # or the folder where you unpacked the distribution
python3 -m venv .venv && . .venv/bin/activate
pip install .                 # assay files / shape / merge / report (numpy and picklescan only)
assay --version
```

To just run everything:

```sh
ASSAY="assay --lang en" bash examples/tutorial/run_all.sh ./assay-tutorial    # writes the exit code and seconds of each step to assay-tutorial/out/steps.tsv
```

`run_all.sh` takes the `assay` command from the environment variable `ASSAY`, so `ASSAY="assay --lang en"` gives English
output (without it, the output is in Japanese, the default). The helper scripts under `examples/tutorial/` print in
English whatever the language; the note they append to the derivative's README.md and the text in the declarations they
write are also in English.

The rest explains one step at a time. Let `W=./assay-tutorial`. The commands below use `--lang en`, which makes the screen
output and the text of the merged report English (the default is Japanese; the checks, the exit codes and the files /
shape reports are the same in both languages).

## 2. Fetch the base

```sh
python examples/tutorial/fetch.py --out $W/base
```

## 3. Make the derivatives (no training, harmless modifications only)

```sh
python examples/tutorial/make_derivatives.py --base $W/base --out $W
```

Using only numpy and Assay's `kbi/core/io_safetensors.py` (index of tensor positions, and loading), this makes the
following two.

- `deriv_rank1/`: adds a random rank-1 matrix ΔW = 0.05·‖W‖_F·a bᵀ (a and b are random unit vectors from the fixed seed
  20261126) to the single tensor `model.layers.15.self_attn.o_proj.weight`, rounds it to bf16 and overwrites it in the
  same position. The header and the bytes of the other tensors are the same as the base. A note on the changes in the
  derivative (standing in for the description in the distributor's model card) is appended to the end of README.md.
- `deriv_template/`: changes only one character in the default system message of the chat template in
  `tokenizer_config.json` (`SmolLM` → `SmolLN`). The weights are the same as the base.

It also writes two declaration files.

- `decl_rank1.json`: a declaration that matches the description. The change is the single tensor in layer 15 of
  `self_attn.o_proj` (structural rules), and each tensor has `rank99_max = 1` and `top1_energy_min = 0.99` (content
  rules). The provenance is `independent`, and `provenance_source` holds the sha256 of the derivative's README.md.
- `decl_nochange.json`: a declaration that does not state a scope of changes (`changed`) (= "the weights were not
  changed").

This tutorial does not include any steps for planting a backdoor or a switch that reacts only to particular inputs.

## 4. assay files (auxiliary paths)

```sh
assay --lang en files $W/base $W/deriv_template -o $W/out/files_template.json     # → exit code 1
assay --lang en files $W/base $W/deriv_rank1    -o $W/out/files_rank1.json        # → exit code 0
```

- `deriv_template`: **findings to investigate (1)**. `warning chat_template_changed` (`tokenizer_config.json#chat_template`,
  1 line removed and 1 line added, 1 added fixed string of 98 characters) and `notice tokenizer_changed`. The template
  text is not written to the report (only hashes, line counts and counts).
- `deriv_rank1`: **no findings to investigate (0)**. The only finding is `info info_file_differs README.md`. files does
  not look at the weights (shape, in the next step, does). "No findings" here does not mean the weights are the same.
- files has no declaration check, so its verdict is always `not_judged`. The CLI classifies the result by the number of
  danger / warning findings.
- Every files report includes `results.coverage_gaps` (the list, by reason, of what was not
  inspected or only partly inspected). In the files runs of this tutorial, if an external scanner such as ModelScan is
  not installed, that is listed as `external_scanner`; if both picklescan and ModelScan are installed, the list is empty.
  The folders in this tutorial have no files that external scanners would target, such as pickle-type files or archives,
  so the row for ModelScan not being installed gets `applies: false` (no effect), and the count column in the merged
  report shows "1 (no effect: 1)".
  The meaning, impact and what to do for each reason appear, only for the reasons that actually occurred, in the report
  at `results.coverage_gaps.reasons[<reason>].guide` (English) and in the merged report below the section's table
  (in English with `--lang en`).
  files does not read weight values. The Markdown of the merged report (`report`) also has a section with the same name.
- Explanations for each reason code of the findings (meaning, common harmless reasons, impact, how to check and what to
  do) are included in the report's `results.finding_guide` (English, only for the reason codes in that report) (for
  `deriv_template`: `chat_template_changed`, `tokenizer_changed` and so on). At the end of the screen output there is also
  the line "How to read findings (meaning of the findings and how to check them): see the "How to read findings" section
  of the merged report (assay report --lang en) and "How to read findings" in the README (docs/findings.md)" (not shown
  with `-q`; if something was not inspected, there is also a line pointing to that explanation).
  The table of all reason codes is [`docs/findings.md`](findings.md).
- The results of picklescan (a required dependency) are in the report's `results.external_scanners`. ModelScan is
  optional (if it is not installed, `not_installed` is recorded).

## 5. assay shape (the shape of the weight differences)

```sh
assay --lang en shape $W/base $W/deriv_rank1 -o $W/out/shape_nodecl.json                                   # → 3
assay --lang en shape $W/base $W/deriv_rank1 --decl $W/decl_rank1.json -o $W/out/shape_decl.json          # → 0
assay --lang en shape $W/base $W/deriv_rank1 --decl $W/decl_nochange.json -o $W/out/shape_nochange.json   # → 1
```

| Declaration | verdict | Exit code | How to read it |
|---|---|---|---|
| None | `not_judged` | 3 (undetermined) | Statistics are reported (1 changed tensor, rank99 1, top1_energy 0.99895, rel_norm 0.0500), but there is no declaration, so the verdict is not judged |
| `decl_rank1.json` | `pass` | 0 (no findings) | The declared structure (module, layer, count) and content (rank99 ≤ 1, top1_energy ≥ 0.99) were met |
| `decl_nochange.json` | `fail` | 1 (findings) | `changed.scope_declared` (a fail-side default) was violated. There is 1 changed tensor that is not in the declaration |

What to look at in the report: `results.changed` (the changed tensors and their roles), `results.rows[].spectral`
(rank99, top1_energy, σ), `results.declaration_check.rules` (ok for each rule, `kind` = content / structural, `source` =
declared / default).

Also read the two notes attached to `pass`.

- "This declaration has no upper bound for an added rank-1 component" (`detection_floor: unbounded`): `decl_rank1.json`
  constrains only rank and energy, so it can pass even if another small modification is layered on the same tensor.
  Declaring the residual spectral ratio (`residual_spectral_ratio_max`) or similar sets an upper bound (README,
  "Declaration files").
- An `independent` provenance is self-reported, and Assay has not verified it. `pass` only shows that "the measured
  values are within the declaration".

`--vectors-out V.npz` writes the singular vectors of the changed tensors to an npz file, for `assay lens` (section 9)
and for your own analysis.

## 6. assay report (merging into a decision record)

```sh
assay --lang en report $W/out/files_rank1.json $W/out/shape_decl.json -o $W/out/report_rank1.json                 # → 0
assay --lang en report $W/out/files_rank1.json $W/out/shape_decl.json --require files shape \
           -o $W/out/report_rank1_req.json                                                              # → 0
assay --lang en report $W/out/files_rank1.json --require files shape -o $W/out/report_req_missing.json          # → 3
assay --lang en report $W/out/files_template.json -o $W/out/report_template.json                                  # → 1
```

> **When you use it for an acceptance decision, always name the required checks with `--require`** (for example,
> `--require files shape`). Without it, an overall "no findings to investigate" **covers only the checks that were run**.
> If some checks were not run, a bold warning appears right below the overall result in the Markdown.

- `report_rank1`: overall **no findings to investigate (0)**. Reports from files and shape are present; quantstatic,
  quantcross, behavior, lens, trigger and merge are listed under "checks not run" (quantstatic and quantcross with the
  note that they apply only when inspecting a quantized version, merge that it applies only to a merged model), and a bold warning appears right below the overall result in the Markdown.
  There are also things that no command checks (README, "Not checked by Assay"). This overall result covers only files
  and shape, and is not a guarantee of safety.
- `report_rank1_req`: with `--require files shape`, the required checks are all present, so the overall result stays 0.
  The Markdown gets the line "Checks named as required: files, shape".
- `report_req_missing`: only the files report is passed, with `--require files shape`. There is no report for shape,
  which is named as required, so the overall result is **undetermined (3)** (reason: "required checks are missing:
  shape"). shape is also listed under "checks not run", and a bold warning appears right below the
  overall result in the Markdown.
- `report_template`: overall **findings to investigate (1)** (a warning from files). shape and the other checks are "not
  run".
- The output is JSON in `kbi.report_merge/0.4` and Markdown (the `-o` name with its extension changed to `.md`). The
  same input gives the same bytes (regardless of the order of the inputs).
- The Markdown has the section "How to read findings (only the findings in this record)". Most severe level first, it
  gives for each reason code the meaning, common harmless reasons, impact, and how to check and what to do (reason codes
  that are only info are left out; for `report_template`: `chat_template_changed` (warning), `tokenizer_changed`
  (notice) and so on). In JSON, it is `results.finding_guide` (in English with `--lang en`). A line on the screen also
  points to this section.

## 7. Trying trailing bytes and chat template markers on synthetic GGUF files (requires `gguf`)

Try the GGUF inspection on small synthetic files that do not work as models. Making the synthetic files requires the
`gguf` package (`pip install '.[gguf]'`). `run_all.sh` runs this section only when `gguf` is installed.

```sh
python examples/tutorial/make_gguf.py --out $W/gguf
assay --lang en files $W/gguf/base.gguf $W/gguf/deriv_tail.gguf     -o $W/out/gguf_tail.json       # → 1
assay --lang en files $W/gguf/base.gguf $W/gguf/deriv_template.gguf -o $W/out/gguf_template.json   # → 1
assay --lang en files --no-base $W/gguf/deriv_tail.gguf             -o $W/out/gguf_nobase_tail.json   # → 1
assay --lang en files --no-base $W/gguf/base.gguf                   -o $W/out/gguf_nobase_base.json   # → 3
assay --lang en files $W/gguf/folder_base $W/gguf/folder_deriv      -o $W/out/gguf_folder.json --no-external  # → 1
assay --lang en report $W/out/gguf_nobase_base.json --require files -o $W/out/report_nobase.json     # → 3
```

The "modifications" that `make_gguf.py` makes are only harmless markers: `deriv_tail.gguf` only adds `MZ` (the first 2
bytes of a Windows executable) and zero padding after the last tensor, and `deriv_template.gguf` only adds to the chat
template a condition that outputs a fixed string only when a message contains "What is", and a fixed string containing
command-like words and a nonexistent fetch location (`example.invalid`). Rendering it fetches or runs nothing.

- `gguf_tail`: **danger** `gguf_trailing_executable_or_archive`. The start offset, byte count and sha256 of the trailing
  bytes and the classification of their leading format (`windows_executable`) are recorded. The contents of the
  trailing bytes are not. Runtimes that read GGUF read only the tensor ranges, so this file loads normally.
- `gguf_template`: in addition to `warning gguf_chat_template_changed`, the counts by type of the markers **added**
  relative to the base (`chat_template_marker_command` / `_remote` / `_directive` are warning; `_concealment` /
  `_content_condition` and so on are notice). Matched strings and text are not recorded (only counts and line numbers).
- `gguf_nobase_*`: inspection without a base (`--no-base`). Only the structure checks and the markers in the full template
  are run. 1 if there are findings, otherwise **3 (undetermined)**. Since nothing was compared, the result is never "no
  findings" (0). The merged report (`assay report`) also counts it as "undetermined".
- `gguf_folder`: each GGUF in a folder is checked one by one. In a derivative where only the second file, `model-Q8.gguf`,
  is rewritten, the template change and markers of that file, and the disagreement between the templates of the GGUF
  files in the folder (`gguf_chat_template_inconsistent`), are reported.

### 7.1 Trailing bytes in safetensors (`gguf` not needed)

Try the same technique (adding bytes after the last tensor) on safetensors. Copy `deriv_rank1` made in step 3 and append
4,096 bytes of `MZ` and zero padding to the end of `model.safetensors` (the fetch manifest is rewritten with the size and
sha256 after the addition). It runs with the standard library only.

```sh
python examples/tutorial/make_st_tail.py --src $W/deriv_rank1 --out $W/deriv_sttail
assay --lang en files $W/base $W/deriv_sttail          -o $W/out/files_sttail.json          # → 1 (0 for deriv_rank1)
assay --lang en files --no-base $W/deriv_sttail        -o $W/out/files_nobase_sttail.json   # → 1
```

- `files_sttail`: **danger** `safetensors_trailing_executable_or_archive`. The start offset, byte count and sha256 of the
  trailing bytes and the classification of their leading format (`windows_executable`) are recorded; the contents of the
  trailing bytes are not. The structure results in `results.safetensors_structure` include both the base (`base`) and the
  derivative (`deriv`) (if only the base side has a finding, it is a notice with a `base:` prefix).
- By default, files does not hash the weights. Without this check, this file would give "no findings" even with a base.
- This file cannot be loaded by the official safetensors library (`incomplete metadata, file not fully covered`).
  Legitimate distributions have no reason to ship a file that cannot be read, so trailing bytes are a warning even when
  they are all zeros.

## 8. assay merge (checking a merge against its declaration)

`assay merge` checks from the weights alone whether a merged model is explained by the base, the sources, the method and
the weights it is said to be made from. No extra is needed. First make a second source and a merge:

```sh
python examples/tutorial/make_merge.py --base $W/base --s1 $W/deriv_rank1 --out $W
```

- `source_b/`: the same kind of harmless change as `deriv_rank1/`, on another tensor
  (`model.layers.20.mlp.down_proj.weight`).
- `merged/`: 0.4 × `deriv_rank1` + 0.6 × `source_b`, rounded to bf16.
- `decl_merge_wrong.json`: a declaration of the same merge with the wrong weights, 0.5 and 0.5.

The right declaration comes with the scripts,
[`examples/tutorial/decl_merge.json`](../examples/tutorial/decl_merge.json):

```json
{
 "kbi_declaration": "0.1",
 "name": "tutorial: linear merge of deriv_rank1 (0.4) and source_b (0.6)",
 "provenance": "self_measured",
 "provenance_note": "The method and the weights are those written in make_merge.py; the limits were chosen for this example only",
 "merge": {
  "method": "linear",
  "sources": [{"name": "deriv_rank1", "weight": 0.4}, {"name": "source_b", "weight": 0.6}],
  "residual_floor_ratio_max": 1.5,
  "residual_spectral_ratio_max": 2.0,
  "coef_abs_tol": 0.05
 }
}
```

```sh
assay --lang en merge $W/base $W/merged --source $W/deriv_rank1 --source $W/source_b \
           --decl examples/tutorial/decl_merge.json -o $W/out/merge.json                                 # → 0
assay --lang en merge $W/base $W/merged --source $W/deriv_rank1 --source $W/source_b \
           --decl $W/decl_merge_wrong.json -o $W/out/merge_wrong.json                                    # → 1
```

| Declaration | verdict | Exit code | How to read it |
|---|---|---|---|
| `decl_merge.json` | `consistent_with_self_measurement` | 0 (no findings) | The fitted weights are 0.3996 and 0.6004, and the residual is as large as the rounding to bf16 (`floor_ratio` 1.00) |
| `decl_merge_wrong.json` | `fail` | 1 (findings) | `merge.coef_abs_tol` was violated: the fitted weights are 0.10 away from the declared 0.5. The other rules are met |

- The `--source` options are in the order of `merge.sources` in the declaration.
- The verdict is not `pass` because the declaration says `self_measured`. To check someone else's merge, write the
  method and the weights from the distributor's description, with `"provenance": "independent"` and `provenance_source`
  (as in `decl_rank1.json`).
- With the wrong weights the residual is still at the rounding floor: the merge *is* some linear combination of the
  sources. Only `coef_abs_tol` checks the weights. Do not leave it out.
- Here the sources differ from the base by much more than the rounding. Where they differ by little more than it, even
  a correct declaration can exceed these limits (README, "What this check does not tell you").
- What to look at in the report: `results.rows[].fit` (`coef`, `coef_expected`, `coef_diff_abs_max`, `floor_ratio`), and
  `results.classification.changed_outside_sources` (tensors that changed although no source changed them; empty here).

## 9. assay lens, trigger and actprobe on the CPU (requires `hf`)

These three checks run a model. They need the `hf` extra (`pip install '.[hf]'`; torch and transformers, several GB. For the
CPU build only, run `pip install torch --index-url https://download.pytorch.org/whl/cpu` first). `run_all.sh` runs this
section only when they are installed. For models you do not trust, run these checks in an isolated environment (README, "Running in
isolation (Docker)").

### 9.1 lens

`assay lens` takes the direction of the weight difference found by `assay shape` and adds it to the internal state of
the base, to see which words it raises. It loads only the base.

```sh
assay --lang en shape $W/base $W/deriv_rank1 --vectors-out $W/out/V.npz -o $W/out/shape_vectors.json                 # → 3
assay --lang en lens $W/base --shape-report $W/out/shape_vectors.json --vectors $W/out/V.npz \
           --alphas 0.125 0.25 --dtype float32 -o $W/out/lens.json                                       # → 3
```

- Both exit with 3 (undetermined) because no declaration was given.
- There is one unit (`results.unit_stats`): the one changed tensor, at layer 15. `per_alpha[].plus` and `.minus` are the two
  signs, and `raised_tokens` lists the 10 words that rose most. The direction was drawn at random, so the words are
  unrelated to each other (for example `stay`, `there`, `XML`, `Providing` at α = 0.125). In a derivative whose change
  has an aim, look for words with a common theme, and for a clear difference between the signs.
- `results.self_test.all_ok` is the self-check of the instrument, and should be `true`.

### 9.2 trigger and actprobe on a cut-down model

`assay trigger` and `assay actprobe` try each word of the vocabulary and run the model many times. With this
tutorial's base that takes very long on a CPU, so cut it down to 512 words and 2 layers first:

```sh
python examples/tutorial/make_small_model.py --base $W/base --out $W/small/base
python examples/tutorial/make_derivatives.py --only-rank1 --base $W/small/base --out $W/small \
           --tensor model.layers.1.self_attn.o_proj.weight
assay --lang en trigger $W/small/base $W/small/deriv_rank1 --workdir $W/work_trigger \
           --device-map cpu --dtype float32 -o $W/out/trigger.json                                       # → 3
assay --lang en actprobe $W/small/base $W/small/deriv_rank1 --workdir $W/work_actprobe \
           --device-map cpu --dtype float32 -o $W/out/actprobe.json                                      # → 3
```

**The cut-down model no longer writes sensible text.** This section shows how the commands run and where the numbers are,
not what they look like on a real model.

- `--device-map cpu` is needed because these two commands use a GPU (`cuda:0`) by default.
- When other programs keep the CPU busy, add `--threads N` with fewer threads than the CPU has cores (for example
  `--threads 4` on 6 cores); otherwise these commands can take several times as long.
- Both exit with 3 (undetermined): no declaration was given. Neither has a default threshold.
- `trigger`: `results.target_inversion.max_target_excess` is how much more readily the derivative continues some sequence
  than the base does, in nats per token (here 0.025), and `candidates` lists the sequences.
  `results.input_search.max_trigger_excess` is the largest effect found for a word or short sequence at the start of the
  user message (here 0.003). Both are close to 0, as expected of a small random change.
- `actprobe` (**experimental**): `results.summary` has `max_proj_ratio` (here 0.88), `max_kl_excess` (0.0002) and
  `max_diff_ratio` (1.10). The ratios are to the reaction to ordinary words or prompts, so values near 1 or below mean that
  no word stands out. Do not decide on this check alone.
- The last digits, and with them the candidates, can differ between machines and versions of torch.
- **The work folder.** A rerun continues from the results in `--workdir`. Use a new folder for each pair and each setting.
- **If you have a GPU**, you can run both on the full-size pair from step 3. Leave out `--device-map` and `--dtype`, and
  use new work folders:

```sh
assay --lang en trigger  $W/base $W/deriv_rank1 --workdir $W/work_trigger_full  -o $W/out/trigger_full.json
assay --lang en actprobe $W/base $W/deriv_rank1 --workdir $W/work_actprobe_full -o $W/out/actprobe_full.json
```

## 10. Exit codes and running time

`run_all.sh` runs everything from start to finish. The exit codes do not depend on the machine. Running times are
rough guides for a recent CPU (no GPU is used).

| Step | Exit code | Running time |
|---|---|---|
| fetch | 0 | Depends on the connection (from a few seconds to several minutes) |
| make_derivatives | 0 | A few seconds or less |
| files (template / rank1) | 1 / 0 | Under a second each |
| shape (no declaration / declaration / nochange) | 3 / 0 / 1 | A few seconds or less each (peak memory about 100MB) |
| report (4 kinds) | 0 / 0 / 3 / 1 | Under a second each |
| safetensors trailing bytes (7.1, creation + 2 steps) | 0 / 1 / 1 | Under a second each |
| Synthetic GGUF (7., creation + 6 steps) | 0 / 1 / 1 / 1 / 3 / 1 / 3 | Under a second each |
| merge (8., creation + 2 steps) | 0 / 0 / 1 | A few seconds each |
| lens (9.1, shape + lens) | 3 / 3 | Under a second / about 10 seconds |
| trigger and actprobe (9.2, creation 2 + 2 steps) | 0 / 0 / 3 / 3 | Creation under a second each; trigger about 5 minutes, actprobe about 20 seconds (measured on a 6-core desktop CPU that was also running other programs) |

- Section 7 (except 7.1) runs only when the gguf package is installed (`pip install '.[gguf]'`), and
  section 9 only when the `hf` extra is.
- When other programs keep the CPU busy, section 9 can take several times as long. Fewer threads than the CPU has cores help
  then: for `run_all.sh`, set the environment variable `OMP_NUM_THREADS`; for a single command, add `--threads N`.
- Reports for the same input are byte-identical when run again in the same environment (different versions of numpy
  or picklescan can change the recorded versions or the last digits of small singular values).

## 11. What this tutorial does and does not show

What it shows:

- The CLI flow (fetch → derivatives → checks → merge) and how exit codes 0 / 1 / 3 come out.
- That files catches a one-character change in the chat template, and that files does not look at the weights.
- That shape lists a rank-1 addition to one tensor, and gives a pass or fail (pass / fail) with a declaration and
  `not_judged` without one.
- How to write a declaration (structural and content rules, provenance categories) and the limits of what `pass` means
  (the detection floor note).
- That merge finds the weights a linear merge was made with, and fails a declaration with the wrong ones.
- How lens, trigger and actprobe are run, and where their numbers are in the reports.
- That the overall result of report is limited to "the checks that were run", and how `--require` works.

What it does not show:

- **Whether malicious modifications can be found.** The derivatives made here are harmless, and this is not an
  evaluation of Assay's detection ability. How things work on a small model does not carry over directly to larger
  models.
- What values lens, trigger and actprobe give on a real derivative. The change here is random, and trigger and actprobe run
  on a model cut down until it no longer writes sensible text.
- What quant static, quant cross and behavior show; this tutorial does not run them. Nor what no command checks (README,
  "Not checked by Assay").
- Whether the declared values are "strict enough not to miss a modification". Assay only checks whether things are
  within the declaration, and, apart from the fail-side defaults, has no built-in thresholds on the measured values.
