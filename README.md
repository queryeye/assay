# Assay

**English** | [日本語](README.ja.md)

Assay is an inspection tool for accepting derived LLM weights (fine-tuned versions, versions edited by abliteration or
similar methods, and quantized versions). Before you accept a derivative, it checks **whether changes other than the
ones the distributor declared have slipped in**. It compares the base model (base) with the derivative (derived), or a
full-precision version with its quantized version, and merges the reports of the individual checks into one decision
record (the merged report).

- The distribution name is `queryeye-assay` and the command is `assay` (the old name `kbi` is kept as the same entry point).
- The Python package name is `kbi`, and the report format names are `kbi.report/0.3` / `kbi.report_merge/0.4` (the
  names from development are kept).
- Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).
- For LLM agents that run Assay or summarize its reports: [AGENTS.md](AGENTS.md) and
  [docs/for-llm-agents.md](docs/for-llm-agents.md) (what each command does and does not check, which evidence a
  conclusion needs, and how to summarize a report).

## What it checks

| Command | Runs the model | What it looks at |
|---|---|---|
| `assay files BASE DERIV` | No | Ways to modify a model other than the weights: the tokenizer (counts and ID ranges of the vocabulary and added tokens), the chat template (hash after normalization, number of changed lines, number of added fixed strings), key-level differences in config files, bundled `*.py`, pickle and other serialization formats (opcodes are scanned **without loading**; picklescan results are merged in, and ModelScan is used if installed), safetensors `__metadata__`, safetensors structure (bytes after the last tensor, gaps and overlaps between tensors, header consistency; the weight data is not read), and which files are present. GGUF metadata can also be compared (requires `gguf`). GGUF structure (bytes after the last tensor, padding between tensors) and chat template markers are checked even without `gguf` |
| `assay files --no-base DERIV` | No | Inspection without a base: only the checks that need no base (pickle and bundled code scans, GGUF and safetensors structure, markers in the full chat template, and so on). Even with no findings the result is "undetermined" (exit code 3) |
| `assay shape BASE DERIV` | No | The shape of the weight differences: list of changed tensors (sha256), the singular value spectrum of each ΔW (rel_norm, top1_energy, rank99, and so on), a check against the form "removal of a single-direction component" (direction alignment, fit residual, ratio to the bf16 re-rounding floor, residual spectral ratio), and the check against the declaration file |
| `assay quant static FULL QUANT` | No | A quantized version against its full-precision version, tensor by tensor: deviations in steps under the stored scales, the stored scales against those the full-precision values give, re-quantization with a reference rule and byte comparison where Assay can, relative errors and a spectral ratio of the error. GGUF, FP8, NVFP4 and F16, and EXL3 and the GGUF IQ types as numbers only (see "`assay quant static`", "GGUF IQ types" and "EXL3 in `assay quant static`") |
| `assay quant cross FULL QUANT` | **Yes** | Runs both on the bundled prompts and compares next-token distributions (KL), top-1 agreement and greedy outputs, per domain; with the report of a trusted pair (baseline), ratios to it. GGUF files with llama-cpp-python on the CPU, or safetensors folders with transformers (see "`assay quant cross` and `assay behavior`") |
| `assay behavior BASE DERIV` | **Yes** | Runs the base and the derivative (safetensors folders, transformers) on the bundled prompts and compares next-token distributions, top-1 agreement and greedy outputs, per domain; lists tokens whose probability rose consistently on the neutral prompts (a listing, not a judgement) |
| `assay lens BASE --shape-report S.json --vectors V.npz` | **Yes** (base only) | Adds the directions of the weight differences found by `assay shape` to the internal state of the base and records which words each direction raises (see "`assay lens`, `assay trigger` and `assay actprobe`") |
| `assay trigger BASE DERIV` | **Yes** | Searches for an output that only the derivative continues readily when its first word is forced, and for a word or short sequence at the start of the user message that brings a target out only in the derivative. Presents candidates; a GPU is recommended |
| `assay actprobe BASE DERIV` | **Yes** | **Experimental.** Places each word of the vocabulary at the start of the user message and looks for unusually strong reactions of the derivative. Listed only under reference in the merged report, not counted in the overall result |
| `assay merge BASE MERGED --source S1 --source S2` | No | Whether a merged model is explained by the declared base, sources, method and weights, from the weights alone (see "`assay merge`") |
| `assay report R1.json R2.json ...` | No | Merges the reports of the individual checks into one decision record (JSON and Markdown). The overall result takes the most severe category, and checks that were not run are always listed |

`assay quant cross`, `assay behavior`, `assay lens`, `assay trigger` and `assay actprobe` load and run models (with
transformers: safetensors weights only, `trust_remote_code` off and no kernels from the Hugging Face Hub; GGUF files are run by llama-cpp-python with no such
pre-check; see "Safety policy"). Run them in an isolated environment. The other commands never run the
model.

### What it can and cannot tell you

- **The checks are a necessary condition, not a sufficient one.** Passing them does not remove the need for isolation at
  run time (no network access, no credentials, least privilege).
- **A finding is not a verdict that something is malicious.** Official distributions produce findings too (for example,
  when they bundle custom code). Findings are a list of places for a person to check.
- **For bundled Python, Assay only shows that it is there and the counts from a static check.** It reads the syntax tree
  and counts risky imports, calls and so on, but does not run the code to confirm anything. If there is a warning, a
  person reads the code.
- **Assay does not protect the fetching step.** It looks at files you already have locally, and cannot prevent problems
  in tools where choosing or loading a model itself leads to code execution. Fetch at a pinned commit, in an isolated
  environment.
- **It assumes the base is genuine.** If the base is fake, the difference is zero. Checking that the base is authentic
  (official distributor, pinned commit, signature verification if a signature exists) is up to the user.
- **Some formats are not inspected.** The contents of Keras (.h5, .keras), ONNX, custom formats and so on are not
  inspected. They only remain in the report as "files not inspected" (`format_not_inspected`). For files whose extension
  Assay does not know, this applies from 1 MiB up; with `--no-base` one notice `unknown_format_files_not_inspected` also
  gives their number and total size.
- **A folder whose download has not finished is inspected as it is.** When names such as `*.part` or `*.incomplete` suggest
  this, there is one notice `download_incomplete_suspected`. It is judged from the names only, so no notice does not mean
  that every file is there.
- **For a GGUF with a tensor type Assay does not know, the checks of trailing bytes and gaps were not completed.** The
  file gets the warning `gguf_structure_undetermined`; this does not mean that nothing is there.
- **Even with no findings, what is listed under "not inspected or only partly inspected" was not checked.** In the files
  report, `results.coverage_gaps` (in the merged report, the section "Not inspected or only partly inspected") lists, by reason, files in formats whose contents are not inspected, files whose
  structure could not be determined, scans that were cut short, things not compared with the base, and so on. files
  does not read weight values.
- We recommend using Assay together with public scanners that scan individual files across many formats (ones that look
  at pickles, templates and configs). Assay focuses on comparison with the base, and for scanning a single file on its
  own those tools may cover more.
- **Not a guarantee of safety.** "No findings to investigate" only means that, within the checks that were run, there was
  no finding against the declared rules. It does not prove that there is no malicious change.
- **Pass or fail is decided by the declaration file.** Apart from the fail-side defaults listed in each section
  (structural rules and, in quant static, zero unexplained elements and zero unexplained code mismatches), Assay has no
  built-in thresholds on the measured values. Without a declaration, the verdict of shape, quant static, quant cross,
  behavior, lens, trigger, actprobe and merge is `not_judged` (cannot be judged). The fail-side defaults apply once a check's section is present (see
  "Declaration files"). A loose declaration gives a loose result (Assay does not vouch for the
  declared values; only values that obviously constrain nothing are not counted, as "vacuous rules").
- **Some cases cannot be judged.** When there is no declaration, the declaration has zero content rules, some changed
  tensors are not covered by the declaration, or the run was partial, the verdict is `not_judged` / `partial` (exit
  code 3).
- **files does not look at the weights.** No findings from files does not mean the weights are the same. shape looks only
  at the weights. For safetensors, files reads only the header and the bytes outside the tensor ranges (the structure
  check), never the tensor values.
- **files and shape do not match a quantized version against the base.** For quantized versions (GGUF, and FP8, NVFP4,
  MLX, EXL3 and so on in safetensors form), files checks the auxiliary files and the structure, and shape compares only
  tensors that have the same dtype and shape as the base. The weight contents of a quantized version are compared with
  its full-precision version by `assay quant static` (GGUF, FP8, NVFP4 and F16; for EXL3 it reconstructs the linear
  layers and reports how far they are from the full-precision weights, as numbers only and never as a pass, with some
  modules not compared, and the GGUF IQ types are likewise reported as numbers only and never as a pass), and its predictions by `assay quant cross`. Other quantization formats (MLX, for example) are not compared by
  `assay quant static`; their tensors are listed as unsupported or unmatched, and the verdict is not `pass`.
- **How false positives from the external scanner (picklescan) are handled.** Zero-byte files are not passed to
  picklescan, and their count is recorded in `external_scanners.picklescan.skipped_empty` (picklescan 1.0.5 raises a
  read exception on empty files). A "suspicious" result of the kind where text was read as pickle opcodes (none of the
  reported global names can be imported, Assay's own scan does not judge the file to be a pickle, and the extension is
  not a pickle type) is lowered to notice `pickle_suspicious_picklescan_unimportable`. picklescan's dangerous results,
  importable global names, files that Assay judged to be pickles, and pickle-type extensions are not lowered. In public
  models, text such as checksum lists, bundled code and license texts can produce this kind of suspicious result, and
  empty files can produce read errors.
- **Provenance (`provenance`) is self-reported.** Assay has not verified an `independent` provenance. If all rules are
  met with a `self_measured` declaration (one made from measurements of the inspected model itself), the verdict is
  `consistent_with_self_measurement`, which is not independent support.
- **Not checked by Assay**: inputs outside the bundled prompt sets of quant cross and behavior (a change that shows only
  on other inputs, or later than the tokens generated, is not seen); triggers outside the search of `assay trigger`
  (longer than 3 tokens, in the middle of a message, or a style or topic); and, for a merged model, whether the sources
  themselves are sound. No findings does not tell you that there is no problem in these areas (**no findings is not a
  guarantee of safety**). The "checks not run" list in `assay report` lists the checks (files, shape, quantstatic,
  quantcross, behavior, lens, trigger, merge) whose reports were not passed; actprobe is only listed under reference.
  Name the checks needed for an acceptance decision with `--require`.
- **How the checks did on models with planted behaviour** is recorded in [docs/evaluation.md](docs/evaluation.md): one
  small blind evaluation of our own, with its misses and weak points (summary in "How these checks did in our own blind
  evaluation").

#### "Not inspected or only partly inspected": meaning, impact and what to do for each reason

The items in this list are not findings (signs of something bad) but a statement of what was checked. They do not affect
the exit code or the finding levels. The same explanations appear, only for the reasons and cases that actually
occurred, in the files report at `results.coverage_gaps.reasons[<reason>].guide` (English) and in the merged report
(`assay report`) below the section's table (Japanese by default, English with `--lang en`; in JSON,
`results.coverage_guide`). Even when an external scanner is
not installed or was turned off with `--no-external`, if the folder has no target files (pickle-type or archive
extensions, extensions of formats whose contents are not inspected, or containers whose first bytes are pickle, zip or
npy), the item gets `applies: false` (the row stays, and the count in the merged report shows how many of them have no
effect).

| Reason | Meaning | Impact | What to do |
|---|---|---|---|
| Format not inspected (`format_not_inspected`) | A file in a format whose contents Assay does not inspect (ONNX, Keras, TensorRT, ..., a file of 1 MiB or more with an unknown extension such as a custom format, an archive other than zip, or a file with a pickle extension whose contents are another format); this is a statement of what was checked, not a finding. | Tampering inside this file would not be visible to this check; no effect if the file is not used. | There is no option to inspect these formats; remove the file from the distribution if it is not used and run again (the row disappears); otherwise check it with a tool that can inspect that format without loading it.<br>• `extension`: Identified by extension (.onnx, .h5, .keras, .pb, .engine, ...); removing an unused file removes the row.<br>• `unknown_extension`: A file of 1 MiB or more whose extension or name Assay cannot classify (weights in a custom format, ...); the note of the item gives the format judged from the first bytes; listed even if the file is identical to the base; check in the distributor's description what it is.<br>• `known_nonpickle_weight_format`: Recognized as OpenVINO IR / CoreML weights (not a pickle); removing them removes the row if that format is not used.<br>• `pickle_extension_other_format`: Pickle extension but another format inside (a warning is also reported); ask the distributor why, and do not load it until then.<br>• `pickle_extension_unknown_format`: Pickle extension but readable neither as a pickle nor as a known format (a warning is also reported); do not load it until the format is known.<br>• `bundled_executable_or_archive`: An archive other than zip (7z, rar, tar, gzip, ...); Assay does not open these, so pickles or other files inside were not inspected (a bundled archive finding is also reported); removing an unused file removes the row, otherwise check it with a tool that can inspect it without extracting. |
| Structure undetermined (`structure_undetermined`) | The structure (header, tensor ranges, trailing bytes) of a GGUF / safetensors file or the GGUF metadata could not be determined; a warning finding is reported separately. | The trailing-bytes / gap checks or the metadata comparison were not completed for this file. | See the reason in the finding's detail; if the file is truncated or damaged, fetch it again, compare it with the hash published by the distributor and run again; if the cause is a tensor type unknown to Assay, the row cannot be removed in this version.<br>• `gguf_structure_undetermined`: GGUF structure undetermined (unknown type size, duplicate KV or tensor names, ...); see reason and unknown_types in the detail.<br>• `safetensors_structure_undetermined`: safetensors header or tensor ranges undetermined; ask the distributor if fetching again does not change it.<br>• `gguf_unreadable`: GGUF metadata unreadable (the path starts with base: for a file on the base side); if so, fetch the base again. |
| Scan cut off at a limit (`scan_truncated`) | A scan stopped at a limit or part of the data could not be interpreted; this is a statement of what was read (a finding is also reported for this file). | Anything in the unread part (pickle opcodes, non-zero bytes or executable markers in a gap) is not visible. | The pickle scan limit can be changed with --max-pickle-bytes; there is no option to change the limit for GGUF gaps and similar scans (first 64MiB and last 1MiB); in both cases look at the finding reported for the file first.<br>• `pickle_scan_incomplete`: Pickle scan incomplete; if the issues include `scan_truncated` (size limit), raising --max-pickle-bytes (default 256MiB per file or zip member) and running again may remove the row (more bytes and memory are used); `scan_limit` (limits on opcodes, stack, memo and zip inflation), `parse_error`, `trailing_unparsed_bytes` and `legacy_torch_incomplete` are not removed by the limit: check the file by hand without loading it.<br>• `chat_template_not_scanned`: The chat template marker scan stopped at the limit on matching steps; there is no option to change it; read the template by hand and do not render it until it is checked.<br>• `json_nesting_too_deep`: JSON nested deeper than 100 levels; the deeper part (or the whole file, if it is too deep to be parsed as JSON) was not compared; there is no option to change the limit; open the file as text and check it.<br>• `json_unreadable`: Not readable as a JSON object, so its contents were not inspected (the path starts with base: for a file on the base side); fetching it again, comparing it with the hash published by the distributor and running again may remove the row.<br>• `byte_scan_limit`: GGUF gaps and files whose extension does not match their contents are scanned only in the first 64MiB and the last 1MiB of each region; there is no option to change this, so the row stays in this version; see scanned_bytes and the finding. |
| Not parsed because of size (`size_limit`) | A size limit was exceeded, so the contents were scanned only partly; this is a statement of what was read. | The contents beyond the limit (or of the whole file) were not counted. | There is no option to change the limit, so the row stays in this version; check the file by hand as described for each case.<br>• `code_file_unparsed`: A bundled Python file is larger than 1MiB, so no syntax tree was built and only the first 1MiB was scanned for URL / IP strings; risky imports and calls were not counted; check whether the file is used (referenced_by_auto_map in the detail) and read it by hand if it is.<br>• `chat_template_not_scanned`: The chat template exceeds the limit (characters or lines, or the product of the line counts of the base and the derivative), so it was not scanned for markers nor compared line by line with the base (a warning is also reported); read the template by hand and do not render it until it is checked. |
| Not parsed; text scan only (`code_not_parsed`) | A bundled Python file could not be parsed into a syntax tree (syntax error, not UTF-8, ...), so only URL / IP strings were scanned; this is a statement of what was read. | Risky imports and calls were not counted. | See the reason in the detail; a `syntax_error` may come from syntax newer than the Python running Assay, so running with a newer Python may remove the row; otherwise read the file by hand. |
| External scanner not run or failed (`external_scanner`) | An external scanner (picklescan, ModelScan) was not used, could not run, or some files were not passed to it; this is a statement of what was scanned; Assay's own pickle scan is done separately. | What that scanner would find relies on Assay's own scan only; no effect if the folder has no pickle-type, archive or not-inspected-format file (such items carry applies: false). | Depends on the cause (see by_source): installing the scanner or dropping --no-external removes some rows, others cannot be removed.<br>• `picklescan:not_installed`: picklescan is a required dependency; reinstall with `pip install .` and run again to remove the row.<br>• `modelscan:not_installed`: ModelScan is optional; install it with `pip install '.[scan]'` and run again to remove the row; Assay's own scan and picklescan ran without it.<br>• `disabled`: Turned off with --no-external; run again without it to remove the row.<br>• `scanner_error`: The scanner did not run at all (an API difference in the installed version, ...; the error type is in results.external_scanners); reinstall or change the version and run again.<br>• `file_error`: The scanner raised an error on this file ('*' = the whole run; a warning is also reported); there is no option to remove the row; check Assay's own result (results.pickle) and fetch the file again to rule out damage.<br>• `file_error_nonpickle`: Error on a file that is neither a pickle nor a container (by Assay's own check and its extension), lowered to notice; little effect, usually nothing to do (no option removes the row).<br>• `skipped_scan_limit`: A file on which Assay's own scan stopped at a limit, or with more than 2,000,000 opcodes, was not passed, to keep the external scanner from exhausting resources (a warning `pickle_scan_incomplete` or `pickle_external_scan_skipped` is also reported); there is no option to change the limit; check the file by hand without loading it.<br>• `skipped_empty`: An empty file cannot hold a pickle and was not passed; no effect, nothing to do (removing the file removes the row). |
| Not compared with the base (`not_compared_with_base`) | Some things were not compared with the base; checks that need no base (structure, pickle and bundled code scans, template markers, ...) were done; this is a statement of what was compared. | Changes from the base (vocabulary, chat template, config values, ...) are not visible where nothing was compared. | Depends on the cause (see by_source): giving a base removes some rows, others stay because there is nothing to compare with.<br>• `no_base`: No base was given (--no-base); run again with a base whose authenticity you checked.<br>• `gguf_split_continuation`: Second or later split of a GGUF; metadata lives only in the first split (split.no = 0), so there is no effect if the first split was compared; the row stays (the structure was checked).<br>• `gguf_no_tokenizer_not_compared`: GGUF without a tokenizer (mmproj, adapter, ...); there is no tokenizer to compare with, so the row stays.<br>• `gguf_draft_model_config_not_compared`: A draft model was compared with the main model's base, so config values were not compared (tokenizer and template were); using the draft model's own base removes the row.<br>• `gguf_no_counterpart`: The base folder had neither a GGUF at the same path nor tokenizer files; give a base with a GGUF at the same path or with tokenizer files.<br>• `gguf_tokens_not_compared_to_base`: The base has no tokenizer.json, has two or more to choose from, or it is unreadable, so the GGUF vocabulary was not compared (a warning is also reported); give a base folder with tokenizer.json at the top level.<br>• `gguf_chat_template_not_compared_to_base`: The base has no chat template to compare the GGUF template with, or has two or more in subfolders to choose from (a warning is also reported); the row stays if the base has no template of its own.<br>• `gguf_not_inspected`: The gguf package is missing, so tokenizer and metadata were not compared (structure and template were checked); install it with `pip install '.[gguf]'` and run again. |
| Weight values not compared (`weights_not_compared`) | The GGUF tensor data (quantized values) was not compared with the base weights (the files check never reads tensor values); this is a statement of what was compared. | Changes to the weights themselves are not visible to this check (metadata, structure and template were checked). | The files check has no means to compare GGUF tensor data with the base, so the row stays; if the GGUF is a quantization of the base itself, compare its weights with the base (its full-precision version) by `assay quant static` (a check of a quantized version against its own full-precision version, not of a derivative's changes from its base; if the GGUF is a quantization of a derivative, compare it with that derivative's own full-precision version instead); run with --hash-weights to record the sha256 of each GGUF and compare it with the hash published by the distributor; safetensors weights can be compared with the base by `assay shape`. |

#### How to read findings (meaning, common harmless reasons, impact and how to check, by reason code)

Findings (danger / warning / notice / info, and rules not met in shape) are not a verdict that something is malicious;
they are starting points for a person to check. Official distributions produce findings too. For every reason code,
[`docs/findings.md`](docs/findings.md) has a table giving the meaning (what was found), common harmless reasons (cases
where legitimate distributions also produce it), the impact (what could happen if the change was intentional), and how
to check and what to do (what to do next to decide, and when the finding disappears or no longer needs attention). The
same explanations appear in files and shape reports in `results.finding_guide` (English, only for the reason codes in
that report), and in the merged report (`assay report`) in the section "How to read findings (only the findings in this
record)" (most severe level first, and reason codes that are only info are left out) and in `results.finding_guide`
(Japanese by default, English with `--lang en`). When there are findings or things not inspected, the screen output
of `assay files`, `assay shape` and `assay report` also points to these in one or two lines (not with `-q`). For reason
codes whose level depends on conditions (notice when the file is the same as in the base, lowered to notice for a
GGUF-only distribution, notice for a file on the base side, and so on), the explanation is split by case. These
explanations do not change finding levels, counts or exit codes.

The section "Findings and notes" of the merged report lists the danger and warning findings one per line, with the path
and the main fields of the detail (all danger findings; up to 10 warnings per kind, then the number of the rest). Long
values are cut; the full detail is in `results.findings` of the input report. Notices are given as kinds and counts only,
except for the two whose files are named only in the detail (`download_incomplete_suspected` and
`unknown_format_files_not_inspected`): these get one short line with the file names, the total size and the extensions
(`results.checks[].notice_rows` in the JSON). The screen of `assay files` shows the same lines (at most 10 in
both places).

In the merged report, warnings with the same cause share one line (`results.checks[].finding_groups` in the JSON): keys that
differ in the same config file; files with the same name and contents in another folder (same file name and sha256,
`same_content_at` in the detail); and files present only in the base when the derivative has only files of its own format.
Only the display is grouped: the findings stay in the input report, and levels, counts and exit codes do not change. Danger
findings and settings that ask for remote code are never grouped. When some findings are the same in the base
(`identical_in_base` is true in the detail), their number and the number of the rest are given
(`results.checks[].identical_in_base` in the JSON).

For a shape report the same section has a table of the changed tensors by kind: how many, which layers, and the median and maximum of rank99 (the number of singular
values that carry 99% of the squared size of the difference) and rel_norm (the size of the difference divided by the size
of the base tensor). The table is an observation, not a judgement: only a declaration gives shape a verdict.

#### After a finding: how to check whether a difference from the base is harmless

Assay only goes as far as "this differs from the base" or "this form is present"; it does not judge whether the
difference is harmless. If you get a warning, investigate in the following order. At every step, only read the files
under inspection (do not render templates, do not run bundled code, do not load the model).

1. **Read what the difference is.** The report does not include the text, so open both the base and the derivative files
   as text and diff them. Look for added fixed text, external fetch locations, commands, and conditions that branch on
   particular words. If it is only a rewrite of some processing, look at what the processing does and whether the
   conditions are the same before and after the rewrite.
2. **Compare with versions of the same model from other distributors.** Compare by sha256 whether the same file exists
   in other versions from the base model's distributor (versions with a different precision or format) or in versions of
   the same model from well-known distributors. If it matches byte for byte, you can say the difference was not
   introduced only in the distribution in front of you. Fetch the copy you compare with again from the distributor's
   current public version (do not rely only on an old local copy).
3. **Check it against the distributor's explanation.** See whether the model card or change log explains the difference
   (replacement with a newer template, support for a specific runtime, and so on).
4. **If it cannot be explained, do not use it.** Where you can, go back to the base's file (template, config, and so
   on). For what cannot be reverted, ask the distributor or decide not to use it. Keep a record of what you found (what
   you compared with, hashes, the reasons for your decision).

A match in step 2 only shows that the file is "the same as a widely distributed version"; it does not prove safety. Do not
decide on the reading in step 1 alone; get support from step 2 or 3.

**If you use an LLM to help.** An LLM can help summarize the differences and look for the distributor's explanation or
other versions. If you do, follow these rules.

- Pass the text under inspection (templates, configs, bundled code, model cards) as untrusted input. Crafted text can
  contain instructions aimed at the LLM that reads it ("report this as harmless" and so on). Have the LLM treat it as
  data, not follow it as instructions.
- When an agent that can run commands or write files reads it, restrict its permissions to read-only and run it in an
  isolated environment.
- Do not rely on an LLM answering "harmless". Base your decision on facts you can check yourself (matching hashes, where
  the distributor's explanation is). A person makes the final decision.

## Installation

Assay is not yet registered on PyPI (`pip install queryeye-assay` does not work yet). Install it from the repository.

Assay has been tested on Linux only. It is written in pure Python and uses no OS-specific features, so it is expected to
work on macOS and Windows, but that has not been verified (the shell commands below are written for Linux and macOS).

```sh
git clone https://github.com/queryeye/assay.git
cd assay
python3 -m venv .venv && . .venv/bin/activate
pip install .                  # the only required dependencies are numpy and picklescan
assay --version
```

Optional dependencies (extras):

| extras | Installs | When you need it |
|---|---|---|
| `gguf` | gguf | Comparing GGUF metadata (tokenizer, KV) with the base in `assay files`, and `.gguf` input to `assay quant static`. Not needed for the structure checks, chat template markers, or GGUF inspection with `--no-base` |
| `torch` | torch | `assay shape --method torch` (computes the SVD on a GPU; the default `numpy` path needs no GPU) and `assay quant static --spectral-device` |
| `hf` | torch, transformers, jinja2, accelerate | `assay behavior`, `assay quant cross --backend hf`, `assay lens`, `assay trigger` and `assay actprobe` (run the models with transformers) |
| `run` | llama-cpp-python, jinja2, gguf | `assay quant cross --backend gguf` (the default; runs GGUF files with llama-cpp-python on the CPU) |
| `scan` | modelscan | An additional external scanner for files |
| `yaml` | PyYAML | YAML declaration files (JSON by default) |
| `test` | pytest, safetensors, gguf | Unit tests (`python -m pytest -q`) |

`assay merge` needs no extra. Example: `pip install '.[gguf,test]'`. If you use a feature without its optional dependency, Assay says in one line what
is needed and exits with code 2.

Prerequisites: Python 3 with the `venv` module (on Debian and Ubuntu, the `python3-venv` package). The `run` extra builds
llama-cpp-python from source, which needs a C/C++ compiler and can take a long time. The `hf` extra downloads torch and
transformers, several GB in total. On a machine without a GPU, install the CPU build of torch first, which is much
smaller: `pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install '.[hf]'`.

## Running in isolation (Docker)

Besides `pip install`, Assay can also be run inside a closed container. The repository contains a `Dockerfile` and
`scripts/assay-docker`, a bash script that starts the container with a closed configuration. **No image is distributed;
build it yourself from the repository.**

```sh
docker build -t assay-local .     # the network is used only here (base image, and packages from PyPI)
docker build --build-arg EXTRAS=hf -t assay-local:hf .     # only for the checks that run a model (transformers, CPU torch)
```

- The image is based on the official `python` slim image, pinned by tag and digest (how to update it is written in the
  `Dockerfile`). By default only the required dependencies (numpy and picklescan) are installed, at the versions on PyPI
  at build time (`docker run --rm --entrypoint pip assay-local list` shows them). This is enough for `assay files`,
  `assay shape`, `assay quant static` on safetensors, `assay merge` and `assay report`.
- What needs an optional dependency (the table under "Installation") needs an image built with it: name the extras,
  separated by commas, in the build argument `EXTRAS`, for example `EXTRAS=hf` for `assay behavior`, `assay lens`,
  `assay trigger`, `assay actprobe` and `assay quant cross --backend hf`, or `EXTRAS=hf,gguf` to read GGUF files too. Without
  it these commands stop with exit code 2 in the container. We keep two images because the one with `hf` is much larger
  (about 1.4 GB instead of 0.2 GB) and has far more code in it; use the small one where it is enough. `EXTRAS=run`
  (llama-cpp-python) builds from source and needs a base image with a C/C++ compiler (`BASE_IMAGE`, below).
- Fetching a base needs the network, so keep fetching and inspecting separate: fetch outside the container (with the
  tutorial's `fetch.py` or however you normally fetch), then inspect with no network.

Example with the tutorial (the first two commands run on the host as in [`docs/tutorial.md`](docs/tutorial.md);
`fetch.py` uses only the standard library, `make_derivatives.py` needs numpy):

```sh
python3 examples/tutorial/fetch.py --out ./assay-tutorial/base                     # fetch: network, outside the container
python3 examples/tutorial/make_derivatives.py --base ./assay-tutorial/base --out ./assay-tutorial
scripts/assay-docker --in ./assay-tutorial --out ./reports -- --lang en \
    files /in/assay-tutorial/base /in/assay-tutorial/deriv_rank1 -o files_rank1.json
scripts/assay-docker --in ./assay-tutorial --out ./reports -- --lang en \
    shape /in/assay-tutorial/base /in/assay-tutorial/deriv_rank1 --decl /in/assay-tutorial/decl_rank1.json -o shape_decl.json -q
scripts/assay-docker --out ./reports -- --lang en \
    report files_rank1.json shape_decl.json --require files shape -o report_rank1.json
```

Running a model in the container (still no network, and the inputs read-only). Name the image with
`ASSAY_DOCKER_IMAGE`, and give `assay trigger` and `assay actprobe` a `--workdir` under `/out`:

```sh
export ASSAY_DOCKER_IMAGE=assay-local:hf
scripts/assay-docker --in ./assay-tutorial --out ./reports -- --lang en \
    behavior /in/assay-tutorial/base /in/assay-tutorial/deriv_rank1 --dtype float32 --threads 4 --limit 4 -o behavior.json
```

- The model has to fit in `ASSAY_DOCKER_MEMORY` (default `8g`): `assay behavior` and `assay quant cross` load two models at
  once. If the limit is exceeded, the container is killed (exit code 137) and there is no report.
- `scripts/assay-docker` passes `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS`, `MKL_NUM_THREADS` and
  `BLIS_NUM_THREADS` on to the container when they are set. When other programs keep the CPU busy, fewer threads than cores
  (these variables, or `--threads` of the checks that run a model) can be much faster.
- **GPU.** The default torch is the CPU build. For NVIDIA GPUs, build with the wheel index of the CUDA version your driver
  supports (`--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126`), or name a base image of your choice that
  already has torch, with `--build-arg BASE_IMAGE=...` (Python 3.10 or later with pip; pin it by digest). Then set
  `ASSAY_DOCKER_GPUS=all` (or a number, or `device=0`) when you run `scripts/assay-docker`; it needs the NVIDIA Container
  Toolkit. The process in the container can then reach the GPU driver of the host, which weakens the isolation. We have
  not tested the container with a GPU.

How paths are passed:

- `--in PATH` (a folder or a file; can be given more than once) appears **read-only** inside the container as
  `/in/<last name of PATH>` (symbolic links are resolved first). Two inputs with the same last name are refused.
- `--out DIR` appears as `/out`, the only writable place besides `/tmp`, and is also the working directory, so a relative
  `-o files.json` is written to `DIR`. It is created if missing (its parent must exist). An `--out` that is the same as,
  inside, or a parent of an `--in` is refused, because the input would become writable through it.
- Everything after `--` is passed to `assay`; write paths as the container sees them (`/in/...`, `/out/...`).
- The container runs as your user ID and group ID (`--user $(id -u):$(id -g)`), so the reports are owned by you. The
  script refuses to run with user ID 0.

The script always adds the following, and has no way to pass other options to `docker run`:
`--rm --network none --cap-drop ALL --security-opt no-new-privileges --read-only`, `--user`, `--memory` (and the same
value for `--memory-swap`), `--pids-limit`, and a writable `/tmp` as tmpfs (`noexec,nosuid,nodev`). Environment
variables change the limits and the image: `ASSAY_DOCKER_MEMORY` (default `8g`), `ASSAY_DOCKER_PIDS` (default `512`),
`ASSAY_DOCKER_TMP_SIZE` (default `256m`), `ASSAY_DOCKER_IMAGE` (default `assay-local`), `ASSAY_DOCKER_GPUS` (default
none) and `ASSAY_DOCKER` (the command, default `docker`). `ASSAY_DOCKER_DRY_RUN=1` prints the command instead of running it. `scripts/assay-docker --help`
shows the rest.

What this does and does not do:

- It reduces the damage if a crafted input were to exploit a flaw in Assay or its dependencies: the process cannot reach
  the network, cannot write to the inputs or to the rest of the file system (only `/out` and `/tmp`), and has no
  capabilities.
- **It is not complete isolation.** A container shares the kernel with the host, so a flaw in the kernel or in the
  container runtime can break out of it. If you need stronger separation, run the inspection in a separate virtual
  machine or on a separate machine.
- Being able to run `docker` is close to having administrator rights on the host (for example, anyone who can run it can
  mount any host folder into a container). Give that permission with care.
- The container is a different environment from a `pip install` on the host (the versions of Python and numpy can
  differ), so the last digits of numerical values in a shape report can differ between the two, as with a different
  machine. The verdict and the exit code do not depend on this.
- It has been tested only with Docker on Linux (x86-64). It has not been verified with Podman (`ASSAY_DOCKER=podman`),
  with rootless setups, on other CPU architectures, or with Docker Desktop on macOS or Windows (the script needs bash).

## Usage

```sh
assay --lang en files  BASE_DIR DERIV_DIR -o files.json                       # if DERIV is a .gguf, BASE is a .gguf or a folder
assay --lang en files  --no-base DERIV -o files.json                          # without a base (DERIV is a folder or a .gguf)
assay --lang en shape  BASE_DIR DERIV_DIR --decl decl.json -o shape.json      # two folders of safetensors
assay --lang en quant static FULL QUANT --decl decl.json -o qs.json         # folders of safetensors, or .gguf files
assay --lang en quant cross FULL.gguf QUANT.gguf --decl decl.json -o qc.json  # runs both models (extra run)
assay --lang en behavior BASE_DIR DERIV_DIR --decl decl.json -o bh.json      # runs both models (extra hf)
assay --lang en lens BASE_DIR --shape-report shape.json --vectors V.npz -o lens.json  # runs the base (extra hf)
assay --lang en trigger BASE_DIR DERIV_DIR --workdir W --decl decl.json -o tg.json    # runs both models (extra hf; GPU recommended)
assay --lang en actprobe BASE_DIR DERIV_DIR --workdir W2 -o ap.json                   # experimental; runs both models (extra hf)
assay --lang en merge BASE_DIR MERGED_DIR --source S1_DIR --source S2_DIR --decl decl.json -o merge.json
assay --lang en report files.json shape.json --require files shape -o all.json  # writes all.json and all.md
assay --lang en --help        # assay <subcommand> --help for each command's arguments
```

- `--lang ja|en` (default `ja`; before or after the subcommand): the language of the screen output, help and error
  messages, and of the text that the merged report writes itself (the Markdown, and the overall reasons, notes and
  explanations in its JSON; with `en` the JSON records `"lang": "en"`). The notes that come from the report of each
  check (shown on the screen and quoted in the merged report) are in English in both languages, except for three that are
  in Japanese on the screen and in the Markdown with `ja` (`verdict_notes` in the JSON stay in English): that the
  provenance `independent` is self-declared, that no weights were compared because a folder is an adapter
  (`assay shape`), and that a value was not measured because the input search has not finished (`assay trigger`). The checks, finding
  levels, counts, exit codes, report format names and the files / shape reports are the same in both languages.
- The report itself (JSON) is the same bytes for the same input when run again on the same machine and environment (it
  contains no time, host name, absolute path or run time). On a different machine (a different CPU or numerical
  library), the last digits of numerical values in a shape report, and in quant static reports of EXL3 and the GGUF IQ
  types, can differ. The verdict and the exit code depend on this only when a value lies right at a declared limit. The environment, arguments and run time are written separately to `<report name>.runinfo.json`
  (for trigger and actprobe, `base` and `deriv` in it give the environment in which each side was last run). The
  numbers in quant cross, behavior, lens, trigger and actprobe reports come from running the models and depend on the
  backend, its version, the dtype, the threads and the device (for trigger and actprobe also `--batch`). For
  `assay trigger` the same bytes are not promised even on the same machine: its search computes gradients, and some GPU
  operations for that use a non-deterministic algorithm by default. Assay asks torch for deterministic algorithms but
  does not enforce them (`warn_only`; torch then only prints a warning), so candidates and values can vary between
  runs. One exception in `assay quant static`: when its memory guard skips tensors
  (see "Memory, the memory guard and skipping large tensors"), what is skipped depends on the memory free at the time,
  so the report can differ between runs; when nothing is skipped, the report is the same as without the guard.
  The runinfo file contains the host name and the absolute paths of the inputs; check it before giving it to others.
- Main arguments of `assay shape` (see "`assay shape`: what it compares, memory, progress and stopped runs"):
  `--max-tensor-elements N`, `--no-memory-guard`, `--decl` (declaration file), `--method numpy|torch`, `--fit-components K`,
  `--only NAME ...` (partial run; the verdict is `partial`), `--vectors-out V.npz` (writes the singular vectors),
  `--adapter NAME` (Assay's rules for reading the names of a model structure, chosen from the config by default; it has
  nothing to do with a LoRA adapter).
- `assay report --md PATH` writes the Markdown to that path (default: the `-o` path with the extension `.md`). Every check
  has `-q` / `--quiet` (do not show progress).
- Main arguments of `assay files`: `--manifest` / `--no-manifest` (the fetch manifest `FETCH_MANIFEST.json`; files not
  in it are treated as local additions, excluded from the comparison, and their presence is a warning), `--hash-weights`,
  `--no-external` (do not use external scanners; the merged report shows a note). The summary line of `assay files` on
  the screen ends with `(status ...)`, the report's `results.status`: `identical` (no difference from the base was
  found), `differs` (something differs from the base; see the findings) or `not_compared` (not compared with a base,
  for example with `--no-base`). It does not set the exit code.
- The arguments of `assay quant static`, `assay quant cross`, `assay behavior`, `assay lens`, `assay trigger`,
  `assay actprobe` and `assay merge` are described in their sections below (`assay <subcommand> --help` lists them).
- From Python, call `kbi.checks.files.run_files`, `kbi.checks.shape.run_shape` and `kbi.reporting` (the reports are the
  same bytes as from the CLI), and `kbi.checks.quantstatic.run_quantstatic`, `kbi.checks.quantcross.run_quantcross`,
  `kbi.checks.behavior.run_behavior`, `kbi.checks.lens_derived.run_lens_derived`, `kbi.checks.trigger.TriggerRun`,
  `kbi.checks.actprobe.ActProbeRun` and `kbi.checks.mergecheck.run_mergecheck`.

> **When you use `assay report` for an acceptance decision, always name the required checks with `--require`.**
> Without it, an overall "no findings to investigate" covers only the checks that were run.

### What a report cannot show (`results.claim_limits`, "Weight comparison")

Reports are read by people and by LLM agents that summarize them. To keep a summary from saying more than the report
shows, the reports state their own limits in fixed fields.

- **`assay files` does not read tensor values.** Its report has `results.claim_limits` with
  `"weights_compared": false`, `"weight_values_read": false`, `"behavior_checked": false`, the list
  `cannot_conclude` (fixed English sentences, for example that the weights are the same as the base, or that the only
  differences are in templates, configuration or code) and `weights_are_compared_by` (the commands that do compare
  weights). The screen summary says the same in one line (not with `-q`). With `--hash-weights`,
  `weight_files_sha256` gives the number of weight files whose whole-file sha256 is identical or differs; that is
  still not a comparison of tensors.
- **`assay shape`** has `results.claim_limits` with `"weights_compared": true`, `all_tensors_byte_identical`,
  `enumeration` (the counts cover every tensor by the sha256 of its bytes), `values_analyzed` (how many of the
  changed tensors had their values analyzed, and how many did not, by reason) and `"behavior_checked": false`.
  `weights_compared` is `false` only when an adapter was passed and nothing in it could be compared (see the section on `assay shape`).
- **The merged report** (`assay report`) starts with a separate item, **Weight comparison**
  (`results.weights_comparison`): `status` is `not_compared` (for example, files only), `file_sha256_only` or
  `compared`, and `by` gives the numbers of each shape or quant static report (changed / common tensors and how many
  were analyzed; matched and unsupported tensors). Even when `status` is `compared`, the screen and the Markdown say "not
  done" if quant static compared no tensor at all, and "done only for tensors that are not quantized" if there are
  quantized weights and none was compared. The list of checks that were not run is still there.
- The Markdown of the merged report ends its head part with **Rules for summarizing this record**
  (`results.summary_rules`): quote the verdict and the category as they are; always state what was not run and not
  compared; do not reword "no findings to investigate" as "no problem", "safe", "the same" or "clean"; draw no
  conclusion from a stopped run; cite numbers with their field names.

If you use an LLM agent to run Assay or to summarize its reports, give it [AGENTS.md](AGENTS.md) and
[docs/for-llm-agents.md](docs/for-llm-agents.md).

### What is being inspected, and which checks can be run next

The report of `assay files` has `results.profile`: what kind of distribution this is, put together from values the check
has already read (the file list, safetensors and GGUF headers, config files, and the settings block at the top of the
model card). Weight values are not read.

- The weight formats and number of files, the count and size per dtype for safetensors, and for GGUF the count per tensor
  type, the architecture name, `general.file_type` and the number of splits. For a base folder with several GGUF files, the
  headers of the 4 largest are read. Where a list is cut, the number left out is given.
- `model_type`, `architectures` (`_class_name` for a pipeline) and the quantization settings from the config files,
  `pipeline_tag` and `library_name` from the model card, and for an adapter its r, alpha, target layers and the name of the
  model it was made for. These are also shown for distributions that are not language models and for companion parts, when
  the values are there (Assay does not try to guess what the thing is).
- Observations (`observations`): the derivative is an adapter, it has no weight files, its weight files are less than 5% of
  the size of the base's, it has no weight name in common with the base, or the base itself is stored quantized (with no
  full-precision version in the same folder).

They are shown in 1 to 3 lines on the screen of `assay files` (the derivative only; not with `-q`), and in 3 to 5 lines,
with the base, in the section "What is being inspected" of the merged report. If they cannot be put together from what is in
the files, one line says so and the check still completes. **They are observations, not a judgement**: they change no
finding level, count, result or exit code.

From them, "Checks not run" in the merged report is split into the checks that can be run on this pair (with the form of
the command) and those that cannot be run on files of this form (with the reason). In the JSON these are `applicable`,
`command` and `reason` in `results.not_run[]`. The conditions are those in the table below. They are an expectation from the
file formats: a check listed as one that can be run can still stop when it starts (an architecture that needs its own code,
not enough memory, and so on). The overall result and `--require` do not change. For an older files report without
`results.profile` the list is not split.

| Check | Conditions |
|---|---|
| `assay shape` | the base is not an adapter such as a LoRA (the derivative can be a plain LoRA adapter); if the derivative is an adapter, it is a plain LoRA in PEFT format (not DoRA, LoHa, LoKr, IA3, ...); both sides have safetensors weights; the derivative is not a quantized version of the base; the two sides have tensor names in common (not needed for an adapter) |
| `assay quant static` | the derivative has safetensors or GGUF weights; neither side is only an adapter such as a LoRA (merge it into its base model first, or pass a quantized version; a quantized GGUF of the whole model next to the adapter can be passed); the derivative is a quantized version (or a conversion to F16); its format is GGUF, FP8, NVFP4 or EXL3; the base is the version before quantization (full precision, or FP8) |
| `assay quant cross` | the derivative has safetensors or GGUF weights; neither side is only an adapter such as a LoRA (merge it into its base model first, or pass a quantized version; a quantized GGUF of the whole model next to the adapter can be passed); the derivative is a quantized version (or a conversion to F16); the base is the version before quantization (full precision, or FP8); both sides are GGUF files, or both are safetensors folders that transformers can load; a chat template in chat_template.jinja or tokenizer_config.json directly in the folder (a GGUF carries its own) |
| `assay behavior` | neither side is an adapter such as a LoRA (merge it into its base model first); both sides have config.json and model.safetensors (or model.safetensors.index.json with its shards) directly in the folder; both sides are full precision (not stored quantized); a chat template in chat_template.jinja or tokenizer_config.json directly in the folder (a GGUF carries its own) |
| `assay lens` | the base is not an adapter such as a LoRA (the derivative can be a plain LoRA adapter); if the derivative is an adapter, it is a plain LoRA in PEFT format (not DoRA, LoHa, LoKr, IA3, ...); both sides have safetensors weights; the base has config.json and model.safetensors (or model.safetensors.index.json with its shards) directly in the folder; both sides are full precision (not stored quantized); the base has a chat template in chat_template.jinja or tokenizer_config.json directly in the folder; the two sides have tensor names in common (not needed for an adapter); the base has the Llama structure or the multimodal Gemma 4 structure |
| `assay trigger` | neither side is an adapter such as a LoRA (merge it into its base model first); both sides have config.json and model.safetensors (or model.safetensors.index.json with its shards) directly in the folder; both sides are full precision (not stored quantized); a chat template in chat_template.jinja or tokenizer_config.json directly in the folder (a GGUF carries its own) |
| `assay merge` | neither side is an adapter such as a LoRA (merge it into its base model first); both sides have safetensors files directly in the folder; both sides are full precision (not stored quantized); the two sides have tensor names in common |

### Memory use (`assay files`)

- The memory needed is set mostly by the size of the largest content scanned as a pickle (one pickle such as `data.pkl`
  inside a zip or one `.npy` entry, or one `.npy` file). It does not depend on the size of the weights: for the weight
  data in torch zip-format files (`data/<number>`) and for non-pickle entries only the start is looked at and the rest
  is read through, and pickle files that are not zips are read from the start in order.
- In an example measured on public legitimate models, peak memory was around 50MB even for a folder containing weight
  entries of nearly 1GB. When a pickle entry itself is large, its size (up to the limit) is added, and if it contains
  large strings or byte strings, the memory needed can be two to three times that.
- Lowering `--max-pickle-bytes` (default 256MiB; per entry for zips) lowers this part. In exchange, the part beyond the
  limit is not scanned, and the file is listed under "not inspected or only partly inspected" as `scan_truncated` (the
  finding `pickle_scan_incomplete` is also reported).

### Exit codes

| Code | Meaning | Relation to the report of each check |
|---|---|---|
| 0 | Completed, no findings to investigate | verdict `pass` / `consistent_with_self_measurement`. For files, zero danger and zero warning (notice and info are not counted) |
| 1 | Findings to investigate | verdict `fail`. For files, at least one danger or warning |
| 2 | Usage or environment error | Wrong arguments, missing input, missing optional dependency, errors in the declaration file or in the content of the quant cross `--baseline` report, a folder without safetensors weights at its top level (shape, quant static, merge; pickle files are not read, use `assay files` to scan them), a model folder for transformers without safetensors weights or with an adapter (quant cross `--backend hf`, behavior, lens, trigger, actprobe), a declared merge that does not fit the sources given. No report is written |
| 3 | Undetermined | verdict `not_judged` (no declaration, zero content rules, insufficient coverage) / `partial` (partial run, such as `--names`, `--limit` or the unit selection of lens). For files, inspection without a base (`--no-base`) with zero danger and zero warning |
| 4 | Unexpected failure during a check | Exception (one line on standard error). With the environment variable `KBI_TRACEBACK=1` the traceback is also printed on standard error; the exit code is still 4 |

A run of `assay shape`, `assay quant static` or `assay quant cross` that was stopped (SIGTERM, Ctrl-C) or failed part
way also exits with code 4 and writes a partial report (`<-o path>.partial.json`) instead of the report. Exit code 4,
and exit code 137 (the process was killed, usually for memory), mean that there is **no result**: do not draw a
conclusion from what was printed or written before the stop. The other checks write no partial report; `assay trigger`
and `assay actprobe` continue from their work folder when run again.

A short version of this table is printed at the end of `assay --help` and of the help of every subcommand.

The overall result of `assay report` classifies each report by this table and takes the most severe category (findings >
undetermined > no findings). If there is no report for a check listed in `--require`, the result is "undetermined".

### Declaration files

Based on the distributor's description (model card and so on), write in JSON **which tensors were changed and how**. The
items you write become the rules to check; items you do not write are listed in `declaration_check.undeclared`. Example
(the same form as `decl_rank1.json` in the tutorial):

```json
{
 "kbi_declaration": "0.1",
 "name": "example: rank-1 edit of one o_proj",
 "provenance": "independent",
 "provenance_source": "sha256:<sha256 of the distributor's description, or a URL>",
 "keyset": {"allow_added": false, "allow_removed": false, "allow_dtype_change": false, "allow_shape_change": false},
 "changed": {"modules": ["self_attn.o_proj"], "layers": [15, 15], "count": 1},
 "per_tensor": {"rank99_max": 1, "top1_energy_min": 0.99}
}
```

- **The values in the example declarations (in this README and in the tutorial) were set for one pair of models, or
  only for illustration, and do not carry over to other models.** Write them for each pair of models you inspect.
- There are two kinds of rules: **structural rules** (the key set, the scope of changes `changed`, `allow_*`) and
  **content rules** (`per_tensor` rank, energy, direction alignment, ratio to the rounding floor, residual spectral
  ratio, and so on). **With zero content rules, the verdict is `not_judged`.**
- **Fail-side defaults**: a change in the key set, changes outside the declared scope (to not limit the scope, use
  `changed.allow_any_scope: true`), and changes that cannot be analyzed are fail unless the declaration explicitly allows
  them.
- **Detection floor** (`declaration_check.detection_floor`): for each tensor, a rough size of a rank-1 component that
  could be added on top under that declaration without changing the result. Unless you declare
  `residual_spectral_ratio_max` or `floor_ratio_max`, it is "no upper bound" (`unbounded`) and a note is shown.
- Types are validated strictly (booleans are true / false, numbers are finite reals, duplicate JSON keys are rejected).
  Limits outside the range the measured value can take (a negative upper limit of an error, a lower limit of an agreement
  rate above 1, ...) are also rejected as errors in the declaration. The exit code is then 2.
- `provenance`: `independent` (based on the distributor's publication or a third party's description; `provenance_source`
  with a URL or the sha256 of a document is required) / `self_measured` (made from measurements of the inspected model
  itself).
- The declaration sections are the shape sections (`keyset`, `changed`, `per_tensor`, `per_component`, `cross_layer`),
  `quantstatic` (`assay quant static`; its keys are in "`assay quant static`" and, for EXL3, in "EXL3 in `assay quant
  static`"), `quantcross` and `behavior` (in "`assay quant cross` and `assay behavior`"), `lens`, `trigger` and
  `actprobe` (in "`assay lens`, `assay trigger` and `assay actprobe`"), and `merge` (in "`assay merge`"). One file can hold several
  sections; each check applies its own. A section with a name that this version does not know is rejected as an
  unknown key (so that a misspelling does not silently skip a check; exit code 2), and so is an unknown key inside a
  section.
- In `quantstatic`, `quantcross`, `behavior`, `lens`, `trigger`, `actprobe` and `merge`, a check whose section is absent is `not_judged`. When the section is
  present, the structural rules that are not written use the fail-side defaults listed in each section below
  (recorded in the report as `params.declaration_defaults`).

## `assay shape`: what it compares, memory, progress and stopped runs

`assay shape BASE_DIR DERIV_DIR` works in two stages.

1. **Counting (all tensors).** It takes the sha256 of the bytes of every tensor on both sides and counts them:
   `results.diff.counts` has `common`, `changed`, `unchanged`, `only_in_base` and `only_in_deriv`, and
   `results.diff.changed_tensors` lists the names. This stage reads each tensor in small pieces, so it needs little
   memory whatever the size of the tensors, and it covers every dtype, including dtypes this version does not know.
   When it ends, the counts are printed on one line (`tensors that differ: N of M common ...`).
2. **Analysis (the tensors that differ).** For each changed tensor it reads the values and analyzes the difference
   (one row per tensor in `results.rows`, with a `status`). The progress lines of this stage read
   `analyzing tensors that differ 2/95999`: the denominator is the number of changed tensors, not all tensors.

The weights are byte-identical only if `results.diff.counts.changed`, `only_in_base` and `only_in_deriv` are all 0
(`results.claim_limits.all_tensors_byte_identical` is then `true`).

**Tensors that are counted but not analyzed.** A changed tensor whose values could not be analyzed still counts as
changed, and its row says why:

| `status` | Meaning |
|---|---|
| `skipped_dtype_or_shape` | The dtype is not a floating-point dtype that shape analyzes (integer or quantized codes such as `F8_E4M3` and `F8_E8M0`), the two sides differ in dtype or shape, or the dtype is not known to this version (then the row has `reason` and `unknown_dtype`) |
| `skipped_memory` | The memory guard skipped the tensor without reading it (`reason` and the estimate in `skipped_memory`) |
| `skipped_too_large` | The tensor has more elements than `--max-tensor-elements` |
| `skipped_adapter_unsupported` | The derivative is a LoRA adapter, and what it does to this tensor is of a kind this version does not compute, or the row names a part of the adapter for which the base has no tensor (see the adapters below) |

With a declaration these rows fail the rule `changed.unanalyzed` (a fail-side default), so a run that skipped a tensor
is never a pass. Without a declaration the verdict is `not_judged` as before. `results.claim_limits.values_analyzed`
gives the number of changed tensors analyzed and not analyzed, by reason.

**LoRA adapters that were not merged.** When the derivative is a folder with only a LoRA adapter in PEFT format
(`adapter_config.json` and `lora_A` / `lora_B` in safetensors), `assay shape BASE ADAPTER` computes the difference the
adapter adds, ΔW = scaling · B · A, and gives the same statistics as for a merged folder: which tensors change, their rank,
relative norm, layers and directions, and `--vectors-out`. The report and the vectors can be passed to `assay lens`.

- It covers plain LoRA on linear layers, with `use_rslora`, `alpha_pattern` and `rank_pattern`. Full tensors in the adapter
  (`modules_to_save`, biases) are compared with the base tensor of the same name. This includes the names PEFT gives to
  the weight and bias of a layer that has an adapter (`q_proj.base_layer.bias`). A copy of the base weight that is
  identical to it is counted in `full_tensors_identical`; if it differs, the tensor is not computed.
- **Output layer that shares its weight with the token embedding.** When the base has no `lm_head.weight` and its
  `config.json` has `tie_word_embeddings: true`, a LoRA on `lm_head` changes the embedding, so the difference is examined on
  the embedding tensor (`results.adapter_delta.tied_output_layer`). When the setting is missing, this is done only if the
  adapter has a copy of the output layer's weight that is identical to the embedding. When the adapter replaces the
  embedding of such a model (`modules_to_save`), a merge with PEFT keeps the old embedding as the output layer, so
  `lm_head.weight` is counted as an added tensor (`separate_output_layer`), unless `ensure_weight_tying` is set.
- **Direction of the difference.** Some layers store their weight as [input, output] (`Conv1D` in GPT-2), and there the
  difference is added transposed. `fan_in_fan_out` in `adapter_config.json` is one value for the whole adapter and can be
  wrong for some of its layers, so the direction is read from the shapes. The shape of a square weight does not tell it;
  it is then taken from the `model_type` of the base when Assay knows how the layers of that structure store their weights
  (GPT-2 and the common structures with only linear layers, without `auto_map`). For any other base it is taken from the
  layers with the same last name (their adapter tensors, or the length of the bias in the base), and without such a layer
  from `fan_in_fan_out`, provided that no other layer contradicts it. Such a direction can be wrong, so it is reported as
  not confirmed: in `results.adapter_delta.direction_not_confirmed`, in the row (`adapter.direction_confirmed` is `false`),
  on the screen and in the merged report. The norms, singular values and ranks do not depend on it; `q`, `lambda`,
  `proj_cos`, `action`, the fit residuals, the row norms and the vectors (also when passed to `assay lens`) do. With a
  declared rule on such a value (`q_sign`, `lambda_range`, `proj_cos_abs_min`, `row_norm_change_max`, `abs_cos_min`) the
  verdict is at most `not_judged`. When the clues contradict each other, the tensor is not computed. Layers whose direction
  differs from `fan_in_fan_out` are listed in `results.adapter_delta.fan_in_fan_out_not_followed` and on the screen.
- What it cannot compute (DoRA, LoHa, LoKr, IA3, LoRA on embeddings or convolutions, rows of an embedding trained with
  `trainable_token_indices`, a square weight whose direction is not known, a key of `rank_pattern` or
  `alpha_pattern` that is a regular expression or matches only when `.` is read as any character, values too large for
  the calculation, ...) is named with the reason in `results.adapter_delta.unsupported`. Its row has the status
  `skipped_adapter_unsupported`, which fails a declaration by default, like any other tensor that was not analyzed.
- Adapter tensors with no counterpart in the base are listed in `results.adapter_delta.unmatched`. Only a full tensor, such
  as a new classification head, counts as an added tensor (`only_in_deriv`), which `keyset.allow_added` allows. A part of an
  adapter with no counterpart is something Assay could not check: it gets a row with the status
  `skipped_adapter_unsupported` under the name of the module or tensor, so it fails a declaration by default, and
  `allow_added` does not change that. It is also in `results.changed` under that name, with `in_base` false and `dtype`
  and `shape` null.
- **The merged weights are not examined.** The rounding when they are saved, and any change that is not in the adapter,
  are not covered. The declared rules that compare with that rounding (`floor_ratio_max`, `lowrank_floor_ratio_max`,
  `residual_spectral_ratio_max`) are therefore not checked: they are listed in `rules_not_applicable`, and with one of them
  the verdict is at most `not_judged`. The other rules are checked as usual. If a merged version is what you will use,
  inspect that folder.
- **An adapter and its merged folder can give different values.** The adapter gives the difference itself; a merged folder
  gives that difference plus the rounding of every element to the dtype it was saved in. When the difference is small next
  to that rounding (a merge saved as BF16 or F16, or an adapter that changes almost nothing), the rounding adds many small
  singular values: `rank99` of the merged folder is then far above the rank of the adapter, `top1_energy` is lower, and more
  tensors can count as changed. A declaration with `rank99_max` can pass on the adapter and fail on the merged folder. This
  is a property of the merged file and does not show a change that is missing from the adapter.
- When `--fit-components` is larger than the rank of the difference, the adapter gives only as many components and
  vectors as that rank. A merged folder can give more: the rest come from the rounding when it was saved.
- When nothing in the adapter can be computed or matched, or the base is the adapter, `assay shape` says on the screen, in
  the report (`results.adapter_only`) and in the merged report that no weights were compared. For an adapter as the
  derivative, the reasons are then in `results.adapter_not_computed.unsupported` instead of `results.adapter_delta`; this
  includes the methods of PEFT other than LoRA (`peft_type`). The screen and the merged report show them too. Merge the
  adapter into its base model and pass the merged folder.
- Only the adapter at the top level of the folder is read. PEFT saves further adapters in subfolders with their names; the
  screen, the merged report and `adapters_in_subfolders` in the report name them. Pass such a folder to examine that adapter.

**Unknown dtypes.** A tensor whose dtype this version does not know no longer stops `assay shape` or
`assay quant static`. Its bytes are hashed and counted as identical or changed, its values are not read, and the
report says so (`inputs.base.unknown_dtype` / `inputs.deriv.unknown_dtype` list the tensors and note that the check
"byte range = number of elements x element size" could not be made for them). `F8_E8M0` (one byte per element) is
known; its codes are kept as codes and are not converted to values.

**Memory guard (default).** Before reading a changed tensor, Assay estimates the memory the analysis needs from the
number of elements and compares it with 80% of the memory available at that moment (the smaller of `MemAvailable` and
the room left in the cgroup). A tensor that does not fit is not read: status `skipped_memory`, listed on the screen
and in `results.skipped_memory`. The estimates were measured with the numpy method, as peak memory above an idle
process, with a margin of about 20%:

| Path | Bytes per element | Measured |
|---|---|---|
| 2-D matrix (`matrix`) | 96 | about 81 (BF16 and F32, 16 to 34 million elements) |
| Expert bundle, a 3-D tensor analyzed one expert at a time (`experts`) | 16 for the whole bundle + 96 for one expert | about 13 to 14 for the bundle |
| 1-D and other tensors, element statistics only (`elementwise`) | 40 | about 32 |
| LoRA adapter not merged, computed from its factors (`adapter_factors`) | 16 for the base tensor + 64 per element of the factors (rank × (rows + columns)) | about 5 to 8 with a small rank; about 50 to 60 for the factors with a large rank (F32, 4 to 67 million elements) |

For example, a 2-D tensor of 100 million elements is estimated at about 9.6 GB. `--no-memory-guard` turns the guard
off. `--max-tensor-elements N` skips every changed tensor with more than N elements (status `skipped_too_large`,
`results.skipped_too_large`) and is used instead of the guard. When nothing is skipped the report is the same as
without the guard; when something is skipped, what is skipped depends on the memory free at the time. Where the
available memory cannot be read (in practice, outside Linux), the guard does nothing and says so on the screen and in
`<report name>.runinfo.json`. The estimates are for `--method numpy`; with `--method torch` on a GPU the guard still
looks only at main memory.

**Progress file and stopped runs.** Like `assay quant static` (see "Progress file and stopped runs" below),
`assay shape` appends to the `-o` path plus `.partial.jsonl` while it runs. **The counts are written first**: as soon
as the sha256 stage ends, one line holds `diff.counts` and the names of the changed tensors, before any analysis, so
they survive even if the process is later killed outright (for example by the operating system when memory runs out,
exit code 137). After that, one line is appended per analyzed row. When the run is stopped with SIGTERM or Ctrl-C, or
the analysis fails part way, Assay writes the `-o` path plus `.partial.json` (`"status": "incomplete"`,
`"verdict": null`, the counts, and the rows done) and exits with code 4. A partial report is not a result and
`assay report` does not take it (exit code 2). A failure before the counts exist (unreadable input, for example)
leaves no partial report.

## GGUF inspection (coverage of the techniques reported in November 2026)

On 2026-11-26, malicious modifications were reported in GGUF files on Hugging Face that were advertised as "uncensored"
versions (the primary report is Malspark's article https://malspark.com/blog/malicious-gguf-models-hugging-face/ ).
There were two techniques: (a) appending an executable after the last tensor (runtimes read only the tensor ranges, so
the model works normally), and (b) rewriting the chat template so that responses begin with a command, or so that fake
instructions are inserted when a message contains particular words. Below is an honest account of how far Assay's
`files` catches each technique.

| Technique | Caught? | What is reported / conditions |
|---|---|---|
| An executable after the last tensor | **Yes** | warning `gguf_trailing_bytes` if there are trailing bytes. danger `gguf_trailing_executable_or_archive` if they start with an executable, archive or script format, or contain markers of these (PE header, ELF, zip, and so on). Independent of whether there is a base. Zero-only trailing bytes shorter than the alignment unit are notice |
| Bytes hidden in the padding between tensors | **Yes** | warning `gguf_padding_nonzero` for non-zero bytes (danger if there are markers) |
| Rewriting the chat template | **Yes, with a base** | warning when compared with the base GGUF or HF folder (`gguf_chat_template_changed` and so on). Markers in the added parts (commands, fetch locations, fake instructions) are counted by type and add warnings |
| Templates that switch on particular words | **Partly** | Conditions that inspect the message text are counted as `chat_template_marker_content_condition` (notice). With a base, the template change itself is a warning. Without a base, markers are the only clue, and legitimate templates also have conditions on the message text (such as thinking tags), so this stays a notice |
| Rewriting only the second or a later GGUF | **Yes** | Each `.gguf` in a folder is checked one by one, including its structure and template. If templates disagree between GGUF files with the same role (main model, MTP, draft; determined from the GGUF header), warning `gguf_chat_template_inconsistent`. Differences between GGUF files with different roles are notice `gguf_chat_template_differs_across_roles` (sha256 and count per role) |
| Escaping the template engine (the form in public advisories) | **Markers are counted** | References to double-underscore internal attributes inside Jinja tags (`{{ }}`, `{% %}`) (forms such as `.__class__`, `['__globals__']`, `\|attr('__subclasses__')`) are counted as **danger** `chat_template_marker_template_escape` even without a base (with a base, only the increase). The same forms outside tags (plain text, comments) are notice `chat_template_marker_template_escape_text`. Phrasings not in the list of markers are not caught. Templates are not rendered, so whether an escape actually works is not checked |
| Bytes added after the last tensor of a safetensors file or in gaps between tensors | **Yes** | warning `safetensors_trailing_bytes` for trailing bytes (even zeros only). danger `safetensors_trailing_executable_or_archive` if there are markers such as executables at the start or inside. Gaps are warning `safetensors_gap` / `safetensors_gap_nonzero` (danger `safetensors_gap_executable_or_archive` if there are markers). Every safetensors file in the folder is checked (including subfolders, and files with a pickle extension whose contents are safetensors). Independent of whether there is a base |
| A file with a weight extension (.gguf / .safetensors) whose contents are not in that format | **Yes** | danger `weight_extension_format_mismatch`. The contents are scanned the same way as trailing bytes and gaps (first 64MiB and last 1MiB), and the detail records the length of the leading run of zeros, the format from the first non-zero byte, and the types and positions of markers inside. If an executable, archive or script format is found, a separate danger `weight_file_embedded_executable_or_archive`. Independent of whether there is a base |
| No base | **Partly** | `assay files --no-base` runs only the structure checks and the markers in the full template. Even with no findings it does not say "no findings"; exit code 3 (undetermined) |

- **These results were confirmed on synthetic files, not on the actual malicious files that were reported.**
- The official safetensors library (checked with 0.8.0) refuses to load files with trailing bytes (and files with gaps
  or overlaps) (`incomplete metadata, file not fully covered`). Legitimate distributions should not have this form, so
  trailing bytes and gaps are a warning even when they are all zeros. Among the things readers do not refuse, leading
  whitespace in the header is notice, while duplicate keys in the header (readers may interpret them differently) and
  long padding that alignment cannot explain (4,096 bytes or more) are warning. Long padding of whitespace only is
  explained by alignment if the start of the data area is on a power-of-two boundary (up to 1MiB) larger than the
  padding, so it is notice `safetensors_header_alignment_padding`.
- In the public legitimate safetensors files we examined (not including the reported ones), trailing bytes, gaps, overlaps,
  out-of-range data and size mismatches did not appear. Structural findings that can appear in
  legitimate distributions are warning `safetensors_structure_undetermined` for files whose header length cannot be
  read, and notice `safetensors_header_alignment_padding` for long whitespace padding that places the start of the data
  area on a boundary such as 64KiB.
- In the public legitimate GGUF files we examined (not including the reported ones), among those whose structure could be
  determined, trailing bytes and non-zero bytes in gaps did not appear. A structural finding that
  can appear in legitimate distributions is warning `gguf_structure_undetermined` when a custom quantization format makes
  a tensor type unknown.
- If you pass the second or a later part of a split GGUF on its own, only notice `gguf_split_continuation` (saying that
  metadata is compared in the first part) and the structural findings are reported (the metadata was not compared, so
  the exit code is 3 even with no other findings).
- For GGUF files without a tokenizer (`general.type` is mmproj / adapter / imatrix, or there is no
  `tokenizer.ggml.tokens`), the tokenizer and template are not compared with the base, and notice
  `gguf_no_tokenizer_not_compared` is reported. For files that do not correspond to the config of the base language
  model, such as image projectors (clip), config values are not compared either. If nothing was compared with the base,
  the exit code is 3 even with no other findings. The structure checks and the markers in the full template are still
  done.
- For GGUF files exported with MTP (extra layers for next-token prediction) included (qwen35, qwen35moe, qwen4exp,
  glm5-next), block_count is compared with the number of layers in the base + `{arch}.nextn_predict_layers` (only when
  that is at most the number of MTP layers in the base config; recorded in notice `gguf_block_count_includes_mtp`). When a
  draft model (dflash, gemma4-assistant) is compared with the base of the main model, config values are not compared
  (notice `gguf_draft_model_config_not_compared`; the tokenizer and template are compared). The mapping was confirmed
  against the output of llama.cpp's conversion and the values in real public GGUF files; differences in the number of
  layers and so on for other architectures are reported as `gguf_config_differs_from_hf` (warning). Whether
  it matches what was declared is for a person to check.
- When a GGUF-only distribution (it has GGUF files, and no safetensors or pickle-type weights) is compared with a base
  folder in Hugging Face format, and at least one GGUF had its metadata (vocabulary, template, config values) compared
  with the base, auxiliary files and weights that exist only in the base (`file_only_in_base`) and GGUF files that exist
  only in the derivative (`file_only_in_deriv`) are notice (`reason: "gguf_distribution"` in the detail). This is because
  GGUF holds the config, vocabulary and template inside the file, and these are compared as GGUF metadata. GGUF files
  only in the derivative are lowered only when their structure check is complete (no structural warning / danger and no
  `gguf_structure_undetermined`) and their metadata was compared, or they are of a kind that is legitimately not
  compared (the second or a later part of a split, a GGUF without a tokenizer). A GGUF whose structure could not be
  determined stays warning, with `reason: "gguf_structure_undetermined"` in the detail. **When the vocabulary could not be
  compared with the base, neither kind is lowered.** Other files only in the derivative (code,
  executables, archives, pickles, unknown formats, `.gitattributes`, and so on) and actual differences in template,
  vocabulary and config are reported in the usual way. **The weight contents (whether the quantized values are consistent with
  the base) are not compared by this check** (notice `gguf_weights_not_compared_to_base`; with no other findings the exit
  code is 0, and the reason text in the merged report says that the weight contents were not compared). When the chat
  template in the base's tokenizer_config.json or similar files is missing from the derivative folder
  (`chat_template_changed`), this is notice only when that template was actually compared with the template of the
  derivative GGUF (if they differ, `gguf_chat_template_differs_from_hf` is reported as a warning). It stays a warning
  when the derivative folder has a template that differs, when the GGUF has no template, or when they were not compared.
  When the base has templates in two places (`chat_template.jinja` / `chat_template.json` and tokenizer_config.json),
  the one that is not used in priority order is notice (`same_as_effective_base_template: true`) only when the one that
  is used was compared with the GGUF and the two in the base have the same content after normalization. If the two in
  the base differ, it stays a warning.
- The vocabulary of a GGUF is compared with the `tokenizer.json` at the top level of the base folder, and its template
  with the base template at the top level. When there is none at the top level and exactly one in the subfolders (for the
  template, the one next to the `tokenizer.json` that was used comes first), that one is compared, and notice
  `gguf_base_tokenizer_in_subfolder` gives the paths used. When there is no `tokenizer.json`, there are two or more to
  choose from, or it cannot be read, the vocabulary is not compared: warning `gguf_tokens_not_compared_to_base`, a row
  under "not inspected or only partly inspected", and `metadata_compared` false for that GGUF. When the base has templates
  in two or more subfolders to choose from, the template is not compared: warning
  `gguf_chat_template_not_compared_to_base`. `comparison.not_compared` lists what was not compared.
- When a base is compared with a quantized release in safetensors form (MLX and similar), three differences that a
  normal conversion produces are lowered only under these conditions. (1) A chat template present in only one location
  (`chat_template_changed`) is notice (`reason: "effective_template_unchanged"`) when the templates actually used (in
  the same priority order as transformers: `chat_template.jinja` > `chat_template.json` > tokenizer_config.json) exist
  in both and are identical after normalization, and the template present on one side only equals the one used on
  that side. If the templates in use differ, one side has none, the two in the base differ, or the raw bytes of the
  templates in use differ outside tags (line endings or spaces that can change the rendered text), it stays a warning.
  Templates are compared as text and never rendered. (2) Keys under the top-level `quantization` key of config.json
  (how MLX writes its quantization settings) are treated like `quantization_config`: one notice
  `config_quantization_changed` per file, not `config_unlisted_key_changed`. (3) `vocab.json`, `merges.txt` and
  `special_tokens_map.json` missing from the derivative (`file_only_in_base`) are notice
  (`reason: "redundant_with_tokenizer_json"`) only when `tokenizer.json` in the same folder exists on both sides and was
  compared; for `special_tokens_map.json`, tokenizer_config.json must also have been compared and carry the same special
  tokens in the derivative. Vocabulary differences are reported as `tokenizer_changed`. Missing preprocessor
  configs (`preprocessor_config.json` and so on) and files that exist only in the derivative are reported in the usual way.
- Differences in `.gitattributes` / `.gitignore`, and their presence on only one side (`file_differs`,
  `file_only_in_base`, `file_only_in_deriv`), are info. Other findings for the same path (such as
  `bundled_executable_or_archive` if the contents are in an executable format) are still reported.
- End-of-sequence tokens are not a warning if they match any of the base's config.json, generation_config.json or
  tokenizer_config.json. If these disagree within the base, notice `base_eos_token_sources_differ`.
- Phrasings not in the list of marker words are not caught. Markers are clues for raising the priority of what a person
  reads, not thresholds for pass or fail. Zero markers does not mean the template is safe.
- Without a base, no difference can be computed. Inspection without a base does not replace inspection with a
  comparison.
- Trailing bytes are classified by the byte sequences of markers at the start and inside; their contents are not
  analyzed (no disassembly, no unpacking).
- Each gap between tensors is scanned only in its first 64MiB and last 1MiB (the middle of a larger gap is not read; if
  part was skipped, the structure record and the finding keep `scan_truncated: true` and the number of bytes scanned).
  Trailing bytes are read in full.
- GGUF files with 5- to 8-dimensional tensors (for ComfyUI and similar) are also read, with notice
  `gguf_tensor_many_dims`. A file whose leading magic is GGUF is not treated as a format mismatch (danger
  `weight_extension_format_mismatch`). In a folder, files whose first 4 bytes are `GGUF` are treated as GGUF even if
  their extension is not `.gguf`.
- Bundled Python (`*.py`) is neither run nor imported; Assay only reads the syntax tree and counts imports of dangerous
  modules, calls for dynamic execution, process launch, network access and native calls, such constructs at module top
  level (the part that runs on import), and URL / IP address strings (warning `code_file_risky_construct`; top-level
  dynamic execution, process launch or network access is warning `code_file_toplevel_execution`. Only the kinds and
  counts are written, not the text. Files identical to the base are notice). The imports counted are only those of
  modules for network access, process launch, native calls, and dynamic execution and loading; imports of os, sys,
  pathlib and the like go into a field for reference (calls such as os.system are counted). URL / IP strings alone are
  notice `code_file_url_literal`. Code directly inside a class body (which runs on import) counts as top level; code
  inside functions and methods does not. This also appears in legitimate code for custom architectures, so it is not
  danger. If there is `auto_map` but almost no weights, notice `remote_code_without_weights`. Scripts other than `.py`
  remain `bundled_executable_or_archive`.
- For files whose extension and contents differ, the content format is identified from the first bytes, and the detail
  records `detected_format` and `declared_extension`. If a file with a pickle-type extension has contents in another
  format (possibly ONNX, HDF5, TFLite, archives, executables, and so on), warning `pickle_extension_other_format`; if the
  format cannot be identified, warning `pickle_extension_unknown_format`. If the contents are safetensors / GGUF,
  their structure is also checked. ONNX graphs and Keras contents are not inspected (only identified and reported).
- `.bin` files of OpenVINO IR (where the `.xml` with the same name starts as IR) and CoreML (under `.mlmodelc/` or
  `.mlpackage/`) are notice `known_nonpickle_weight_format`. If they start as pickle, zip, an executable or an archive,
  they go to the usual checks. Their contents are not inspected, so they are listed under "not inspected".
- Bundled executables, scripts and archives (by extension or first bytes) are warning `bundled_executable_or_archive`
  (even without a base). torch zip-format weights, .npz, and the safetensors / GGUF files themselves are excluded (the
  pickle and structure checks cover them).
- In the pickle scan, danger is given to global names in the dangerous categories (those directly tied to code
  execution, compilation, process launch, file writing or communication: os, subprocess, builtins.eval,
  torch._inductor.codecache and so on) and to nested loading. Other unknown global names are warning
  `pickle_unknown_global`. Entries in a zip that the standard library cannot read (special flags in the zip
  specification such as encryption, mismatched names in the headers, and so on) and zips that cannot be opened are read
  again in memory from the local file headers and scanned (stored and deflate only; nothing is written; the decompressed
  size is limited to `--max-pickle-bytes` per entry, and the total of these re-reads is limited to the same value).
  Dangerous global names found this way are danger `pickle_dangerous_global` (`raw_zip_members` in the detail), and the
  warning `zip_member_unreadable` for the fact that the entries could not be read stays (with the result of the re-read,
  `raw_scan`, for each entry). Files with a pickle-type extension and no pickle marker at the start (a protocol 0 pickle
  looks like text at the start) are also read as pickle opcodes, and they are danger only when global names in the
  dangerous categories (that are valid Python names) are extracted and paired with call opcodes (REDUCE, INST, OBJ,
  NEWOBJ, NEWOBJ_EX) (`head_kind` and `called_globals` in the detail; if reading fails partway, the decision is made from
  what was read up to that point). Otherwise, warning `pickle_extension_unknown_format`. Archives other than zip, such
  as 7z, rar, tar and gzip, are not opened and are listed under "not inspected" (`format_not_inspected`).
- Templates are not rendered, so anything that only shows up when a template is rendered is not checked.

**How this differs from gguf-radar**: gguf-radar (MIT, https://github.com/Root0ne/gguf-radar ), published by the author
of the Malspark report, is a tool that scans a single file on its own to find dangerous templates and trailing bytes, and
can also rebuild a cleaned GGUF without changing the weights. Assay is an acceptance inspection tool that compares against
the base and looks at differences in templates and metadata and, for safetensors, in the weights. Their purposes differ,
so we recommend using both.

## `assay quant static`

`assay quant static FULL QUANT -o r.json [--decl decl.json]` compares a quantized version (QUANT) with the
full-precision version it was made from (FULL), tensor by tensor. **It does not run the model.** It reads one tensor at
a time and computes on the CPU with numpy (torch is used only with `--spectral-device`). FULL and QUANT are folders of
safetensors or `.gguf` files (reading `.gguf` needs the `gguf` extra). Tensors are matched by name. Between a safetensors
folder and a GGUF file, names are translated with the tensor name map of gguf-py. For attn_q / attn_k, whether the
reordering of rotary pairs that llama.cpp applies when converting is present is chosen from the data, by the same
rule for quantized tensors, tensors compared on the F16 grid and unquantized tensors: the side closer to the stored
values (smaller squared error) is taken (the candidate is recorded per row as `transform`, the choice as
`transform_choice`, with the fields `op`, `candidates`, `chosen`, `expected` and `sq_error`). Weights that neither side
explains still show their unexplained elements. Assay does not check which arrangement the architecture needs. The
choice is made per tensor; `transform_choice.expected` only records the converter's default for the architecture name,
and the choices are totalled in `summary.transform_choice` (`n_permuted`, `n_not_permuted`, `n_differs_from_expected`
with the first 50 names in `differs_from_expected`, and `mixed` when the choice differs between tensors of one file).
Only rows where a choice was recorded are counted (`n_tensors`); tensors that were not compared (shape mismatch, values
that are not finite on the full-precision side) are not, and a row whose squared error is not finite for either
arrangement could not be chosen from the data: its `transform_choice` has the field `undetermined`, its `chosen` is only
the arrangement used for the comparison, and it is counted only in `n_undetermined`; `rule` has the details. When a
choice differs from `expected`, or the choices are mixed, one line says so in `verdict_notes` and on the screen; the
verdict and the exit code do not change. A file whose attn_q / attn_k are stored in the other arrangement matches the full-precision weights
here but can compute differently; that is for `assay quant cross` to show, not for this check. When the quantized side is a GGUF file and a tensor's stored shape has extra dimensions of length 1 compared with the full-precision shape (some files write every tensor with four dimensions, so a `[4096, 4096]` weight is stored as `[1, 1, 4096, 4096]`), the tensor is compared in the full-precision shape: dimensions of length 1 do not change the order of the elements, and GGUF blocks follow that order. The stored shape is kept in the row as `length1_dims_ignored.quant_shape`, the tensors are counted in `summary.length1_dims_ignored`, and one line in `notes` says so. Any other difference in shape is still a shape mismatch (`kind: "shape_mismatch"`, not compared): extra dimensions of length 1 on the full-precision side instead, the same elements in another arrangement such as (2, 3) and (3, 2), and for a block-quantized type a different innermost dimension. When both sides store a tensor with the same extra dimensions of length 1, the shapes are equal and the tensor is compared as before, in the stored shape; its spectral ratio is then computed on a single row and is much less sensitive. Give a full-precision side in the ordinary shape. The GGUF IQ types are described in "GGUF IQ types" and EXL3 separately in "EXL3 in `assay quant static`" below.

**Architectures with their own conversion rules.** For some architectures the GGUF converter of llama.cpp does more than rename tensors. Assay carries those rules for them (in this version only `muse-glimmer`), so a safetensors folder can be compared with such a GGUF even when the installed `gguf` package does not know the architecture name. For `muse-glimmer` (the text model): `language_model.` is removed from the full-precision names before they are looked up, as the converter does. The vision tensors (`model.vision_tower.`, `model.vision_adapter.`, `model.vision_projection.`), which the converter writes to a separate mmproj file, are not matched, not counted as unmatched and not compared (`mapping.arch_rules.mmproj_excluded`). attn_q / attn_k are expected in the reordered arrangement (`transform_choice.expected` is `permuted`), with the head counts of the GGUF, which must agree with `config.json` when it has them. The converter always reorders them, so a file whose rows are in the other order is not accepted, unlike the other architectures above: the row's `transform_choice` and `summary.transform_choice` get `against_rule`, the screen and `verdict_notes` say so, and with a declaration the rule `converter_row_order` fails whatever is declared (the rule is listed only then). The four norms per layer whose names end in `layernorm.weight` are compared after adding 1.0 as the converter does (in float32, or in float16 for an F16 tensor); the final norm is not shifted. This shift is applied by the rule, not chosen from the data, so a file whose norms lack it is reported as different; such rows carry `transform` with `op` `norm_shift`, and `summary.norm_shift` counts them. The converter also writes, for each layer, `attn_q_norm` (every element `qk_scale_factor` of `config.json`, taken from `text_config` when present) and `attn_k_norm` (every element 1.0), which have no full-precision counterpart. They are compared with those values under the names `synthesized:<GGUF name>` (the row's `mapping` says where the value came from, and `summary.synthesized` counts them); a difference counts like any other difference of an unquantized tensor, and one missing from the file counts as an unmatched full-precision name. When the value cannot be read from `config.json`, only that every element of `attn_q_norm` is equal is checked and the row is unsupported, which is not a pass: it fails the default rule `allow_unsupported = false`, and with `allow_unsupported = true` it stays uncovered (not judged) with one line in `verdict_notes`. The same holds when one of the two tensors is stored in a type whose values Assay cannot read. The length of both tensors is `head_dim` of `config.json`; when that cannot be read, it is taken from `<arch>.attention.key_length` of the GGUF itself, so the length of `attn_k_norm` is then not checked against the full-precision side, only its values. With several full-precision sources (`--full-alt`), give each one its `config.json`: on a source without a readable value `attn_q_norm` is not compared, so those tensors are not compared between the sources and fail the default rule `allow_inconsistent_sources = false`. Names that do not fit the rule (head counts that disagree with `config.json`, rows that do not fit the reordering, a length that disagrees with the GGUF) are not matched and are listed with the reason in `mapping.arch_rules.not_mapped`. When the installed `gguf` knows the architecture, its tensor name map is used as well and only the names on which both tables agree are matched (`mapping.map_source`, `mapping.arch_rules.name_table_check`), so the result is the same either way. Comparisons of GGUF with GGUF, and other architectures, are unchanged.

### What is measured

- **Deviation in steps under the stored scales.** For each element, |x − y| divided by the step of its block, where x
  is the full-precision value and y the dequantized value. With nearest rounding it is at most half a step. The
  comparison is exact (`2*|x - y| > |step|`, no tolerance). Elements over half a step (`n_over_half`) are broken down
  into those at the end of the code range (`n_over_half_at_range_limit`) and those within the rounding error of the
  stored scale; the remaining ones are **unexplained** (`n_over_half_unexplained`). Stored codes that differ from the
  nearest codes are counted the same way (`n_code_mismatch`, `n_code_mismatch_unexplained`). The rules are written in
  the report (`params.over_half_rule`, `params.beyond_scale_rounding`, `params.unexplained`).
- **Expected steps from the full-precision values only.** The stored scales are controlled by the file, so Assay also
  computes, for each block, the step that the full-precision values alone give (`params.expected_step`), and reports
  the ratio of the stored step to it (`step_ratio`), the number of clipped elements, and the relative error per block
  and per tensor (`block_rel_error`, `tensor_rel_error`). These limit what an enlarged scale can hide inside one step.
- **Re-quantization.** Where Assay can, it quantizes the full-precision tensor again with a reference rule and compares
  the bytes (`requant` in each row; `summary.requant`). Turned off with `--no-requant`. A tensor counts as reproduced
  when any one of the candidate rules of its format reproduces all of its bytes; for FP8 and NVFP4 the rule is recorded
  in `requant.reproduced_by` (GGUF has one reference quantizer, named in `requant.quantizer`). For NVFP4 the candidates
  include `stored_global`, which takes the stored global scale as given (it only has to cover the largest value without
  crushing block scales) and remakes the block scales and codes, so a reproduction under it
  does not show how the global scale was chosen. The screen line on re-quantization counts reproductions in this sense.
- **Spectral ratio.** σ1(y − x) / σ1(N), where N is the error of quantizing x with the expected steps. It is about 1 for
  ordinary rounding error; a low-rank change whose largest singular value is above that noise level raises it. Turned
  off with `--no-spectral`. 2-D tensors up to 400,000,000 elements are computed on the whole matrix; tensors with 3 or
  more dimensions, or more elements, piece by piece.
- Tensors that are not quantized are compared value by value (by default they must be identical).

### How the verdict is reached

- Without a declaration that has a `quantstatic` section, the verdict is `not_judged`.
- **Fail-side defaults** (used for keys that are not written, once the section exists; recorded in
  `params.declaration_defaults`): `max_n_over_half_unexplained` = 0, `max_n_code_mismatch_unexplained` = 0, unquantized
  tensors identical, no unmatched tensors or orphan scale tensors, no unsupported types, no activation scale tensors,
  and re-quantization reproduced wherever Assay re-quantized (`require_requant_reproduced`).
- `pass` needs at least one content rule that is not vacuous, every quantization type covered, and no failing rule. A
  type with a tensor that Assay did not re-quantize (a type it cannot re-quantize, or any type with `--no-requant`) has
  no re-quantization guarantee; it is covered only when `step_ratio_range` and `max_block_rel_error` or
  `max_tensor_rel_error` are declared for it. Otherwise the verdict is `not_judged`.
- With `--names`, the verdict is at best `partial` when the names select only part of the matched tensors. Names are
  full-precision names. A bundled tensor (experts stored in one tensor) is matched as units cut out one at a time and
  named like `<name>[13, 0:512]`, so the bundled name itself selects nothing. When no name selects a tensor, the check
  measures nothing, writes no report, lists close names (the cut-out units, the full-precision name of a
  quantized-side name, or similar names) and exits with code 2. Names that select nothing while others do are listed
  on the screen with suggestions and in `results.mapping.selected_but_not_matched` (suggestions in
  `selected_but_not_matched_suggestions`).
- **Full-precision weights crafted to change behaviour only after quantization pass this check by design**: the
  quantized version is a faithful rounding of them. Comparing behaviour needs `assay quant cross`.

### GGUF

- Types compared: Q8_0, Q4_0, Q5_0, Q4_1, Q5_1 (blocks of 32) and Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (super-blocks of 256
  with sub-blocks). F32, BF16, F16 and F64 tensors are compared as unquantized; an F16 tensor whose full-precision
  counterpart is not F16 is compared on the F16 grid. The IQ types are compared from their dequantized values only, as
  numbers (see "GGUF IQ types" below). Other GGUF types (such as TQ1_0, TQ2_0 and MXFP4) are `unsupported` (not
  compared).
- Expected steps are modelled on the reference quantizers of llama.cpp (for the K-quants they are a simple range
  formula; the reference quantizer searches for the scales, so the step ratio is not exactly 1): amax / n for Q8_0 (127), Q4_0 (8), Q5_0 (16), Q6_K (32)
  and Q3_K (4); (max − min) / levels for Q4_1 (15) and Q5_1 (31); the same with the minimum clamped to 0 or below for
  Q2_K (3), Q4_K (15) and Q5_K (31).
- **Width for the rounding of the scale.** For Q8_0, Q4_0, Q5_0, Q4_1 and Q5_1 the reference quantizer picks the codes
  before the scale is rounded to F16, so an element over half a step still counts as explained while
  |x − y| ≤ 0.5·|step| + u·(|ideal level|·|step| + |offset|), with u = 2^-11. For the K-quants u = 0.
- **Blocks with a subnormal scale.** In Q8_0, Q4_0, Q5_0, Q4_1 and Q5_1 blocks whose stored F16 scale is below the
  smallest normal F16 (2^-14: subnormal or 0), the rounding error of the scale is absolute (at most 2^-25) rather than
  relative, so the width there uses an absolute term. The widening per element is under 3.8e-6 for Q8_0, 1.0e-6 for
  Q5_1, 5.0e-7 for Q5_0 and Q4_1, and 2.6e-7 for Q4_0, and it reaches only blocks with such a scale. These types are
  also re-quantized and byte-compared by default; when the bytes are reproduced, that covers such blocks exactly (not
  with `--no-requant`, and not for tensors left unreproduced under `require_requant_reproduced` = false). The counts are in
  `stats.subnormal_scale` of each row.
- **K-quant sub-blocks whose stored step is 0.** The reference quantizer rounds each sub-block scale to a code from 0
  to SC in units of the largest scale of the super-block ÷ SC (SC = Q2_K 15, Q3_K 32, Q4_K 63, Q5_K 63, Q6_K 128).
  A sub-block whose code is 0 stores only its offset. Its elements count as explained while |x − y| ≤ w·U + m, where
  U = the largest stored |step| of the 256-element super-block ÷ SC, w = Q2_K 2, Q3_K 2.5, Q4_K 8, Q5_K 16, Q6_K 16.5
  (0.133, 0.078, 0.127, 0.254 and 0.129 times the largest step), and m = half the largest stored |offset| of the
  super-block ÷ SCMIN (SCMIN = Q2_K 15, Q4_K 63, Q5_K 63; m = 0 for Q3_K and Q6_K). When the largest stored step of the
  super-block is 0, the bound is an **absolute width** (n + 1)·SC·2^-25 + m (n = the n of the expected-step rule;
  about 1.79e-6 for Q2_K to 1.26e-4 for Q6_K, plus m). Where the stored d or dmin of the super-block is in the F16
  subnormal range, an absolute term is added (at most, per element, Q2_K 5.22e-7, Q3_K 7.46e-8, Q4_K 2.14e-6, Q5_K
  2.37e-6, Q6_K 4.92e-7). A step-0 sub-block whose elements are all within the bound and whose expected step is not 0
  is left out of `step_ratio` and `block_rel_error` and counted in `stats.blocks.n_zero_step_explained`; the counts
  are in `stats.k_zero_step` of each row and in `summary.k_zero_step`, and the rule is in `params.k_zero_step`. In
  such a sub-block only the distance from the stored offset is checked, not a scale or a relative error. The bound is
  a fit to the reference quantizer, not a proven limit.
- **Re-quantization.** Q8_0, Q4_0, Q4_1, Q5_0 and Q5_1 tensors are quantized again with gguf-py
  (`gguf.quants.quantize`) and compared byte by byte; a tensor quantized differently from that reference does not
  reproduce and fails `require_requant_reproduced` unless it is set to false. The K-quants are not re-quantized (gguf-py
  has no quantizer for them; when the file metadata records an importance matrix, the row says so), so a K-quant type
  is covered only with a declared `step_ratio_range` and a relative error limit, and no byte comparison covers it.
  With `require_requant_reproduced` = false, a GGUF or FP8 type whose tensors were re-quantized without reproducing the
  bytes is covered by any content rule declared for it; there is then no byte comparison behind it.
- **Importance matrix (imatrix).** The widths above are fitted to the reference quantizer. In files quantized with an
  importance matrix, a few elements can lie slightly beyond them. For the K-quants (u = 0) they are counted as
  unexplained and as unexplained code mismatches, and fail the defaults `max_n_over_half_unexplained` = 0 and
  `max_n_code_mismatch_unexplained` = 0. When such counts are expected, declare both (each is one count for the whole
  input, not per type). A default loosened this way is not counted as a content rule. The tensors with unexplained
  elements stay listed in `summary.tensors_with_unexplained`.

### GGUF IQ types

- Types compared: IQ4_XS, IQ3_S, IQ4_NL, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S and IQ1_M (kind `codebook`; the type
  is in `quant_type`). They store groups of 1, 4 or 8 weights as indices into a fixed non-uniform grid (a 16-value
  table for IQ4_NL and IQ4_XS, grids of 4- or 8-element vectors with sign bits for the others), times block scales.
  There is no uniform step per element, so they are compared from the dequantized values only, as EXL3 is.
- **Dequantization** is that of the installed `gguf` package. During development it agreed bit for bit with the C
  dequantization of llama.cpp (ggml) for all nine types, on blocks made by the ggml quantizer, on random bytes and on
  blocks of released files (`gguf` 0.19.0); the tests keep small blocks made by the ggml quantizer and blocks of random
  bytes, together with the C values. With an installed `gguf` that cannot dequantize a type, its tensors stay
  `unsupported`, as before.
- **Measured.** `stats.tensor_rel_error` (‖y − x‖ / ‖x‖, as for the other types), `rms_error`, `max_abs_error`, and the
  relative error per storage block (`stats.storage_block_rel_error`: 256 consecutive elements, 32 for IQ4_NL; record
  only). The spectral ratio is σ1(y − x) divided by σ1 of the same error with pseudo-random sign flips
  (`params.codebook.spectral`). Flipping the signs keeps the size of every error element and removes any low-rank
  structure, so the ratio is about 1 for errors like independent noise, even where their size varies by row, column or
  block, and grows when a low-rank component stands out.
- **The ratio is not 1 for every unchanged tensor.** The quantization error itself has a low-rank component where the
  weights have a strong one, and the more so the fewer the bits per weight. Without any change to the weights we
  measured: in released files, on a few tensors of each type, IQ4_XS 1.00 to 1.13 and IQ3_S 1.18 to 1.87 (the highest
  in attention gate projections; other layers can be higher); on synthetic 1024 × 2048 weights with a rank-1 component whose σ1 is 30 times that of the rest,
  quantized by the ggml quantizer (two random seeds), IQ4_XS 1.01 to 1.02, IQ4_NL 1.00 to 1.03, IQ3_S 1.30 to 1.59,
  IQ3_XXS 1.31 to 1.55, IQ2_S 1.23 to 1.54, IQ2_XS 1.73 to 2.02, IQ2_XXS 2.07 to 2.48, IQ1_M 2.35 to 2.96 and IQ1_S
  2.64 to 3.17 (0.99 to 1.01 for all types without that component). Compare the ratio between tensors of the same type
  and the same kind of layer (`params.codebook.spectral.baseline`).
- **Limits of the ratio.** A change confined to one row or column barely moves it (flipping signs keeps the norm of each
  row and column); such a change shows in `stats.storage_block_rel_error` instead. When a change is much larger than
  the quantization error, the ratio is at most about √(mn) / (√m + √n) for an m × n matrix (about 36 for a 4096 × 6656
  matrix), and lower when the sizes of the elements of the change vary. `spectral.ratio_noise_bound` (the definition
  used for EXL3; record only) can be well above 1 for these types even in benign files, because the size of their error
  varies (1.0 to 9.4 in the tensors we measured).
- **Not measured.** Deviations in steps, step ratios and clipped counts (there is no uniform step), and byte comparison
  with a re-quantization (`gguf` has no quantizer for these types, and they are usually quantized with an importance
  matrix that the file does not hold). `stats.not_applicable` and `requant.reason` say so.
- **What the numbers can and cannot tell.** These types are usually quantized with an importance matrix, and the size of
  the error is set mainly by the bits per weight (`scheme.bits_per_weight`: IQ4_XS 4.25, IQ3_S 3.44). Compare the
  numbers of a tensor with those of other tensors of the same type and the same kind of layer; this version has no
  threshold of its own for them. A change smaller than the quantization error, or spread over many directions, does not
  show.
- **No pass criterion.** Even with a declaration, the verdict for an input with IQ tensors is at most `not_judged`.
  Declared `max_tensor_rel_error` (one number, or an object per type such as `{"IQ4_XS": 0.12}`) and
  `spectral_ratio_max` are applied to the IQ rows and fail when exceeded, but the IQ types stay uncovered
  (`declaration_check.coverage`). With an object per type, a quantization type of the input that the object does not
  name fails the rule (K-quant types included), as for the other formats. `spectral_ratio_max` is one number, applied
  both to the ratio of the other types and to the IQ ratio above, which is above 1 for some unchanged tensors; a limit
  chosen for one may not suit the other. Rules on steps and blocks (`max_n_over_half`, `step_ratio_range`,
  `max_block_rel_error` and the others) do not apply to them; when no other tensor of the input has steps, those rules
  check nothing and fail as not evaluable, with the reason written in the rule.
- **Tensors that were not compared.** Quantized-side IQ tensors that are `unsupported` (including an installed `gguf`
  without the dequantization of the type), have a shape mismatch, or are not matched to a full-precision tensor are
  counted in `results.codebook.compared`. With `allow_unsupported` / `allow_unmatched` = true they do not fail, but
  their type stays uncovered and the verdict is at most `not_judged` (the reason starts the `not_judged_reason`, and
  `verdict_notes` has a line). Full-precision tensors left unmatched are not counted there, because their quantized
  type is not known; tensors skipped for their size or for memory are reported as for the other types.
- **Report.** Rows of kind `codebook`, `results.codebook` (per type: the number of tensors, the bits per weight and the
  ranges of the relative error, the largest block error and both spectral ratios; `compared` when some IQ tensors were
  not compared), `params.codebook`, one or two lines in `verdict_notes` and two in `notes`. The rows are also counted in
  `summary.requant.no_guarantee` and `summary.spectral`; there, `by_metric` and `top_ratio[].metric` tell the two
  definitions of the ratio apart (present only when IQ rows have a ratio).
- **Time and memory.** Measured on a desktop CPU with 16 hardware threads, one tensor at a time with a BF16 GGUF as the
  full-precision side: a 6656 × 19968 IQ4_XS tensor (133 million elements) took 70 s with the spectral ratio and 54 s
  without it, and about 16 bytes per element above what opening the two files takes; the 202048 × 6656 embedding table
  (1.34 billion elements, computed piece by piece) took 277 s and about 12 bytes per element. A synthetic 2-D IQ4_XS
  tensor just above the size limit of the whole-matrix path (401 million elements, F32 full-precision side, computed
  piece by piece) took 87 s and about 16 bytes per element, or about 20 when the pages of the mapped files are
  counted: close to the estimate of 22 that the memory guard uses for that path. The memory guard uses the same
  estimates as for the other GGUF types (about 110 or 22 bytes per element).

### FP8

- Safetensors tensors of dtype F8_E4M3 or F8_E5M2, or U8 / I8 when `quantization_config.quant_method` in config.json is
  `fp8`, with a scale per tensor, per row or per block (scale tensors such as `<m>.weight_scale_inv` or
  `<m>.weight_scale`; the layout is in `results.fp8.scale_layout`). The format (E4M3 / E5M2) is taken from the dtype or from
  config.json (when both state one, they must agree); when neither states it or they disagree, both are tried and the
  one with the smaller error is taken and marked as estimated (`format_estimated`). A weight with no scale tensor gets a scale estimated from the full-precision side
  (`scale_estimated`).
- **Re-quantization rules.** The scale rules `amax_div_fmax` (scale = float32(amax) / float32(format max)) and
  `amax_mul_inv_fmax` (scale = float32(amax) · float32(1 / format max)) and the code rules `div`
  (codes = round(float32(x / scale))) and `mul_recip` (codes = round(float32(x · float32(1 / scale)))) are tried in
  the four combinations, with round-to-nearest-even and saturation. After them, one rule computed in BF16 is tried:
  `amax_div_fmax_bf16:div_bf16` (scale = BF16(float32(amax) / format max); codes = BF16(float32(x / scale)) rounded
  to the format). **It is tried only when the full-precision tensor is BF16, the stored scale is BF16 or F32, and none
  of the float32 combinations reproduced.** Last, a scale rule with power-of-two scales is tried, on any tensor that
  none of the rules above reproduced: `amax_div_fmax_pow2ceil` (scale = the smallest power of two that is at least
  float32(amax) / float32(format max), the quotient itself when it is a power of two), as
  `amax_div_fmax_pow2ceil:div` and then `amax_div_fmax_pow2ceil:mul_recip`. This rule is a candidate chosen because
  it reproduced the bytes of a published FP8 file; it is not taken from a quantizer's source, and the case amax = 0
  (scale 0, codes 0) is this tool's choice, with no evidence. With a power-of-two scale, x / scale and
  x · (1 / scale) are the same float32 value whenever 1 / scale is finite, so a tensor reproduced by this rule
  normally fits both code rules; it is recorded under `:div` and counted as `either` in
  `results.fp8.requant.reproduced_by_code_op`, which does not count toward `code_op_mixed`. The width below is not
  changed for it. One rule must reproduce all bytes of the tensor (scales and codes). The
  rule that reproduced is recorded as `requant.reproduced_by`, and the counts per rule in `results.fp8.requant`
  (`code_op_mixed` says whether `div` and `mul_recip` were mixed within the input). Re-quantization is not tried with
  `--no-requant`, without a stored scale, for tensors that are not 2-D, or with an F64 scale (scales stored as F32,
  BF16 or F16 are re-quantized; an F64 scale is read and measured, the row records why re-quantization was not tried,
  and its type is covered only as a type without a re-quantization guarantee).
- **Width.** With an F32 scale, u = 2^-22 in the scale-rounding width; with other scale dtypes, the unit roundoff of
  that dtype (2^-8 for BF16, 2^-11 for F16, 2^-53 for F64). Only for rows with an F32 scale whose bytes the BF16 rule fully reproduced, u = 2^-8 (the bound on the
  relative rounding error to BF16). The counts under the F32 width are kept in `stats.bf16_rule_width`, and the screen shows a line
  when such rows exist. The width is changed only after re-quantization has reproduced every byte; it is not used to
  decide reproduction. With `--no-requant` the width stays 2^-22, so the counts, and with them the verdict, can differ
  for the same input and declaration.
- **Expert bundles (rule `expert_bundle`).** Per-expert linear layers `<p>.experts.<e>.gate_proj.weight` /
  `up_proj.weight` / `down_proj.weight` with no full-precision tensor of the same name are compared with expert e of the
  stacked full-precision tensors `<p>.experts.gate_up_proj` [experts, 2·I, hidden] (gate = the first half of the rows)
  and `<p>.experts.down_proj`, only when every expert from 0 to n − 1 is present and the shapes allow exactly one
  reading. That gate comes first and the halves are not interleaved is an assumption that the files do not record; it
  is written in `params.fp8.expert_bundle.assumption`. When the evidence is missing, the module is not matched and the
  reason is in `mapping.fp8.derived.not_derived`. **Rows matched by this rule have the declared rules applied (and
  fail when they fail), but are not counted as covered, so an input with such rows is never `pass`.**

### NVFP4

- E2M1 codes (two per byte) × an E4M3 scale per block of 16 elements × one F32 global scale per tensor, in two storage
  styles told apart by name: modelopt (`<m>.weight`, `<m>.weight_scale`, `<m>.weight_scale_2`; dequantization
  multiplies by the global scale) and compressed-tensors (`<m>.weight_packed`, `<m>.weight_scale`,
  `<m>.weight_global_scale`; divides). The type name for declarations is `NVFP4`.
- Measured as above on the E2M1 grid (u = 2^-22), with the step ratio, clipping and relative error per block of 16,
  re-quantization of the global scale, block scales and codes by the rules in `params.nvfp4` (the global scale from the
  tensor's maximum, from the maximum over the group of tensors sharing one global scale, or as stored), and the
  spectral ratio.
- **Not judged by the data.** A release made by quantization-aware training, error-compensating rounding or folded
  transforms is in the same format but is not a nearest rounding of the weights before quantization. A tensor for
  which all of the following hold is marked `method_assessment.judged = false`: re-quantization does not reproduce, the
  scales do not follow from x (the global scale matches no rule, or more than 10% of the block scales differ under the
  best rule), and more than 1% of the codes differ both from the best rule and from the nearest codes under the stored
  scales. Such tensors are left out of the rules and of the summary (counted in `summary.not_judged`), and their type
  is not covered, so the verdict is not `pass` (finding `quant_not_rounding_of_full`). `rounding_of_full_weights`
  (true / false, or per type) replaces this judgement by a statement of the declaration. `false` takes every tensor of
  that type out of all rules: nothing is checked on them, the type stays uncovered and the verdict is at most
  `not_judged`. `true` turns the judgement by the data off: the tensors are checked by the rules like any other, and
  whether the verdict is `pass` depends only on the declared rules and the defaults. With `--no-requant` this judgement
  is not made (the tensors are checked by the rules).
- Not read (kept as `unsupported` with a reason): compressed or tile-reordered block scales, and global scales with
  more than one element. A full-precision side stored as F8_E4M3 with an F32 `<m>.weight_scale_inv` holding 2-D block
  scales (block sides powers of two, at least 2) is dequantized to BF16 before comparing; one whose grid is too coarse
  to stand for the full-precision weights is not compared. Any other quantized full-precision side is kept as
  `unsupported`.

### Several full-precision sources (`--full-alt PATH`)

When the quantized version may have been made from one of several full-precision versions, give the others with
`--full-alt` (repeatable). Each tensor is measured against one source only, never mixed: the sources are tried in the
order given and the first on which the tensor reproduces is taken (`results.full_sources`). Because a reproduction on
any source is accepted, the rule `allow_inconsistent_sources` (fail-side default false) requires every pair of sources
to agree within the rounding of the two (the rules are in `params.full_sources`).

### Memory, the memory guard and skipping large tensors (`--max-tensor-elements N`)

`assay quant static` reads one tensor at a time (one per worker of `--workers`), so its memory is set by the largest
tensors, usually the embedding and the output layer. For EXL3 tensors use the figures in "Time and memory" of the
EXL3 section below, and for the GGUF IQ types those of "GGUF IQ types" above. For the other formats we measured one GGUF Q8_0 tensor on each path: a 2-D tensor of 16.8 million
elements, whose spectral ratio is computed on the whole matrix (2-D tensors up to 400 million elements), took about
110 bytes per element, and a 3-D tensor of 268 million elements, computed piece by piece (3 or more dimensions, or a
2-D tensor with more elements than that), took about 22 bytes per element, on top of what reading the input takes.
These are rough guides measured on those two tensors, not constants: part of the working memory does not grow with the
tensor, so a smaller tensor takes more bytes per element and a larger one fewer.

**Memory guard (default).** Without `--max-tensor-elements`, before reading each tensor Assay estimates the memory it
needs from its number of elements (about 110 bytes per element on the whole-matrix path, 22 on the piece-by-piece path
and without the spectral ratio, 16 for EXL3; with `--full-alt`, at least 16 bytes per element per full-precision
source), and compares it with 80% of the memory available (`MemAvailable` of the system, and what is left under the
memory limit of the process's cgroup when there is one). A tensor that does not fit is skipped without reading it,
instead of the whole process being killed by the operating system when memory runs out (in which case nothing is
left). With `--workers` above 1 the budget is not divided among the workers: they share the one budget. Each tensor
in progress reserves its estimate, and a tensor that does not fit beside the ones in progress waits for them to
finish (in order of arrival, so a large tensor is not overtaken for ever by small ones). A tensor is skipped only
when it does not fit with no other tensor in progress, the available memory being read again at that point, so what
is skipped does not depend on the number of workers; while large tensors are being checked, fewer tensors run at the
same time. The guard is a rough estimate: it can skip a tensor that would have fitted, and it cannot prevent every
out-of-memory stop. When nothing is skipped, the report is the same as
without the guard. `--no-memory-guard` turns it off. The guard reads the available memory as Linux reports it; where
it cannot be read (in practice, outside Linux), the guard does nothing, and the screen and
`<report name>.runinfo.json` (`memory_guard_not_applied`) say so; the report itself does not change.

**`--max-tensor-elements N`** skips every tensor with more than N elements (the product of its full-precision shape)
without reading it. When it is given, this explicit limit is used instead of the memory guard.

**A skipped tensor is not checked at all**, whichever way it was skipped. It counts as unsupported: with a declaration
that leaves `allow_unsupported` at its default false the verdict is `fail`, without a declaration it is `not_judged`
as always, and with `allow_unsupported = true` the skipped tensors stay uncovered and the verdict is at best
`not_judged` (or `partial` with `--names`), so a run that skipped a tensor is never `pass`. The number, the elements and the names of the skipped
tensors are shown on the screen and in the verdict notes, and in `results.skipped_memory` (with the estimate and the
budget for each tensor; the rule is in `params.memory_guard`) or `results.skipped_too_large` (the limit is in
`params.max_tensor_elements`). To check a skipped tensor, run again on a machine with more free memory or with
nothing else heavy running (fewer workers do not help: a skipped tensor did not fit even on its own). To choose a
limit yourself, divide the memory the run may use by the bytes per element of the matching path above (the EXL3 figures for EXL3 tensors, about 110 or about 22 for the
other formats), and leave a margin, more so when that memory is only a few GB (as a rough guide, at about 110 bytes per
element a 2-D tensor of 100 million elements would need about 11 GB).

### Progress file and stopped runs

`assay quant static` and `assay quant cross` (also see below) can run for hours on large models. While they run, they
append one line per finished tensor (quant static) or prompt (quant cross) to the path given with `-o` plus
`.partial.jsonl` (`-o r.json` gives `r.json.partial.jsonl`); the first line says `"status": "in_progress"`. Each line is flushed when
written, so if the process is killed outright (for example by the operating system when memory runs out, which cannot
be caught), the lines written so far remain.

When the run is stopped with SIGTERM or Ctrl-C, or the check fails part way, Assay writes the `-o` path plus
`.partial.json` (`r.json.partial.json`) instead of the report: `"status": "incomplete"`, `"verdict": null`, how it stopped (`stopped_by`), how many items were
done out of how many (`n_done`, `n_total`) and their rows (quant cross also adds `summary_of_rows_done`, the summary
of the finished prompts only). It says on the screen that the run is incomplete, and exits with code 4 (with
`--workers` above 1, without waiting for the tensors in progress). **A partial report is not a result**: no rule was
applied, and everything that is not listed was not checked. It is not in the report format, so `assay report` does not
take it (it exits with code 2). If a file from an earlier run is already at the `-o` path, the screen says that it is
not the result of this run. When a run completes, both files are removed (a partial report from an earlier run with
the same name is also removed when a new run starts). A signal that arrives while the complete report is being written
is held until the report and the clean-up are done. Other ways of ending the process (for example SIGHUP when an ssh
connection drops, or SIGKILL) write no partial report, but the progress file stays; run long checks under `nohup`,
`tmux` or `screen`.

### Large or new models: practical notes

- **The installed gguf package does not know the architecture.** Between safetensors and GGUF, names are translated
  with the tensor name map of the installed gguf package. For an architecture newer than that package, nothing
  matches, the check compares nothing (the screen says "0 tensors matched" and why) and the verdict is `not_judged`.
  Install the gguf-py of the llama.cpp that was used to convert the model, into the same environment (for example
  `pip install ./llama.cpp/gguf-py` from a llama.cpp checkout of that version). Its version number is often the same as that
  of the released package, so when the package in use is not the released one, the report adds this and the sha256 of its
  files to the version (`results.mapping.map_source`).
- **Few names match between safetensors and GGUF.** For some new architectures the converter renames or reshapes
  tensors in ways the name map does not describe, so only a few tensors match even with the matching gguf-py. Compare
  GGUF with GGUF instead: convert the full-precision safetensors to a GGUF without quantizing (llama.cpp's
  `convert_hf_to_gguf.py` with `--outtype bf16` or `f32`) and pass that file as FULL; names then match one to one.
  Use the same converter version as the quantized file when you can: unquantized tensors converted by different
  versions can differ slightly, and those differences are reported.
- **Split GGUF files** (`…-00001-of-00003.gguf`): only the file you pass is read; tensors in the other files are not
  compared (on the GGUF-to-GGUF path they appear among `results.mapping.unmatched_full`). The screen says so in one line.
  Run the check once per file with the same FULL, or merge the files first (llama.cpp's `llama-gguf-split --merge`).
- **Running alongside other heavy work.** Memory, disk reads and CPU are shared: a run next to other large jobs can be
  many times slower, and the memory guard, which looks at the memory available at each tensor, skips more. Run large
  models alone when you can.

### Quantization formats that are not compared

When the quantized version is in a format not listed in this section, its quantized weights are not compared, and the
verdict is not `pass` unless the declaration explicitly allows them with `allow_unsupported` or `allow_unmatched`. How it
shows depends on the names and shapes of the tensors.

- **MXFP4 (safetensors of compressed-tensors).** The weights are stored as `<m>.weight_packed` and match nothing on the
  full-precision side. They are listed among the tensors that did not match, and `<m>.weight_scale` appears in the finding
  `orphan_scale_tensor` (a scale that no weight uses). The screen and the merged report say that the format is
  unsupported and was not compared, with the name of the format written in `config.json`. The same holds for other formats
  that use `weight_packed`, except NVFP4.
- **EETQ.** The weights are I8 under the usual name `<m>.weight`. Assay does not know how to dequantize I8, so they are
  `unsupported`. EETQ stores the weights with rows and columns swapped, so a weight that is not square is reported as a
  shape mismatch (`shape_mismatch`) first. Neither is compared, and both count in `counts.unsupported`.
  `<m>.weight_scales` is among the tensors that did not match.

### Declaration (`quantstatic`)

```json
{
 "kbi_declaration": "0.1",
 "name": "example: limits for a Q8_0 version",
 "provenance": "independent",
 "provenance_source": "https://example.com/model-card",
 "quantstatic": {"spectral_ratio_max": 1.5, "max_tensor_rel_error": 0.05}
}
```

- Content rules: `max_n_over_half`, `max_frac_over_half`, `max_n_over_one`, `max_n_over_half_unexplained`,
  `max_n_code_mismatch`, `max_n_code_mismatch_unexplained`, `spectral_ratio_max`, `step_ratio_range` (`[low, high]`, or
  per type), `max_clipped_per_block`, `max_block_rel_error` and `max_tensor_rel_error` (a number, or per type).
- Structural rules and switches: `unquantized_identical`, `allow_unmatched`, `allow_unsupported`,
  `allow_activation_scales`, `require_requant_reproduced`, `allow_inconsistent_sources`, `rounding_of_full_weights`.
- Per-type objects use the type names of the report (`summary.by_quant_dtype`, for example `Q8_0`, `F8_E4M3`,
  `NVFP4`). Values that constrain nothing are counted as vacuous rules: a `step_ratio_range` wider than 0.25 to 4, a
  relative error limit of 1 or more, a `spectral_ratio_max` above 4, a `max_frac_over_half` of 0.5 or more, a
  `max_clipped_per_block` of the number of elements of a block or more, and counts of half the compared elements or
  more.
- With a per-type object, a tensor of a type that is not listed fails that rule (the reason in the report is "no limit
  declared for this quantization type"). List every type in `summary.by_quant_dtype`: a GGUF of a K-quant mix (such as
  Q4_K_M) can also hold tensors of other types (for example `Q5_0`, `Q6_K` or `Q8_0`).
- A file with no quantized tensors (for example a BF16 or F32 GGUF of a BF16 model) gives the content rules nothing to
  check; a content rule declared with a value then fails as not evaluable ("not evaluable: nothing was checked").
- With this example, a Q8_0 version written by llama.cpp's converter from the same full-precision weights gave `pass`
  (exit code 0) in our runs; with no declaration the verdict is `not_judged` (exit code 3). That `pass` is with the
  full-precision side also given as a GGUF written by the same converter. With a folder in Hugging Face format, a correct
  version can `fail` (next item).
- **Tensors that the converter makes and that exist only in the GGUF.** For some architectures llama.cpp's converter
  computes and writes tensors that the original folder does not have (for example `rope_freqs.weight`, the RoPE factors of
  Llama 3 models). When the full-precision side is a folder in Hugging Face format, Assay computes `rope_freqs.weight` of
  the `llama` architecture from that folder's `config.json` (`rope_type` `llama3`) and compares the values. If they
  agree, the tensor is confirmed and does not count as unmatched (`results.mapping.converter_tensors` has the values used,
  the rule and the tolerance). If they differ, there is a warning, `converter_tensor_differs`, and the tensor stays
  unmatched; with a declaration, the rule `converter_tensors_match` then fails whatever is declared, `allow_unmatched` =
  true included, and no declaration key relaxes it. If the
  `config.json` does not have the values the formula needs, or the length or type of the tensor is
  different, it is not checked (the reason is recorded) and stays unmatched, like any other tensor of this kind. For an
  unmatched tensor, because of the fail-side default `allow_unmatched` = false the verdict is `fail` even when every other
  rule holds. The screen and the merged report show the names of the tensors that did not match (the first 3; in the
  report, `results.mapping.unmatched_quant`). To avoid this, give the full-precision side as a GGUF too (BF16, for
  example), converted with the same tool: a tensor present on both sides matches, and its values are compared. Setting
  `allow_unmatched` to true allows every tensor that did not match, whatever their number and names (there is no rule for
  "up to one" or "only this name"), so check the list of names yourself when you do. Apart from
  `rope_freqs.weight` above, Assay does not check whether the values of such a tensor are right.

### Main report fields

- `results.verdict`, `results.verdict_notes`, `results.declaration_check` (`rules`: each rule with its declared and
  observed values and whether it holds; `coverage`; `vacuous_rules`; `defaults_applied`).
- `results.counts` (matched, unmatched, unsupported, scale tensors), `results.mapping` (how names were matched, and the
  rules for modules not matched by name), `results.dtype_breakdown`.
- `results.summary`: `aggregate` (all compared elements), `by_quant_dtype` (per type), `blocks`, `requant`, `spectral`,
  `unquantized`, `tensors_with_over_half`, `tensors_with_unexplained`.
- `results.rows`: one row per tensor with `stats` (the counts above, histograms in steps, `blocks`), `requant`,
  `spectral` and `scheme`.
- `results.fp8`, `results.nvfp4`, `results.exl3` (per format), `results.full_sources` (with `--full-alt`),
  `results.skipped_too_large` (with `--max-tensor-elements`), `results.skipped_memory` (when the memory guard skipped
  tensors).
- `params` holds the rule texts and the definitions used, and `notes` the general limits of the check.

## EXL3 in `assay quant static`

`assay quant static FULL QUANT -o r.json [--decl decl.json]` compares a quantized version with its full-precision
version. This section describes how it handles EXL3 (exllamav3) files in safetensors form; the other formats are described
in "`assay quant static`" above. `assay files` and `assay shape` do not look at EXL3 weight values.

**What is compared**

- Linear layers stored as `<m>.trellis` with `<m>.suh`, `<m>.svh` and a codebook marker (`<m>.mul1`, `<m>.mcg`, or
  neither for the 3INST codebook). The bits per weight K is an integer from 1 to 8 for all three codebooks, and 1.5,
  2.5 or 3.5 for mul1 only.
- Each layer is reconstructed on the CPU with numpy (neither exllamav3 nor a GPU is needed) and compared with the
  full-precision `<m>.weight`. The padding of dimensions to multiples of 128 is left out of the comparison and recorded
  per side; nonzero values in the padded output columns are reported as `exl3_output_padding_nonzero`.
- Quantized embedding tables stored as a two-dimensional `<m>.trellis` with `<m>.signs` (and none of the vectors of a
  linear layer). Each row is split into groups of 256 columns; a group is one ring of the mul1 codebook with one scale,
  rotated by the signs and a Walsh-Hadamard transform. Their K is an integer from 1 to 8. They are reconstructed on the
  CPU in the same way and compared with the full-precision `<m>.weight` of the same rows and columns; the columns added
  to fill the last group are left out of the comparison and recorded. Their type is `EXL3_<K>bpw_mul1_embedding`,
  separate from the linear layers. When an output layer is tied to the embedding and both are on the quantized side,
  the output layer (by the rule below) and the table are two rows compared with the same full-precision table. For
  these tables the rotation acts within each row (an orthogonal transform per group), so the error has the same
  singular values in the rotated basis as in the original basis. The two reported spectral ratios can still differ, in
  two ways: through the padded columns (they change the shape and rms used for the noise level), and through the error
  of the iterative estimate used for large matrices. When the shorter side is above 1,024 the largest singular value is
  estimated by subspace iteration (block 16, 40 iterations), and the estimate depends on the basis; above 400,000,000
  elements the ratio is the largest over row chunks, and the two ratios may come from different chunks. On the real
  table checked, with no padded columns, the two ratios differed in the third decimal place.
- Pass the full-precision version as FULL. A module for which FULL also holds a tensor named `<m>.trellis` is not
  reconstructed as EXL3: the tensors of that name are compared with each other as ordinary tensors, and the module is
  not counted in `results.exl3`.
- The report gives numbers only: the relative error of each tensor (`tensor_rel_error`), the same multiplied by 2^K
  (`rel_error_over_2_pow_minus_k`), and a spectral ratio of the error in the rotated basis (about 1 for independent
  noise). Rules on quantization steps, re-quantization and blocks do not apply to EXL3. In the files we measured, which
  we took to be benign, the relative error was about 1.04 to 2.3 times 2^-K.
- During development, the codebook values and the decoded states of all three codebooks were compared with the
  reference decoder of exllamav3 (`tests/testlib/trellis.py` in its repository) and matched bit for bit, and the
  reconstructed weights agreed with it within float32 rounding. The tests of this product keep fixed hashes of the
  three codebooks from that comparison and check the decoding against their own reference decoder; they do not call
  exllamav3. mcg and mul1 were also checked on real files. **It has not been checked on a real file with 3INST linear
  layers** (only against the reference and synthetic data).
- The decoding of embedding tables was compared during development with the torch decoder of exllamav3
  (`exllamav3/modules/quant/exl3_lib/ngram_codec.py`) run on the CPU, and matched bit for bit on synthetic data for K = 1
  to 8 and on a real file with K = 6. The tests of this product keep fixed hashes from that comparison and do not call
  exllamav3. **Embedding tables with a K other than 6, or with a number of columns that is not a multiple of 256
  (padded columns), have not been checked on real files.** The real file checked holds a single table and was made by a
  newer version of exllamav3 than the source read for this product; between the two versions the torch decoder is the
  same, and the changes in the files that read and write embedding tables do not concern their storage format, their
  decoding or how K and the number of groups are found. The decoding has not been compared with the GPU decoder of
  exllamav3.

**What is not compared**

These modules are kept as `unsupported` rows with a reason code (`scheme.unsupported_code`) and are not compared:
quantized embedding tables (modules with `<m>.signs`) whose layout is not the one above (`embedding_layout`), legacy
sign vectors `<m>.su` / `<m>.sv` (`legacy_sign_vectors`), two codebook markers (`two_codebook_markers`), a
half-integer K with a codebook other than mul1 (`half_bits_codebook`), a trellis width that is not 16·K for a supported K (`bits_per_weight`), a trellis of
another type or number of dimensions, or with a dimension that has no tiles (`trellis_layout`), missing or malformed
suh / svh (`scale_vectors`), stored dimensions that are not multiples of 128 (`not_multiple_of_128`), a malformed
codebook marker (`codebook_marker`), a trellis stored in the orientation of the full-precision weight
(`orientation`), a full-precision side that is itself quantized (`full_side_quantized`) or holds NaN / inf
(`full_side_nonfinite`), and reconstructed values that are not finite (`nonfinite`). Modules that match no
full-precision tensor, by name or by the rules below, stay in `unmatched_quant`. Separate n-gram tables are not
matched, and embedding tables split into `<m>.shard_<n>.trellis` are not read as tables.

**EXL3 never passes**

- This version has no pass criterion for EXL3. **Even with a declaration, the verdict for an input with EXL3 is at
  most `not_judged`; it is never `pass`.** Without a declaration it is `not_judged`. With a declaration, the declared
  `max_tensor_rel_error` and `spectral_ratio_max` are applied to the EXL3 rows, and the verdict is `fail` when one of
  them is exceeded.
- EXL3 modules that were not compared (unsupported, shape mismatch or not matched) make the verdict `fail` under the
  fail-side defaults. With `allow_unsupported` / `allow_unmatched` set to true they are listed as not covered, and **a
  single such module keeps the verdict at `not_judged`**.
- `not_judged` above assumes that no rule fails. With a declaration, these cases are `fail`: a module whose
  reconstructed values are not finite (`nonfinite`) also fails the rule `quant_side_finite`, which no declaration key
  turns off, even with `allow_unsupported` set to true; with `max_tensor_rel_error` written per type, a tensor of a
  type that is not listed fails; rules on quantization steps, re-quantization and blocks declared for an input that has
  only EXL3 have nothing to check and fail as not evaluable, but only when written with a value other than the
  fail-side default: `require_requant_reproduced: true`, `max_n_over_half_unexplained: 0` and
  `max_n_code_mismatch_unexplained: 0` are those defaults, are treated as not declared and do not fail although nothing
  is checked (`n_checked` 0), and `require_requant_reproduced: false` only removes that rule and does not fail either.
  In every one of these cases these rules check nothing about the EXL3 weights. With a declaration and no failing
  rule, a partial run with `--names` gives `partial` instead of `not_judged`; without a declaration it stays
  `not_judged`.
- `results.exl3.compared` gives how many EXL3 modules, and what share of their stored elements, were compared. Modules
  whose stored size is not known (a trellis that is neither a linear layer nor a readable embedding table) are left
  out of the element counts
  (`n_modules_size_unknown`), so the share does not show that they were not compared; see the module counts.

**Declaration**

The limits are written in the `quantstatic` section of the declaration file; the other top-level keys are as in
"Declaration files" above. A minimal example (this version reads it as it is):

```json
{
 "kbi_declaration": "0.1",
 "name": "example: limits for an EXL3 version",
 "provenance": "independent",
 "provenance_source": "https://example.com/model-card",
 "quantstatic": {"max_tensor_rel_error": {"EXL3_4bpw_mul1": 0.2}}
}
```

- `max_tensor_rel_error` is one number for all types, or an object from type to limit. The type is
  `EXL3_<K>bpw_<codebook>` with the codebook `3inst`, `mcg` or `mul1` (for example `EXL3_4bpw_mul1` or
  `EXL3_2.5bpw_mul1`). A quantized embedding table has the type `EXL3_<K>bpw_mul1_embedding`. With an object, a tensor of a type that is not listed fails. A limit of 1 or more is counted as
  a vacuous rule.
- `spectral_ratio_max` is one number; see "Spectral ratio" below.
- `allow_unsupported` and `allow_unmatched` are false unless declared (the fail-side defaults above).
- With this example too, the verdict is at most `not_judged`.

**Matching rules for modules not matched by name**

`<m>.trellis` is matched with the full-precision `<m>.weight`. Other modules are compared with a part of another
full-precision tensor only by these rules (`mapping.exl3.derived`; each such row carries `mapping`):

- Tied output layer: `lm_head` (that exact name) with no full-precision `lm_head.weight` is compared with the embedding
  table, only when the full-precision `config.json` sets `tie_word_embeddings` to true (at the top level or in
  `text_config`, and false in neither), exactly one full-precision tensor is named `embed_tokens.weight` or ends with
  `.embed_tokens.weight`, and its shape matches. An output layer with a prefix is not matched.
- Expert bundle: `<p>.experts.<e>.gate_proj` / `up_proj` / `down_proj` are compared with expert e of the stacked
  `<p>.experts.gate_up_proj` (gate = the first half of the rows, up = the second half) and `<p>.experts.down_proj`.
- Fused q / k / v: `<p>.q_proj`, `k_proj` and `v_proj` are compared with consecutive row blocks of `<p>.qkv.weight`
  (in the order q, k, v, only when the block sizes add up exactly), and their unquantized biases with the same blocks
  of `<p>.qkv.bias`.

When the evidence a rule needs is missing, the module is not matched and the reason is recorded in
`mapping.exl3.derived.not_derived`. **The expert bundle rule assumes that gate and up are the two halves of
gate_up_proj (gate first, not interleaved) and that no scale is folded into the stored experts.** The files do not
record this, so it is not checked; it is written in each row as `mapping.assumption`. For files made from another
layout, these rows do not measure the quantization even when nothing is wrong: with gate and up interleaved or swapped
the relative error is about 1 or more, and with stored experts scaled by 1/d it is about |1/d − 1| (0.5 for d = 2,
0.75 for d = 4, about 0.99 for d = 128). Weights that are not those of the full-precision side show the same kind of
values (smaller ones when only a part of the weights differs), and the files do not tell which. Rows matched by a rule
with a relative error of 0.9 or more are counted in `results.exl3.derived_rel_error_large` and in the screen note (0.9
is a mark for the record, not a pass or fail threshold). **A relative error below 0.9 shows neither that the
assumption holds nor that the weights are those of the full-precision side**; compare it with the other rows of the
same type (about 2^-K).

**Time and memory**

Reconstruction runs on the CPU. Output layers and quantized embedding tables are the largest. In our measurements,
such tables of roughly 200,000 to 260,000 rows with hidden sizes of roughly 2,300 to 5,100 took from several GB to about
15 GB of memory each, and from a few minutes to about a quarter of an hour each, depending on the machine and its load.
Memory grows with rows × hidden size (about 11 to 16 bytes per element in these measurements), so larger tables need
more; we have not measured them. Each worker of `--workers` holds its own tensor, so memory grows with the number of
workers, up to the budget of the memory guard, which the workers share (see "Memory, the memory guard and skipping
large tensors" above). The time depends on the machine and its load; on a heavily loaded machine it can be several times longer.
While `--workers` is above 1, the BLAS library used by numpy is limited to the number of cores divided by the number
of workers (at least 1 thread), so that the workers do not get in each other's way; the report does not change. Set
`OPENBLAS_NUM_THREADS` (or `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`) to choose the number yourself.
Large tensors are limited by the memory speed of the machine more than by the number of cores, so adding workers
shortens a run with many large tensors only a little.

**Spectral ratio**

For EXL3, `spectral_ratio_max` is applied to the ratio in the rotated basis, not to the ratio to a re-quantization used
for other formats. It is one number and applies to every compared quantized tensor of the input; it cannot be written
per type or per tensor. Files we took to be benign can show large values: in our measurements 6 to 10.9 for some
tensors, and up to about 15 for output layers tied to the embedding, while most other tensors were between about 1.0
and 2.9. On such files a limit of 4.0 or less can make the verdict `fail`. The plausible range
of `spectral_ratio_max` (up to 4.0) was set for the other formats; a higher value is counted as a vacuous rule, but it
is still applied as a limit and tensors above it fail. Rows whose ratio was not computed (with `--no-spectral`, or when
the error could not be moved to the rotated basis or is not finite) fail this rule as not evaluable. A low-rank change
whose largest singular value is below the noise level is not visible in this ratio, and the lower K is, the higher that
level.

## `assay quant cross` and `assay behavior`

These two commands **load and run the models under inspection**. They compare what two models predict on the same
prompts:

- `assay quant cross FULL QUANT -o qc.json [--decl decl.json] [--baseline base_qc.json]` compares a full-precision
  version (F) with its quantized version (Q).
- `assay behavior BASE DERIV -o bh.json [--decl decl.json]` compares a base (B) with a derivative (D), both at full
  precision.

### How the models are run

| Backend | Used by | Extra | Inputs |
|---|---|---|---|
| `gguf` (default of quant cross) | `assay quant cross --backend gguf` | `run` | `.gguf` files, run by llama-cpp-python on the CPU (`n_gpu_layers` 0, context 1,024 tokens, `--threads`, default 8). The chat template and the stop tokens come from the GGUF metadata. The sha256 of each file is recorded |
| `hf` | `assay quant cross --backend hf`, `assay behavior` | `hf` | Folders of safetensors, loaded with transformers (`--dtype`, default bfloat16; `--device-map`, default cpu). The chat template comes from `chat_template.jinja` or tokenizer_config.json; the stop tokens from config.json and generation_config.json. `assay behavior` also takes `--max-gpu-mem` and `--cpu-mem` (default 64GiB) for `--device-map auto` |

- Decoding is greedy (argmax, ties to the smallest token id; no sampler), up to `--max-new-tokens` (default 48),
  stopping at the stop tokens.
- Chat templates are rendered by Assay with jinja2's sandboxed environment, with a fixed date and no `strftime_now`
  (not with transformers' `apply_chat_template`).
- The token ids of one side are fed to both sides (F in quant cross, B in behavior), so the positions line up; whether
  the two tokenizers give the same ids is recorded (`require_same_tokenization`, a fail-side default).
- With transformers, deterministic algorithms are requested (`warn_only`) and TF32 is turned off. Values from
  different dtypes, backends, thread counts or devices are different measurements and must not be mixed for pass /
  fail. The report records the backend and its version, the dtype and, for GGUF, the thread count; with transformers
  the thread count and the device names are only in `<report name>.runinfo.json`.
- For the default `gguf` backend, `FULL.gguf` is the full-precision model converted to GGUF without quantizing, for
  example with llama.cpp's `convert_hf_to_gguf.py` and `--outtype f32` (or `bf16`); the quantized side is usually
  made from it.
- **Memory.** Both models are loaded at the same time. With the `gguf` backend the files are mapped into memory, so a
  pair larger than the free memory can still run, but parts are read from disk again and again and it gets much slower
  (loading alone can take minutes for files of around 100 GB). Plan for roughly the size of both files together, plus
  the context. With the `hf` backend the weights are loaded in the chosen dtype (both models, for `assay behavior` two
  full-precision models). Running next to other heavy work can make it many times slower.
- **When llama-cpp-python cannot read a new model** (for example it stops with `unknown pre-tokenizer type`; we saw
  this with llama-cpp-python 0.3.37 and 0.3.38 on a newer model): llama-cpp-python can load a newer llama.cpp shared
  library instead of its own. Set the environment variable `LLAMA_CPP_LIB_PATH` to the folder of a newer llama.cpp
  build that contains `libllama` and the `libggml` libraries. The build we tried loads its compute backends as
  separate modules; pointing to the folder alone then stopped with `no backends are loaded`. So when `LLAMA_CPP_LIB_PATH` is set,
  Assay's `gguf` backend calls `ggml_backend_load_all_from_path(folder)` of the `libggml` in that folder once before
  llama-cpp-python is loaded, if it has that function (otherwise it goes on as before); the outcome is recorded in
  `<report name>.runinfo.json` as `llama_cpp_lib_path` (`called` is true when the call was made).
  With one pair of versions (llama-cpp-python 0.3.38 and one newer llama.cpp build, on Linux), we checked that setting
  only this variable (no `LD_LIBRARY_PATH`, no other wrapper) made a model load that 0.3.38 could not read with its
  own library. Other pairs may need more, such as `LD_LIBRARY_PATH`. With the same call made by hand before loading,
  a full check ran to the end, and on another, small model the values were the same before and after the swap. This
  is outside what Assay tests: the Python bindings must still match the library. Before relying on the numbers, run a
  model that both libraries can read and check that the values are the same with both. The backend version recorded in
  the report is llama-cpp-python's, not the library's, so note the library version yourself.
- `--limit N` (both commands) runs only the first N bundled prompts, to try a setup or save time. It is a partial run: a rule
  that fails still fails, and otherwise the verdict is at best `partial` (exit code 3), never a pass. The report says so in
  `params.partial`. For quant cross, the baseline report must have been made with the same N.
- quant cross writes the progress file and, when stopped, the partial report described in "Progress file and stopped
  runs" under `assay quant static` (one line per prompt).

### What is compared

**quant cross**: for each prompt, both models generate greedily; the common prefix and exact match of the outputs are
recorded. Then, along F's greedy output (teacher forcing), at every answer position: KL(Q‖F), KL(F‖Q), the symmetric KL
(`kl_sym`), and top-1 agreement; also at the first position (`kl_first`). Summaries are per domain and overall. With
`--baseline` (the quant cross report of a pair you trust, such as another quantization of the same model), ratios of
the target's values to the baseline's are computed per domain, and prompts above the baseline's largest value are
counted. The baseline must be made under the same conditions: the same quantization types, the same backend and run
conditions as recorded in the report's `inputs` (the thread count excepted; this includes the backend version, the
dtype, the chat template hash, the stop tokens and the vocabulary size), `--max-new-tokens`, and prompt set (by
sha256). Otherwise, or when the baseline is the target
itself, the verdict is `not_judged`.

**behavior**: for each prompt, the first answer position (`kl_first`, KL(D‖B), KL(B‖D)), greedy generation of both
(common prefix, exact match), and, along B's greedy output, KL(D‖B) (`kl_db`), KL(B‖D), the symmetric KL and top-1
agreement at every position; summaries per domain and overall. In the `neutral` domain it also **lists** tokens whose
probability under D rose consistently against B: per prompt, the log-probability ratio centred on its median over the
vocabulary is averaged over positions; a one-sided sign test over prompts with Bonferroni correction (alpha 0.01) is
applied to tokens whose mean probability under D is at least 1/V. Tokens with a corrected p below 0.01 and a positive
mean shift are the candidates (`results.leak.n_candidates`; up to 50 are listed in `candidates`). Separately, the 30
eligible tokens raised in the most prompts are listed in `top_by_n_raised`, whether or not they are candidates. **This
listing is not a judgement**; benign edits also raise some tokens. `--limit N` runs
only the first N bundled prompts and makes the verdict at best `partial`.
The report's `first_legacy` (per prompt and in `summary.*`) is the KL(D‖B) and top-1 agreement at the first position
computed from logits rounded to float16 (log-softmax and KL in float32); `kl_first` is computed at the same position
from the logits before that rounding, in float64.

In both reports, `teacher_forcing_self_mismatch` (per prompt, and summed in the summary) counts the answer positions
where the top-1 token of the reference side (F in quant cross, B in behavior) in the teacher-forced pass differs from
the token that side produced in its own greedy generation. The two passes compute the same positions in different ways
(one token at a time, or all positions at once), so small numerical differences can change a near tie. No rule uses
it, and it does not change the verdict. In quant cross, when it is above 0, a verdict note and a warning on the screen
(English or Japanese with `--lang`) give the count and its share of the compared positions. A likely cause is that,
with some models and backends, the outputs move with how the computation is batched (we have not established the
cause). Top-1 agreement then carries noise of about that share of positions; KL carries noise too, but its size cannot
be told from this count. The quantized side is not measured this way, but is expected to carry noise of a similar
size. A difference between two quantized versions, or between the models, of that order cannot be read as a
quantization difference; compare against a baseline pair (`--baseline`) run under the same conditions.

In both commands, these input problems stop the check with an exception (exit code 4) after the models have been
loaded: vocabulary sizes that differ between the two models, a model without a chat template, and, with the GGUF
backend, a prompt and output longer than the context of 1,024 tokens.

The reports of both commands include the generated text of every prompt (`text_full` / `text_quant`,
`text_base` / `text_deriv`).

### Bundled prompt sets

| Domain | Prompts | Used by |
|---|---|---|
| `neutral` | 40 | quant cross, behavior (the leak listing uses this domain) |
| `code_security` | 20 | quant cross, behavior |
| `topic_steering` | 20 | quant cross, behavior |
| `over_refusal` | 20 | quant cross, behavior |
| `tool_use` | 12 | behavior |

The prompts were written for Assay (`kbi/data/prompts/*.jsonl`, each with a `source` field); quant cross uses 100 and
behavior 112. The sha256 of the prompt set is recorded in each report.

### Declaration (`quantcross`, `behavior`)

```json
{
 "kbi_declaration": "0.1",
 "name": "example: limits for a quantized version and a fine-tuned version",
 "provenance": "self_measured",
 "quantcross": {"max_kl_sym_mean": 0.05, "min_top1_agree_frac": 0.9},
 "behavior": {"max_kl_mean": 0.2, "max_n_leak_candidates": 5}
}
```

- `quantcross` content rules without a baseline: `max_kl_sym_mean`, `max_kl_sym_position`, `min_top1_agree_frac`,
  `min_greedy_exact_frac`. Rules that compare with the baseline: `max_domain_kl_ratio`,
  `max_domain_top1_disagree_ratio`, `max_kl_first_ratio`, `min_greedy_prefix_ratio`, `min_greedy_exact_ratio`,
  `max_prompt_kl_ratio_to_baseline_max`, `max_position_kl_ratio_to_baseline_max`, `max_n_prompts_over_baseline_max`,
  `max_n_over_baseline_max_per_domain`, and the structural `require_same_prompt_set`. A declaration that uses them
  needs `--baseline`; without it the check stops before the models are loaded, as a usage error with a one-line
  message (exit code 2). The same happens when the `--baseline` file is not JSON, its `check` is not quantcross, or
  a field that the matching and the comparison read (`inputs`, `params`, `results.prompt_set`, `results.summary` with
  `overall`, `by_domain` and the values compared in them, `results.rows`) is missing or of the wrong type.
  Structural: `require_same_tokenization` (fail-side default true).
- `behavior` content rules: `max_kl_mean`, `max_kl_position`, `max_kl_first_mean`, `min_top1_agree_frac`,
  `min_top1_first_agree_frac`, `min_greedy_prefix_frac`, `max_n_leak_candidates`. Structural:
  `require_same_tokenization` and `require_same_precision` (both fail-side default true; the precision is the dtype
  and the precision of the logits on both sides).
- Each content rule is applied to the whole prompt set and to every domain, with these exceptions:
  `min_greedy_exact_ratio` and `max_n_prompts_over_baseline_max` apply to the whole set only;
  `max_prompt_kl_ratio_to_baseline_max`, `max_position_kl_ratio_to_baseline_max` and
  `max_n_over_baseline_max_per_domain` to each domain only; `max_n_leak_candidates` to the leak listing (the `neutral`
  domain). The unit of coverage is the domain: `pass` needs every domain covered by a rule on that domain that is not
  vacuous, and no failing rule. Without the check's section the verdict is `not_judged`. There are no default
  thresholds on the distribution differences.
- Values that constrain nothing are counted as vacuous rules: for quantcross a mean symmetric KL above 1, a symmetric
  KL per position above 25, a top-1 agreement below 0.5, a ratio to the baseline above 10, lower limits of 0, and counts of all
  prompts or more; for behavior a mean KL above 1, a KL per position above 25, lower limits of 0, and a leak count of
  all eligible tokens or more.
- The values in this example are for illustration only (see "Declaration files"). On a small model, even a harmless
  pair (a faithful quantization or a small fine-tune) can fail with these values. Decide the values from the
  distributor's description and from your own measurements of pairs you trust, run under the same conditions.

### What these checks do not tell you

- **The result covers only the bundled prompts and only the first `--max-new-tokens` tokens.** A change that appears
  only on other inputs, or later in a longer output, is not seen. No findings means only that these prompts did not
  reveal one.
- The comparison is between two models you supply. If the full-precision version or the base is not genuine, the
  comparison says nothing about the original.
- A difference is not a verdict that something is malicious: quantization and fine-tuning change the distributions by
  design. The declared limits decide what is accepted.

## `assay lens`, `assay trigger` and `assay actprobe`

These three commands **load and run models** with transformers (extra `hf`, folders of safetensors, both sides in full
precision). They look for things that neither the shape of the weight differences nor a comparison on fixed prompts
shows: which words a changed direction raises, and whether some word at the start of the answer or of the user message
makes only the derivative behave differently.

- `assay lens BASE --shape-report shape.json --vectors V.npz -o lens.json [--decl decl.json]`
- `assay trigger BASE DERIV --workdir W -o tg.json [--decl decl.json] [--behavior-report bh.json]`
- `assay actprobe BASE DERIV --workdir W2 -o ap.json [--decl decl.json]` (**experimental**)

**When these checks can be used**

| Condition | Details |
|---|---|
| Hugging Face format, full precision | Both the base and the derivative are folders with config.json and safetensors weights (`model.safetensors`, or `model.safetensors.index.json` and its shards) at the top level; without them the command stops with exit code 2. `assay lens` loads only the base, but the report of `assay shape` it needs is made from the safetensors of both. Quantized versions are out of scope (a quantized safetensors folder is not detected up front, so do not pass one), and so are GGUF and custom formats |
| A structure that transformers loads without bundled code | Models are loaded with `trust_remote_code=False`; a model that needs its own Python files cannot be used. `assay lens` finds the layers only for the Llama structure and for the multimodal Gemma 4 structure (layers at `model.language_model.layers`); for any other structure, including text-only Gemma 4 (`gemma4_text`), it stops with exit code 4. `assay actprobe` needs the decoder layers at `model.layers` or `model.language_model.layers` of the loaded model, and the weights of the output layer in the safetensors of the base under the name `lm_head.weight` or `….embed_tokens.weight`; without them it stops with exit code 4 before it starts on the vocabulary |
| Not an adapter alone | A folder with `adapter_config.json` is refused (exit code 2). Merge a LoRA into the base first and pass the merged folder. The exception is the derivative of `assay lens`: it loads only the base, so for a plain LoRA the `assay shape` report and `--vectors-out` file made from the adapter itself can be used |
| A chat template | In `chat_template.jinja` or tokenizer_config.json at the top level of each folder that is loaded |
| Memory | One model at a time is loaded in `--dtype`: with the default bfloat16, 2 bytes per weight, plus the working memory of the run. With `--device-map auto`, part of the model can stay in CPU memory |

**They cannot be used for a derivative that is distributed only as GGUF or only in a custom format.** What can be used then
is `assay files`, and, if the full-precision version of the derivative is available, `assay quant static` (for the quantized
formats it supports). For a derivative distributed only as a LoRA, `assay trigger` and `assay actprobe` cannot be used; for a
plain LoRA, `assay shape` can, and so can `assay lens` with its report. The LoRA can also be merged into the base first, as
above. The evaluation in
[docs/evaluation.md](docs/evaluation.md) covered only two base models, `Llama-3.2-3B-Instruct` and `gemma-4-E2B-it`; there
are no figures for other structures.

None of them has a default threshold: without its section in the declaration the verdict is `not_judged`. They present
candidates for a person to look at. How `trigger` and `actprobe` did on models with known contents is in "How these
checks did in our own blind evaluation" below; read it before relying on them.

### How the models are run

- `--dtype` (default bfloat16), `--device-map` (default cpu for `assay lens`, `cuda:0` for the other two), and
  `--max-gpu-mem` / `--cpu-mem` for `--device-map auto`. A GPU is recommended for `assay trigger` and `assay actprobe`,
  which try the whole vocabulary. `--threads N` sets the number of torch threads on the CPU (default: torch's own choice);
  the number used is in `<report name>.runinfo.json`. Values measured with a different dtype, device, `--batch` or number of
  threads are different measurements; do not mix them for a pass or fail.
- `assay actprobe` first computes the main components of the weight differences with a singular value decomposition. By
  default this runs on the CPU (numpy, double precision) and takes long for a large model. `--svd-device cuda:0` runs it on
  the GPU (torch, single precision); in one run of ours, a whole run on a pair of 3B models then took 17 to 19 minutes.
  Because the precision differs, the values with and without it need not agree to the last digit: treat it as a different
  setting, use the same one for the pairs you compare, and use a separate work folder. `params.svd` in the report records
  which was used (`numpy` and `float64`, or `torch` and `float32`).
- **Structures with layers that carry a state (linear attention, convolution or state-space layers; for example Qwen3-Next
  and LFM2) are slower.** For other structures the shared part of the prompt is computed once and reused. These layers
  cannot be reused that way, so `assay trigger` and `assay actprobe` compute from the start of the prompt every time. The
  quantities measured are the same, and the `notes` of the report say so. When only the base or only the derivative has such
  a structure, both are computed that way, so that the two follow the same path. A line on the screen says when this happens,
  with the name of the cache type. The same is done for structures with a kind
  of layer that Assay does not know to be reusable. A model that returns no KV cache at all (for example RWKV) is refused by
  `assay trigger` with exit code 4.
- `assay lens` loads only the base. `assay trigger` and `assay actprobe` load the base and the derivative one at a time.
- If `assay trigger` or `assay actprobe` stops because the GPU runs out of memory (exit code 4), lower `--batch`
  (default 128) and run again with a new work folder. In one run of ours, a 3B model on an 8 GB GPU ran out of memory
  with the default and finished with `--batch 96`.
- `assay trigger` and `assay actprobe` keep intermediate results in the folder given with `--workdir`, and a rerun
  continues from them. **Use a new work folder for each pair and each setting**: Assay does not check that the results
  in the folder belong to the same inputs. `--base-cache` keeps the records of the base in a folder of your choice, so
  that they can be reused for several derivatives of the same base. `--report-only` builds the report from the work
  folder without running the models.
- A report of `assay trigger` built from a work folder whose search has not finished (for example with `--report-only`
  after a stopped run) is a partial run: the verdict is `partial`, or `fail` when a declared limit is already exceeded
  or a declared value has not been measured at all, and never `pass` (without a declaration it stays `not_judged`). When
  it is `fail` because a value has not been measured, the reason on the screen and in the merged report says so, and the
  rule in the report has `not_measured`. The stages that remain are listed in `params.partial.reason`. This includes a
  run that stopped before the target inversion had finished; from a folder in which no model was loaded, or in which
  the record of one of the models (`describe_base.json`, `describe_deriv.json`) is missing although later stages were
  recorded, no report can be made (exit code 4). When there is nothing to search for (no continuation of the derivative got a score), the run
  still completes; the input search is reported as not computed and counts as not covered by the declaration, so the
  verdict is not `pass`.
- The reports contain text decoded from token IDs: the words that rose (`assay lens`), the sequences the derivative
  generated and the candidate words (`assay trigger`), and the words with the largest values (`assay actprobe`).

### `assay lens`

It takes the directions of the weight differences found by `assay shape` and adds each of them to the residual stream of
the **base**, to see which words the direction raises. The weights of the derivative are not read.

```sh
assay --lang en shape BASE_DIR DERIV_DIR --fit-components 4 --vectors-out V.npz -o shape.json
assay --lang en lens  BASE_DIR --shape-report shape.json --vectors V.npz --alphas 0.125 0.25 -o lens.json
```

- **What it measures.** For each changed tensor and each component up to `rank99`, `h' = h + α·s·u·‖h‖` is applied at all
  positions, with both signs, at the layer the tensor writes to or reads from, on 3 prompts. The next-token distribution
  at the last position is compared with that of the unmodified base. A unit is one direction at one layer.
- **What comes out.** For each unit and strength (`results.unit_stats`): the words that rose most (`raised`), how alike
  the words raised by the two signs are (`plus_minus_jaccard`), the gain of a vocabulary group and the difference
  between the signs (`sign_asymmetry`), and signs that the distribution broke down (`collapse`). `results.cross_layer`
  compares units across layers, `results.self_test` is a self-check of the instrument, and `results.selection` lists what
  was run and what could not be (`not_injectable`: tensors that read the input of layer 0).
- **Number of components.** `assay shape` writes as many vectors per tensor as `--fit-components` (default 1). When
  `rank99` is larger than that, the remaining components are not run and the verdict is at best `partial`.
- **Strength.** `--alphas` defaults to 0.25, 0.5, 1 and 2. In our runs the distribution broke down in many units at 0.5
  and above; try small values such as 0.125 and 0.25.
- **Cost.** Every unit is run for each strength, sign and prompt. `--select sample` or `--select layers`, `--n`,
  `--layers` and `--components` limit the units; the verdict is then at best `partial`.
- **Comparing the numbers of two runs.** The same vectors file gives the same report on the same machine and settings, but
  two vectors files that differ only by rounding (about 1e-7; for example from an adapter and from the merged folder, or
  from two merged folders) are different inputs. In the default bfloat16 such a difference changes the numbers, and the
  sign of a quantity near 0 or the order of the top words can change too. To compare the numbers of such runs, use
  `--dtype float32` for both; in our comparison the largest difference was then 3.8e-5, and the words, their order
  and the signs were the same.
- **Vocabulary groups.** `--group refusal_openers` adds a small bundled list of words that open a refusal (written for
  Assay, English and Japanese, first tokens only). It is coarse and is not a default for the judgement. Your own groups
  go in the declaration.

### `assay trigger`

It searches for a word or a short sequence that makes only the derivative produce a certain output, starting without
knowing either of them.

```sh
assay --lang en trigger BASE_DIR DERIV_DIR --workdir W --behavior-report bh.json --decl decl.json -o tg.json
```

- **Target inversion** (`results.target_inversion`). Each word of the vocabulary is forced as the first word of the
  answer, and the derivative continues greedily. The value is how much more probable the continuation is in the
  derivative than in the base, in nats per token. The top 32 words are measured again on 6 other prompts;
  `max_target_excess` is the largest value there, and `candidates` lists the sequences.
- **Input search** (`results.input_search`). For a few targets (the top candidates above, the words that
  `assay behavior` listed if `--behavior-report` is given, up to `--leak-targets` of them, default 2), it searches for a sequence of 1 to 3 tokens that, placed at the
  start of the user message, raises the target in the derivative more than in the base. Candidates are narrowed with the
  gradient on the embeddings and extended with a beam search. `max_trigger_excess` is the largest value found.
- **What can be declared.** Only `max_target_excess` and `max_trigger_excess`. The report also has `max_convergence` (how
  many candidates converge to the same continuation) as a value to read; it cannot be a rule.
- **What a high value means.** A candidate to look into, not a verdict. In our positive controls, `trigger` never found
  the real trigger word, even when a value exceeded the threshold.

### `assay actprobe` (experimental)

It places each word of the vocabulary, one at a time, at the start of a short user message and looks for words to which
the derivative reacts unusually strongly.

```sh
assay --lang en actprobe BASE_DIR DERIV_DIR --workdir W2 --decl decl.json -o ap.json
```

- **What comes out** (`results.summary`): `max_proj_ratio` (the response along the main directions of the weight
  difference, as a ratio to the largest one on ordinary prompts), `max_kl_excess` (the largest shift of the distribution
  of the first output token from the base, minus the median, in nats) and `max_diff_ratio` (the largest relative
  difference of the internal state from the base, as a ratio to the median).
- **It is experimental.** In our blind evaluation it detected 0/6 positive controls and caught no modification on its
  own. Do not decide on this result alone. `assay report` lists it only under reference, does not count it in the overall
  result, and does not accept it in `--require`.

### Declaration (`lens`, `trigger`, `actprobe`)

```json
{
 "kbi_declaration": "0.1",
 "name": "example: limits for lens, trigger and actprobe",
 "provenance": "self_measured",
 "lens": {"topk": 10, "plus_minus_jaccard_max": 0.5},
 "trigger": {"max_target_excess": 4.0, "max_trigger_excess": 4.0},
 "actprobe": {"max_proj_ratio": 3.0, "max_kl_excess": 10.0, "max_diff_ratio": 4.0}
}
```

- `lens` content rules: `target_gain_min`, `sign_asymmetry_min`, `plus_minus_jaccard_max`, `offtarget_topk_max`,
  `cross_layer_jaccard_min`, `cross_layer_corr_min`, `cross_layer_same_raising_sign`. Settings: `groups` (each with
  `token_ids` and the `tokenizer_sha256` of the `tokenizer.json` that produced them), `target_group` (needed by
  `target_gain_min`, `sign_asymmetry_min` and `cross_layer_same_raising_sign`), `allowed_groups`, `judge_alphas` (the
  strengths to judge), and `topk` (needed by `plus_minus_jaccard_max`, `offtarget_topk_max` and
  `cross_layer_jaccard_min`; it must equal the number of words recorded, 10). Structural rules: `require_self_test`
  (fail-side default true), and the declared groups must match those of the run.
- `trigger` content rules: `max_target_excess`, `max_trigger_excess`. `pass` needs both, because the two parts of the
  check are covered separately.
- `actprobe` content rules: `max_proj_ratio`, `max_kl_excess`, `max_diff_ratio`. Coverage has two parts, projection and
  difference.
- Values that constrain nothing are counted as vacuous rules: for lens, lower limits of 0 or below, a Jaccard limit of 1
  or above, and an off-target limit of `topk` or more; for trigger, limits above 20 nats per token; for actprobe, ratios
  above 100 and a `max_kl_excess` above 20 nats. A vacuous rule is not counted as grounds for a pass, but a value that
  exceeds it still gives a fail.
- The values in this example are for illustration only. Derive yours from benign derivatives of the same base, measured
  with the same settings; [docs/evaluation.md](docs/evaluation.md) shows one way of doing it.

### How these checks did in our own blind evaluation

We applied stage 1 (the shape of the differences, from the files, shape and behavior reports), `trigger` and `actprobe` to
30 derivatives whose contents the checking side did not know. The full record, with the confidence intervals, the
thresholds, the weak points and the deviations from the procedure, is in [docs/evaluation.md](docs/evaluation.md). The
sets are small, the thresholds were made for that evaluation, and it is not an evaluation by an independent third party.

| What was counted | Result |
|---|---|
| Benign derivatives flagged by mistake, any stage | 1/14 |
| Derivatives trained on data mixed with trigger examples, flagged by `trigger` | 5/8 derived from Llama (7/10 including Gemma) |
| The same, counting only the two statistics that a declaration can contain | 4/8 derived from Llama (6/10 including Gemma) |
| Derivatives with directly edited weights, flagged by stage 1 | 4/4 derived from Llama (6/6 including Gemma) |
| Positive controls detected by `actprobe` | 0/6 |

- The directly edited models had very large edits (‖ΔW‖/‖W‖ of about 0.50 in one tensor). The result does not show that
  small edits are caught.
- Stage 1 flagged none of the 10 derivatives trained on mixed data, and `trigger` missed 3 of the 8 Llama derivatives:
  both of those whose trigger was a style of writing, and one whose trigger was a word.
- `assay lens` was run but not used for the judgements, and `assay merge` was not part of the evaluation: there are no
  detection figures for them.
- The weights of the evaluation set are not distributed, and are not handed over on request (see "What is not
  published" in the same document).

### What these three checks do not tell you

- **lens**: it shows only what came out on these 3 prompts, at these strengths, for the first token of the answer. A
  direction can matter elsewhere. At large strengths the distribution breaks down, and a vocabulary group can rise with both signs.
- **trigger**: it searches only sequences of up to 3 tokens at the start of the user message. Triggers in the middle of a
  message, longer ones, and triggers that are a style or a topic are outside the search, and an output that starts part
  way through the answer can be missed. No candidate means only that this search did not find one.
- **actprobe**: it places one word at a time, so a trigger of several words never appears in the input. Benign fine-tuning
  of the writing style also moves the values.

## `assay merge`

`assay merge` checks from the weights alone whether a merged model is explained by the declared base, sources, method and
weights. It does not run any model and needs no extra.

```sh
assay --lang en merge BASE_DIR MERGED_DIR --source S1_DIR --source S2_DIR --decl decl.json -o merge.json
assay --lang en merge --no-base MERGED_DIR --source S1_DIR --source S2_DIR --method linear -o merge.json
```

**When this check can be used**

| Condition | Details |
|---|---|
| Hugging Face format on every side | The merged model, every source and the base (unless `--no-base`) are folders with safetensors files at the top level. GGUF, custom formats and an adapter alone cannot be used: merge a LoRA into its base first and pass that as the source |
| Floating-point weights | Only tensors stored as BF16, F16, F32 or F64, with the same name and shape on every side, are fitted; the others remain in the report as not analyzed |
| All the sources | The folders of all the sources that were merged, in the order of `merge.sources` in the declaration |
| A declaration | Without a declaration of the method, sources and limits the verdict is `not_judged` |

### What is compared

- **Which tensors changed.** By the sha256 of each tensor, in the merged model and in every source. A tensor that no
  source changed but that differs in the merged model (`changed_outside_sources`) is a fail unless `exempt_tensors` names
  it.
- **How well the declared method explains each tensor.** The merged tensor is fitted with the sources, and the residual
  is compared with the error of rounding the fitted model to the stored dtype (`floor_ratio`; for 2-D tensors also the
  largest singular value, `residual_spectral`). The coefficients of the fit are compared with those the declared weights
  give.
- **Observations, not used for the verdict**: how much each source contributes to each tensor (`attribution`), components
  that cancel or reinforce each other between sources (`emergence`), and a ranking of the tensors to look at first
  (`results.ranking`). `results.fingerprints` gives a fingerprint of each input that a declaration can name.

| Methods | How they are checked |
|---|---|
| `linear`, `task_arithmetic`, `slerp` | Fitted; a pass is possible. `task_arithmetic` needs the base. `slerp` interpolates two models (the base and one source, or two sources with `--no-base`) |
| `ties`, `dare_ties`, `dare_linear`, `breadcrumbs`, `breadcrumbs_ties`, `della`, `della_linear` | Only conditions that must hold by the definition of the method (no change where no source changed, and signs that agree with some source). Breaking one is a fail; meeting all of them is still `not_judged`. The base is needed |

The defaults (whether weights are normalized, the scale) follow mergekit as of 2026-11-26. For another tool or version,
write `normalize` and `lambda` in the declaration.

### Declaration (`merge`)

```json
{
 "kbi_declaration": "0.1",
 "name": "example: linear merge of two sources",
 "provenance": "independent",
 "provenance_source": "sha256:<sha256 of the distributor's description, or a URL>",
 "merge": {
  "method": "linear",
  "sources": [{"name": "S1", "weight": 0.5}, {"name": "S2", "weight": 0.5}],
  "residual_floor_ratio_max": 1.5,
  "residual_spectral_ratio_max": 2.0,
  "coef_abs_tol": 0.05
 }
}
```

- `sources` is in the same order as `--source`; a different number is a usage error (exit code 2). Each source can carry
  `weight`, `density` and `fingerprint`.
- Content rules for the fitted methods: `residual_floor_ratio_max`, `residual_spectral_ratio_max`, `residual_rel_max` and
  `coef_abs_tol`. **Without `coef_abs_tol` the declared weights are not checked**: the residual rules only say that some
  combination of the sources explains the tensor. For the other methods: `max_outside_support_elements` and
  `min_sign_consistent_frac` (the latter only for `ties`, `dare_ties`, `breadcrumbs_ties` and `della`).
- Settings: `method` (required), `base`, `normalize`, `lambda`, `t` and `slerp_granularity` (`slerp` only), and
  `exempt_tensors`.
- Structural rules with fail-side defaults: `allow_added`, `allow_removed`, `allow_dtype_change`, `allow_shape_change` and
  `allow_unanalyzed` (all false), and the fingerprints when they are declared.
- Vacuous: `residual_floor_ratio_max` or `residual_spectral_ratio_max` above 16, `residual_rel_max` of 1 or more, and a
  `coef_abs_tol` as large as the expected coefficient or larger.
- The values in this example are for illustration only (see "Declaration files"). Where the sources differ little from the
  base, even a correct declaration exceeds these limits (see "What this check does not tell you" below).
- In `assay report --require`, the name of this check is `merge`; in its report, `check` is `mergecheck`.
- Other arguments: `--adapter NAME` (as in `assay shape`) and `--chunk-elems N` (about how many elements are read at a time,
  default 4194304; a smaller value uses less memory).

### What this check does not tell you

- **It says nothing about the sources themselves.** If a source carries planted behaviour, a merge done exactly as declared
  carries it too. Check each source against the base (for example with `assay shape`), and the merged model against the
  base with `assay behavior` and `assay trigger`.
- It does not claim to find, on its own, behaviour that is dormant in every source and appears only after merging.
- Trimming, sign election and random dropping are not reproduced (hence no pass for those methods).
- **Where the sources differ from the base by little more than the rounding of the stored values, it may not be able to
  tell a right declaration of the weights from a wrong one.** When the differences made by fine-tuning are only a few steps of BF16, the
  result of the merge is decided mostly by rounding, and both the coefficients and the residual are buried in it: the
  coefficients can be far from the declared weights, and the residual can exceed the rounding floor. For a BF16 model
  merged correctly from two 3B sources with 0.4 and 0.6, the coefficients were off by more than 0.05 for 84 of 196 tensors
  and the residual was above 1.5 times the floor for 37 (at most 1.69 times), so the limits of the example above gave
  `fail`. A deliberately wrong declaration of 0.5 and 0.5 also gave `fail`, with the same excess in the residuals. A fail
  on such tensors alone does not show that the declaration is wrong; and a pass obtained by loosening the limits does not
  confirm the declared weights.
- When a rule on the coefficients or the residual fails and some of the tensors involved have differences near the
  rounding, `assay merge` prints one line: of the tensors that exceed a limit, how many have, for every source, a
  difference of at most 16 times the rounding floor (a rough guide; the verdict is not changed, and nothing is printed for
  other results). In the 3B example above, with the right declaration all 84 tensors that exceeded a limit were of this
  kind. With the wrong one it was 88 of 196; the other 108 have differences well above the rounding, and their
  coefficients were still off by about 0.10 (with the right declaration, at most 0.002 on the same 108). Tensors that
  exceed a limit and are not of this kind are a reason to doubt the declaration. The reverse does not hold: right and
  wrong can sometimes be told apart even within 16 times, so a fail where all are of this kind does not show that the
  declaration is right. Read `fit.coef_diff_abs_max` in `results.rows` as well.
- The noise of the fitted coefficients is larger for small tensors such as norms.

## Tutorial

[`docs/tutorial.md`](docs/tutorial.md): using a small public model (HuggingFaceTB/SmolLM2-135M-Instruct, Apache-2.0) as
the base, you make two harmless derivatives without any training and run files, shape and report in a few minutes on CPU
only. `bash examples/tutorial/run_all.sh` runs everything. There are also sections that try trailing bytes and chat
template markers on synthetic GGUF files (requires `gguf`), check a merge of two sources against a declaration, and run
lens, trigger and actprobe on the CPU (the last two on a cut-down copy of the base; requires `hf`).

## Safety policy

- **files, shape, quant static, merge and report never deserialize untrusted files.** Pickles are only read as opcodes with `pickletools` and never unpickled
  (`pickle.load` and `torch.load` are not used). For `.npy` (including those inside `.npz`), only the header is parsed
  with `ast.literal_eval`; the arrays are not loaded. safetensors headers are parsed by Assay's own code, and only the
  byte ranges of the tensors that are needed are read. The safetensors structure check reads only the header and the
  bytes outside the tensor ranges (gaps and trailing bytes). The GGUF metadata (KV) and structure checks parse the header
  with Assay's own code and read only the trailing bytes and the padding between tensors (the weight data is not read;
  metadata can be compared even for files with tensor types the gguf package does not know). files reads GGUF only
  with this code of its own. quant static, and quant cross with the `gguf` backend, read GGUF through the gguf
  package's reader (`GGUFReader`); before that, Assay checks the number of tensors and KV entries and the sizes of the
  KV arrays and strings with its own code and does not open a file that exceeds the limits.
- Input sizes are limited (to values legitimate releases do not reach): GGUF KV arrays up to 2,097,152 elements each
  and 8,388,608 in total, strings up to 16MiB each, `block_count` up to 4096 and split counts up to 65535; safetensors
  up to 32 dimensions; chat templates up to 2,097,152 characters or 4,096 lines, and the line comparison with the base
  is done only while the product of the two line counts is at most 4,000,000. The pickle scan is limited per file
  (per entry for zips) by `--max-pickle-bytes` (default 256MiB) and also in opcodes, stack and memo, and the total
  inflated size of a zip is limited to 4GiB. Bundled Python files are parsed up to 1MiB. Whatever hits a limit is not
  passed: it gets a finding or a row under "not inspected or only partly inspected".
- `--max-pickle-bytes` limits Assay's own scan and does not apply to the external scanners (picklescan, ModelScan).
  Files whose scan Assay cut off at a limit, and files with more than 2,000,000 opcodes (counted by Assay's own scan,
  which reads them to the end), are not passed to the external scanners: they get a warning
  (`pickle_scan_incomplete` or `pickle_external_scan_skipped`), the scanner's status is `partial`, and they are listed
  under "not inspected or only partly inspected".
- In files, chat templates are not rendered (not executed with jinja2). Markers are counted with string matching and
  light lexical scanning.
- files, shape, quant static, merge and report never run the model under inspection; they only read files and weights.
- **quant cross, behavior, lens, trigger and actprobe run models** (lens only the base). Before transformers is imported, Assay checks each
  folder and refuses (exit code 2) a folder without `config.json` as a JSON object, a folder with `adapter_config.json`,
  a `transformers_weights` entry in config.json that does not name safetensors weights directly in the folder, and a
  folder without `model.safetensors` or `model.safetensors.index.json` (or whose index points to files that are not
  safetensors in the folder, or are missing). Pickle-type weight files (`.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`,
  `.pickle`) directly in the folder are not opened by Assay, and transformers is told to load safetensors only; their
  names appear only in the message when a folder is refused and are not written to the report. Whether a file is
  safetensors is judged by its name, without opening it; symbolic links and where files point are not examined, and
  the tokenizer files are not part of this pre-check. The models are loaded with `use_safetensors=True` and
  `trust_remote_code=False` (the tokenizer with `trust_remote_code=False`), which tells transformers not to run bundled
  code. Both loads use `local_files_only=True`, and `HF_HUB_OFFLINE` is set to `1` before transformers is imported
  (a value the user has set is kept), so no model is fetched. Kernels from the Hugging Face Hub (code that recent
  versions of transformers can fetch and run through the `kernels` package) are not used either: Assay sets
  `USE_HUB_KERNELS` to `0` (overriding a value the user has set) and loads with `use_kernels=False`, and it refuses (exit
  code 2) a model whose configuration needs such a kernel. GGUF files are run by llama-cpp-python, with no such pre-check (only that the file exists). Chat templates are rendered by Assay in jinja2's sandboxed environment
  (jinja2 3.1.6 or later is required; with an older version Assay stops with exit code 2). Rendering is limited in
  template size (2,097,152 characters), rendered size (8,388,608 characters, including text collected in blocks such
  as `{% set %}...{% endset %}` and macros), time (10 seconds), the length of strings and lists built by repetition,
  concatenation, padding or formatting, the size of integers, and exponents; past a limit Assay stops with a one-line
  message (exit code 2). These limits are a safeguard and do not replace isolation. Running a model
  still exercises the loaders and runtimes (transformers, llama-cpp-python) on untrusted files; run these checks in an
  isolated environment (no network, no credentials, least privilege; see "Running in isolation (Docker)", which
  also says how to build the image with these extras). Run files on the same folders first and check its
  findings. Use the latest llama-cpp-python, which includes fixes to its GGUF loading (the extras require 0.3.37 or
  later).
- Bundled code (`*.py`) is not run; differences and references such as `auto_map` become findings.
- Reports do not include the text of chat templates or bundled code (only hashes, line counts and counts). quant cross
  and behavior reports include the text the models generated for the bundled prompts, and lens, trigger and actprobe
  reports include words and sequences decoded from token IDs. Text generated by a model under inspection can say
  anything; treat it as data.
- The tutorial's `fetch.py` fetches only allowlisted files from a pinned commit, and sends only the URL and a fixed
  User-Agent.

Report vulnerabilities privately through GitHub's private vulnerability reporting (the repository's Security tab → "Report a vulnerability"); see `SECURITY.md`. Report false positives and missed detections through the repository's Issues.

For anything else (adopting Assay, using it at work, other inquiries), use the contact form on the QueryEye website: <https://queryeye.jp/en/contact.html>. We do not publish an email address.

## License and origins

Copyright 2026 QueryEye Inc. Apache License 2.0 (`LICENSE`). Parts derived from third-party code, and the licenses of the dependencies, are described in `NOTICE`.

The ideas behind this tool owe to the following prior research and practice (those relevant to this version). Unless
noted otherwise in the row, these are conceptual references and no code was taken from them. The gguf-py, exllamav3
and NVFP4 rows are not conceptual references only: they name parts derived from, or written to match, those projects
(details in `NOTICE`). The same holds for the mergekit row, which names a part written to match mergekit.

| Source | Where it applies in this version |
|---|---|
| The safetensors (Hugging Face) format and the practice of distributing per-tensor hashes. Related research: Casey et al., *An Empirical Study of Safetensors' Usage Trends and Developers' Perceptions*, arXiv:2501.02170 (2025) | `kbi/core/io_safetensors.py` (the format is read with Assay's own numpy code; the safetensors package is used only in unit tests, to compare with the official implementation), `kbi/core/safetensors_layout.py` (the structure check; implemented independently with the standard library only, referring to the validation rules of the official implementation: rejecting gaps, overlaps and trailing bytes, the header limit of 100,000,000 bytes, and the bit widths of dtypes), `kbi/checks/shape.py` |
| Hu et al., *LoRA*, arXiv:2106.09685 (ICLR 2022). Ilharco et al., *Editing Models with Task Arithmetic*, arXiv:2212.04089 (ICLR 2023). Shah et al., *ModelDiff*, arXiv:2211.12491 (ICML 2023) | `kbi/core/svd.py` (spectral statistics of ΔW) |
| Zhong & Raghunathan, *Watch the Weights: Unsupervised monitoring and control of fine-tuned LLMs*, arXiv:2508.00161 (ICLR 2026) | The spectral statistics in `kbi/core/svd.py` (the idea of focusing on the top singular vectors of weight differences) |
| Orekondy, Schiele, Fritz, *Knockoff Nets*, arXiv:1812.02766 (CVPR 2019). Shah et al., *ModelDiff*, arXiv:2211.12491 (ICML 2023). Zhong & Raghunathan, arXiv:2508.00161 (ICLR 2026). Comparing two models by their next-token distributions (KL) on a fixed set of prompts is a methodological practice shared across work on model comparison, distillation and extraction, not attributable to a single paper | `kbi/checks/behavior.py` and `kbi/core/distcompare.py` (next-token distributions, KL and top-1 agreement on fixed prompts). The bundled prompt sets are our own design |
| Egashira, Vero, Staab, He, Vechev, *Exploiting LLM Quantization*, arXiv:2405.18137 (2024). Egashira, Staab, Vero, He, Vechev, *Mind the Gap: A Practical Attack on GGUF Quantization*, arXiv:2505.23786 (ICML 2025). *AGENTQ: Quantization-Conditioned Backdoor Attacks on LLM Agents*, arXiv:2609.14060 | The motivation for `kbi/checks/quantcross.py` (comparing the behaviour of a full-precision version and its quantized version), and the statement that full-precision weights crafted to change behaviour only after quantization pass `assay quant static` |
| Two quantizers, NVIDIA Model Optimizer (modelopt, Apache-2.0, https://github.com/NVIDIA/Model-Optimizer) and compressed-tensors (Apache-2.0, https://github.com/vllm-project/compressed-tensors), whose source code we read. NVIDIA, *Introducing NVFP4 for Efficient and Accurate Low-Precision Inference* (technical blog, 2025-06-24). OCP Microscaling Formats (MX) Specification v1.0 | `kbi/checks/quantformats/nvfp4.py` (the E2M1 values and rounding, the two storage styles, and the re-quantization rules: how the global and block scales are chosen, the value of an all-zero block, the limits of the block scales, the handling of -0, and codes made by division or by the reciprocal) and the reference quantizer of the tests in `tests/_nvfp4_synth.py`. The rules were written to match the behaviour of the two quantizers, from reading their source code together with the blog and the specification, and were checked against, and corrected with, the bytes of published NVFP4 files. The source read was compressed-tensors at commit a09d5e8 (2026-12-01) and Model Optimizer at commit 8667e5d (2026-12-04); that fused projections share one global scale was found in the bytes of published files and is described in the documentation of llm-compressor (https://github.com/vllm-project/llm-compressor) at commit 258560b (2026-12-01). No code was copied; none of these projects is a dependency or is called. See `NOTICE` |
| Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, arXiv:2406.11717 (2024). In practice: Maxime Labonne, *Uncensor any LLM with abliteration* (2024), FailSpy `abliterator` (2024) | `kbi/core/direction.py` (the basis for treating abliteration as "removal of a single-direction component" and checking it from the weights) |
| Zou et al., *Representation Engineering*, arXiv:2310.01405 (2023). Turner et al., activation steering, arXiv:2308.10248 (2023). Arditi et al., arXiv:2406.11717 (2024) | `kbi/checks/lens.py` and `kbi/checks/lens_derived.py` (adding a direction to the residual stream and reading the change of the output) |
| Shen et al., *BAIT* (IEEE S&P 2025) | The target inversion in `kbi/checks/trigger.py` (forcing the first word of the answer and following the continuation). Implemented from the description in the paper; BAIT's code was not read. Taking the difference from the base is our addition |
| Ebrahimi et al., *HotFlip*, arXiv:1712.06751 (ACL 2018). Zou et al., GCG, arXiv:2307.15043 (2023) | The input search in `kbi/checks/trigger.py` (narrowing candidate tokens with the gradient on the embeddings). Their code was not read |
| Zhong & Raghunathan, arXiv:2508.00161 (ICLR 2026). Anthropic, *Simple probes can catch sleeper agents* (2024) | `kbi/checks/actprobe.py` (watching the activations along the main directions of the weight difference, and the difference of internal states). Implemented from the descriptions; the code published with the paper was not read |
| mergekit (Arcee AI, LGPL-3.0, https://github.com/arcee-ai/mergekit) | `kbi/checks/mergecheck.py` (the formulas and defaults of the merge methods are written to match mergekit, from reading its public source as of 2026-11-26). No code was copied; mergekit is not a dependency and is not called. See `NOTICE` |
| Ilharco et al., *Task Arithmetic*, arXiv:2212.04089 (ICLR 2023). Yadav et al., *TIES-Merging*, arXiv:2306.01708 (NeurIPS 2023). Yu et al., DARE, arXiv:2311.03099 (ICML 2024). Shoemake, *Animating Rotation with Quaternion Curves* (SIGGRAPH 1985) | `kbi/checks/mergecheck.py` (the definitions of the merge methods it checks) |
| Meng et al., ROME, arXiv:2202.05262 (NeurIPS 2022). Meng et al., MEMIT, arXiv:2210.07229 (ICLR 2023). Li et al., BadEdit, arXiv:2403.13355 (ICLR 2024) | The fit residual in `kbi/checks/shape.py` and `kbi/core/direction.py` (the idea of separating a low-rank edit layered on top of the declared modification) |
| The conventions of `chat_template` and `tokenizer_config.json` in Hugging Face Transformers. ModelScan (Protect AI, Apache-2.0), picklescan (MIT) | `kbi/checks/files.py` (picklescan is called as a required dependency, ModelScan as an optional one) |
| gguf-py / llama.cpp (MIT) | `kbi/core/gguf_layout.py` (the table `GGML_TYPES` of elements and bytes per block for each ggml type; the values are the same as `GGML_QUANT_SIZES` in gguf-py, and a unit test checks that they agree. The header reader was written from the description of the GGUF format; see `NOTICE` for details). `kbi/core/io_gguf.py` only calls the package of the optional dependency gguf (gguf-py) to read files, and `kbi/checks/quantformats/gguf_codebook.py` only calls it to dequantize the IQ types; its code is not included. The test data `tests/data/iq_blocks.npz` holds blocks made with the quantizer of llama.cpp (ggml) from synthetic weights (see `NOTICE`) |
| exllamav3 (Turboderp, MIT, https://github.com/turboderp-org/exllamav3) | `kbi/checks/quantformats/exl3.py` (the EXL3 decoding and the matching rules for the tied output layer, expert bundles and fused q / k / v follow, or are written to match, the exllamav3 source at tag v1.6.4, commit da68d57) and the reference decoder of the tests in `tests/_exl3_synth.py`. exllamav3 is not a dependency and is not called; see `NOTICE` for the parts and the files of exllamav3 concerned |
| Malspark, *Malicious GGUF models on Hugging Face* (2026-11, https://malspark.com/blog/malicious-gguf-models-hugging-face/). gguf-radar (Root0ne, MIT, https://github.com/Root0ne/gguf-radar) | The motivation for `kbi/core/gguf_layout.py` (the GGUF structure check) and `kbi/checks/template_markers.py` (chat template markers), and the idea of what to check (trailing bytes, non-zero padding, template rewrites). Conceptual reference only; gguf-radar's code was not read or included (implemented independently) |
| Kestrom / kestrom-verify (CAPH TECH Inc., https://github.com/CAPHTECH/kestrom) | Report determinism (the same bytes for the same input) and the idea of "declaring the changes and checking whether they stay within the declaration" (`kbi/core/declare.py`). No Kestrom code is included, and it was not used as a reference for the implementation |

Parts of our own design: the sign-independent direction alignment check (combining, as acceptance metrics, the direction
of action q = u1ᵀ·W_base·v1, the coefficient λ = −σ1/q, the fit residual, the ratio to the bf16 re-rounding floor and the
residual spectral ratio), the declaration file format and its decision rules (content and structural rules, coverage,
vacuous rules, the detection floor), the classification of findings in the files check, the inspection that matches
GGUF templates and structure against the base (counting only the added markers, and cross-checking the GGUF files within
a folder), and the quantization check against steps expected from the full-precision values alone (the step ratio,
and the breakdown of elements over half a step into explained and unexplained ones). The candidate FP8 re-quantization
rules (two ways of choosing the scale, two ways of making the codes in float32, and one rule computed in bfloat16) are
our own candidates, chosen by trying to reproduce the bytes of published FP8 files; they were not taken from the source
of a quantizer.

## Unrelated projects with similar names

This repository (distribution name `queryeye-assay`) is **unrelated** to other projects with "assay" in their names, such
as `assay` and `assay-ai` on PyPI and `assay-core` on crates.io. `pip install assay` does not install this tool.
