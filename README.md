# Assay

**English** | [日本語](README.ja.md)

Assay is an inspection tool for accepting derived LLM weights (fine-tuned versions, and versions edited by abliteration
or similar methods). Before you accept a derivative, it checks **whether changes other than the ones the distributor
declared have slipped in**. It compares the base model (base) with the derivative (derived) and merges the reports of the
individual checks into one decision record (the merged report).

- The distribution name is `queryeye-assay` and the command is `assay` (the old name `kbi` is kept as the same entry point).
- The Python package name is `kbi`, and the report format names are `kbi.report/0.3` / `kbi.report_merge/0.4` (the
  names from development are kept).

## What this version does

| Command | What it looks at |
|---|---|
| `assay files BASE DERIV` | Ways to modify a model other than the weights: the tokenizer (counts and ID ranges of the vocabulary and added tokens), the chat template (hash after normalization, number of changed lines, number of added fixed strings), key-level differences in config files, bundled `*.py`, pickle and other serialization formats (opcodes are scanned **without loading**; picklescan results are merged in, and ModelScan is used if installed), safetensors `__metadata__`, safetensors structure (bytes after the last tensor, gaps and overlaps between tensors, header consistency; the weight data is not read), and which files are present. GGUF metadata can also be compared (requires `gguf`). GGUF structure (bytes after the last tensor, padding between tensors) and chat template markers are checked even without `gguf` |
| `assay files --no-base DERIV` | Inspection without a base: only the checks that need no base (pickle and bundled code scans, GGUF and safetensors structure, markers in the full chat template, and so on). Even with no findings the result is "undetermined" (exit code 3) |
| `assay shape BASE DERIV` | The shape of the weight differences: list of changed tensors (sha256), the singular value spectrum of each ΔW (rel_norm, top1_energy, rank99, and so on), a check against the form "removal of a single-direction component" (direction alignment, fit residual, ratio to the bf16 re-rounding floor, residual spectral ratio), and the check against the declaration file |
| `assay report R1.json R2.json ...` | Merges the reports of the individual checks into one decision record (JSON and Markdown). The overall result takes the most severe category, and checks that were not run are always listed |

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
  inspected. They only remain in the report as "files not inspected".
- **Even with no findings, what is listed under "not inspected or only partly inspected" was not checked.** In the files
  report, `results.coverage_gaps` (in the merged report, the section "Not inspected or only partly inspected") lists, by reason, files in formats whose contents are not inspected, files whose
  structure could not be determined, scans that were cut short, things not compared with the base, and so on. files
  does not read weight values.
- We recommend using Assay together with public scanners that scan individual files across many formats (ones that look
  at pickles, templates and configs). Assay focuses on comparison with the base, and for scanning a single file on its
  own those tools may cover more.
- **Not a guarantee of safety.** "No findings to investigate" only means that, within the checks that were run, there was
  no finding against the declared rules. It does not prove that there is no malicious change.
- **Pass or fail is decided by the declaration file.** Assay has no built-in thresholds. Without a declaration, the shape
  verdict is `not_judged` (cannot be judged). A loose declaration gives a loose result (Assay does not vouch for the
  declared values; only values that obviously constrain nothing are not counted, as "vacuous rules").
- **Some cases cannot be judged.** When there is no declaration, the declaration has zero content rules, some changed
  tensors are not covered by the declaration, or the run was partial, the verdict is `not_judged` / `partial` (exit
  code 3).
- **files does not look at the weights.** No findings from files does not mean the weights are the same. shape looks only
  at the weights. For safetensors, files reads only the header and the bytes outside the tensor ranges (the structure
  check), never the tensor values.
- **For quantization other than GGUF (FP8, NVFP4, EXL3, MLX and so on in safetensors form), the auxiliary files and the
  structure are checked, but the weight contents (whether the quantized version is consistent with the base) cannot be
  checked in this version.** shape compares tensors that have the same dtype and shape as the base, and this version
  does not match a quantized version against the base.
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
- **Out of scope for this version**: matching a quantized version against the base, comparing outputs or internal states
  when the models are actually run (such as the next-token distributions of the base and the derivative), searching for
  mechanisms that make a model act differently only on particular inputs, and checking against a declared merge
  (sources, method, weights) are not checked in this version. Even with no findings from files and shape, this does not
  tell you that there is no problem in these areas (**no findings is not a guarantee of safety**). The "checks not run"
  list in `assay report` contains only the checks of this version (files, shape) whose reports were not passed. Name the
  checks needed for an acceptance decision with `--require`.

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
| Format not inspected (`format_not_inspected`) | A file in a format whose contents Assay does not inspect (ONNX, Keras, TensorRT, ..., an archive other than zip, or a file with a pickle extension whose contents are another format); this is a statement of what was checked, not a finding. | Tampering inside this file would not be visible to this check; no effect if the file is not used. | There is no option to inspect these formats; remove the file from the distribution if it is not used and run again (the row disappears); otherwise check it with a tool that can inspect that format without loading it.<br>• `extension`: Identified by extension (.onnx, .h5, .keras, .pb, .engine, ...); removing an unused file removes the row.<br>• `known_nonpickle_weight_format`: Recognized as OpenVINO IR / CoreML weights (not a pickle); removing them removes the row if that format is not used.<br>• `pickle_extension_other_format`: Pickle extension but another format inside (a warning is also reported); ask the distributor why, and do not load it until then.<br>• `pickle_extension_unknown_format`: Pickle extension but readable neither as a pickle nor as a known format (a warning is also reported); do not load it until the format is known.<br>• `bundled_executable_or_archive`: An archive other than zip (7z, rar, tar, gzip, ...); Assay does not open these, so pickles or other files inside were not inspected (a bundled archive finding is also reported); removing an unused file removes the row, otherwise check it with a tool that can inspect it without extracting. |
| Structure undetermined (`structure_undetermined`) | The structure (header, tensor ranges, trailing bytes) of a GGUF / safetensors file or the GGUF metadata could not be determined; a warning finding is reported separately. | The trailing-bytes / gap checks or the metadata comparison were not completed for this file. | See the reason in the finding's detail; if the file is truncated or damaged, fetch it again, compare it with the hash published by the distributor and run again; if the cause is a tensor type unknown to Assay, the row cannot be removed in this version.<br>• `gguf_structure_undetermined`: GGUF structure undetermined (unknown type size, duplicate KV or tensor names, ...); see reason and unknown_types in the detail.<br>• `safetensors_structure_undetermined`: safetensors header or tensor ranges undetermined; ask the distributor if fetching again does not change it.<br>• `gguf_unreadable`: GGUF metadata unreadable (the path may be on the base side); if so, fetch the base again. |
| Scan cut off at a limit (`scan_truncated`) | A scan stopped at a limit or part of the data could not be interpreted; this is a statement of what was read (a finding is also reported for this file). | Anything in the unread part (pickle opcodes, non-zero bytes or executable markers in a gap) is not visible. | The pickle scan limit can be changed with --max-pickle-bytes; there is no option to change the limit for GGUF gaps and similar scans (first 64MiB and last 1MiB); in both cases look at the finding reported for the file first.<br>• `pickle_scan_incomplete`: Pickle scan incomplete; if the issues include `scan_truncated` (size limit), raising --max-pickle-bytes (default 1GiB per file or zip member) and running again may remove the row (more bytes and memory are used); `parse_error`, `trailing_unparsed_bytes` and `legacy_torch_incomplete` are not removed by the limit: check the file by hand without loading it.<br>• `byte_scan_limit`: GGUF gaps and files whose extension does not match their contents are scanned only in the first 64MiB and the last 1MiB of each region; there is no option to change this, so the row stays in this version; see scanned_bytes and the finding. |
| Not parsed because of size (`size_limit`) | A bundled Python file is larger than 5MiB, so no syntax tree was built and only the first 5MiB were scanned for URL / IP strings; this is a statement of what was read. | Risky imports and calls were not counted; nothing after the first 5MiB was scanned. | There is no option to change the limit, so the row stays in this version; check whether the file is used (referenced_by_auto_map in the detail) and read it by hand if it is. |
| Not parsed; text scan only (`code_not_parsed`) | A bundled Python file could not be parsed into a syntax tree (syntax error, not UTF-8, ...), so only URL / IP strings were scanned; this is a statement of what was read. | Risky imports and calls were not counted. | See the reason in the detail; a `syntax_error` may come from syntax newer than the Python running Assay, so running with a newer Python may remove the row; otherwise read the file by hand. |
| External scanner not run or failed (`external_scanner`) | An external scanner (picklescan, ModelScan) was not used, could not run, or some files were not passed to it; this is a statement of what was scanned; Assay's own pickle scan is done separately. | What that scanner would find relies on Assay's own scan only; no effect if the folder has no pickle-type, archive or not-inspected-format file (such items carry applies: false). | Depends on the cause (see by_source): installing the scanner or dropping --no-external removes some rows, others cannot be removed.<br>• `picklescan:not_installed`: picklescan is a required dependency; reinstall with `pip install .` and run again to remove the row.<br>• `modelscan:not_installed`: ModelScan is optional; install it with `pip install '.[scan]'` and run again to remove the row; Assay's own scan and picklescan ran without it.<br>• `disabled`: Turned off with --no-external; run again without it to remove the row.<br>• `scanner_error`: The scanner did not run at all (an API difference in the installed version, ...; the error type is in results.external_scanners); reinstall or change the version and run again.<br>• `file_error`: The scanner raised an error on this file ('*' = the whole run; a warning is also reported); there is no option to remove the row; check Assay's own result (results.pickle) and fetch the file again to rule out damage.<br>• `file_error_nonpickle`: Error on a file that is neither a pickle nor a container (by Assay's own check and its extension), lowered to notice; little effect, usually nothing to do (no option removes the row).<br>• `skipped_empty`: An empty file cannot hold a pickle and was not passed; no effect, nothing to do (removing the file removes the row). |
| Not compared with the base (`not_compared_with_base`) | Some things were not compared with the base; checks that need no base (structure, pickle and bundled code scans, template markers, ...) were done; this is a statement of what was compared. | Changes from the base (vocabulary, chat template, config values, ...) are not visible where nothing was compared. | Depends on the cause (see by_source): giving a base removes some rows, others stay because there is nothing to compare with.<br>• `no_base`: No base was given (--no-base); run again with a base whose authenticity you checked.<br>• `gguf_split_continuation`: Second or later split of a GGUF; metadata lives only in the first split (split.no = 0), so there is no effect if the first split was compared; the row stays (the structure was checked).<br>• `gguf_no_tokenizer_not_compared`: GGUF without a tokenizer (mmproj, adapter, ...); there is no tokenizer to compare with, so the row stays.<br>• `gguf_draft_model_config_not_compared`: A draft model was compared with the main model's base, so config values were not compared (tokenizer and template were); using the draft model's own base removes the row.<br>• `gguf_no_counterpart`: The base folder had neither a GGUF at the same path nor tokenizer files; give a base with a GGUF at the same path or with tokenizer files.<br>• `gguf_not_inspected`: The gguf package is missing, so tokenizer and metadata were not compared (structure and template were checked); install it with `pip install '.[gguf]'` and run again. |
| Weight values not compared (`weights_not_compared`) | The GGUF tensor data (quantized values) was not compared with the base weights (the files check never reads tensor values); this is a statement of what was compared. | Changes to the weights themselves are not visible to this check (metadata, structure and template were checked). | This version has no means to compare GGUF tensor data with the base, so the row stays; run with --hash-weights to record the sha256 of each GGUF and compare it with the hash published by the distributor; safetensors weights can be compared with the base by `assay shape`. |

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
| `gguf` | gguf | Comparing GGUF metadata (tokenizer, KV) with the base in `assay files`. Not needed for the structure checks, chat template markers, or GGUF inspection with `--no-base` |
| `torch` | torch | `assay shape --method torch` (computes the SVD on a GPU; the default `numpy` path needs no GPU) |
| `scan` | modelscan | An additional external scanner for files |
| `yaml` | PyYAML | YAML declaration files (JSON by default) |
| `test` | pytest, safetensors | Unit tests (`python -m pytest -q`) |

Example: `pip install '.[gguf,test]'`. If you use a feature without its optional dependency, Assay says in one line what
is needed and exits with code 2.

## Running in isolation (Docker)

Besides `pip install`, Assay can also be run inside a closed container. The repository contains a `Dockerfile` and
`scripts/assay-docker`, a bash script that starts the container with a closed configuration. **No image is distributed;
build it yourself from the repository.**

```sh
docker build -t assay-local .     # the network is used only here (base image, and numpy and picklescan from PyPI)
```

- The image is based on the official `python` slim image, pinned by tag and digest (how to update it is written in the
  `Dockerfile`). Only the required dependencies (numpy and picklescan) are installed, at the versions on PyPI at build
  time (`docker run --rm --entrypoint pip assay-local list` shows them). The optional dependencies are not installed, so
  GGUF metadata comparison with a base, `--method torch`, ModelScan and YAML declaration files are not available in the
  container (the GGUF structure checks and markers work without `gguf`, as described above).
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
`ASSAY_DOCKER_TMP_SIZE` (default `256m`), `ASSAY_DOCKER_IMAGE` (default `assay-local`) and `ASSAY_DOCKER` (the command,
default `docker`). `ASSAY_DOCKER_DRY_RUN=1` prints the command instead of running it. `scripts/assay-docker --help`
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
assay --lang en report files.json shape.json --require files shape -o all.json  # writes all.json and all.md
assay --lang en --help        # assay <subcommand> --help for each command's arguments
```

- `--lang ja|en` (default `ja`; before or after the subcommand): the language of the screen output, help and error
  messages, and of the human-readable text in the merged report (the Markdown, and the reasons, notes and explanations in
  its JSON; with `en` the JSON records `"lang": "en"`). The checks, finding levels, counts, exit codes, report format
  names and the files / shape reports are the same in both languages.
- The report itself (JSON) is the same bytes for the same input when run again on the same machine and environment (it
  contains no time, host name, absolute path or run time). On a different machine (a different CPU or numerical
  library), the last digits of numerical values in a shape report can differ; the verdict and the exit code do not
  depend on this. The environment, arguments and run time are written separately to `<report name>.runinfo.json`.
- Main arguments of `assay shape`: `--decl` (declaration file), `--method numpy|torch`, `--fit-components K`,
  `--only NAME ...` (partial run; the verdict is `partial`), `--vectors-out V.npz` (writes the singular vectors).
- Main arguments of `assay files`: `--manifest` / `--no-manifest` (the fetch manifest `FETCH_MANIFEST.json`; files not
  in it are treated as local additions, excluded from the comparison, and their presence is a warning), `--hash-weights`,
  `--no-external` (do not use external scanners; the merged report shows a note).
- From Python, call `kbi.checks.files.run_files`, `kbi.checks.shape.run_shape` and `kbi.reporting` (the reports are the
  same bytes as from the CLI).

> **When you use `assay report` for an acceptance decision, always name the required checks with `--require`.**
> Without it, an overall "no findings to investigate" covers only the checks that were run.

### Memory use (`assay files`)

- The memory needed is set mostly by the size of the largest content scanned as a pickle (one pickle such as `data.pkl`
  inside a zip or one `.npy` entry, or one `.npy` file). It does not depend on the size of the weights: for the weight
  data in torch zip-format files (`data/<number>`) and for non-pickle entries only the start is looked at and the rest
  is read through, and pickle files that are not zips are read from the start in order.
- In an example measured on public legitimate models, peak memory was around 50MB even for a folder containing weight
  entries of nearly 1GB. When a pickle entry itself is large, its size (up to the limit) is added, and if it contains
  large strings or byte strings, the memory needed can be two to three times that.
- Lowering `--max-pickle-bytes` (default 1GiB; per entry for zips) lowers this part. In exchange, the part beyond the
  limit is not scanned, and the file is listed under "not inspected or only partly inspected" as `scan_truncated` (the
  finding `pickle_scan_incomplete` is also reported).

### Exit codes

| Code | Meaning | Relation to the report of each check |
|---|---|---|
| 0 | Completed, no findings to investigate | verdict `pass` / `consistent_with_self_measurement`. For files, zero danger and zero warning (notice and info are not counted) |
| 1 | Findings to investigate | verdict `fail`. For files, at least one danger or warning |
| 2 | Usage or environment error | Wrong arguments, missing input, missing optional dependency, wrong types in the declaration file. No report is written |
| 3 | Undetermined | verdict `not_judged` (no declaration, zero content rules, insufficient coverage) / `partial` (partial run). For files, inspection without a base (`--no-base`) with zero danger and zero warning |
| 4 | Unexpected failure during a check | Exception (one line on standard error; set the environment variable `KBI_TRACEBACK=1` for details) |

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
  Otherwise the exit code is 2.
- `provenance`: `independent` (based on the distributor's publication or a third party's description; `provenance_source`
  with a URL or the sha256 of a document is required) / `self_measured` (made from measurements of the inspected model
  itself).
- In this version, the only declaration sections that are checked are the shape sections (`keyset`, `changed`,
  `per_tensor`, `per_component`, `cross_layer`). Sections with other names are rejected as unknown keys (so that a
  misspelling does not silently skip a check; exit code 2).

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
- In the public legitimate safetensors files (not including the reported ones), trailing bytes, gaps, overlaps,
  out-of-range data and size mismatches did not appear within what we checked. Structural findings that can appear in
  legitimate distributions are warning `safetensors_structure_undetermined` for files whose header length cannot be
  read, and notice `safetensors_header_alignment_padding` for long whitespace padding that places the start of the data
  area on a boundary such as 64KiB.
- In the public legitimate GGUF files (not including the reported ones), among those whose structure could be
  determined, trailing bytes and non-zero bytes in gaps did not appear within what we checked. A structural finding that
  can appear in legitimate distributions is warning `gguf_structure_undetermined` when a custom quantization format makes
  a tensor type unknown.
- If you pass the second or a later part of a split GGUF on its own, only notice `gguf_split_continuation` (saying that
  metadata is compared in the first part) and the structural findings are reported (the metadata was not compared, so
  the exit code is 3 even with no other findings).
- For GGUF files without a tokenizer (`general.type` is mmproj / adapter / imatrix, or there is no
  `tokenizer.ggml.tokens`), the tokenizer and template are not compared with the base, and notice
  `gguf_no_tokenizer_not_compared` is reported. For files that do not correspond to the config of the base language
  model, such as image projectors (clip), config values are not compared either. If nothing was compared with the base,
  the exit code is 3 even with no other findings. The structure checks and the markers in the full template are done as
  before.
- For GGUF files exported with MTP (extra layers for next-token prediction) included (qwen35, qwen35moe, qwen4exp,
  glm5-next), block_count is compared with the number of layers in the base + `{arch}.nextn_predict_layers` (only when
  that is at most the number of MTP layers in the base config; recorded in notice `gguf_block_count_includes_mtp`). When a
  draft model (dflash, gemma4-assistant) is compared with the base of the main model, config values are not compared
  (notice `gguf_draft_model_config_not_compared`; the tokenizer and template are compared). The mapping was confirmed
  against the output of llama.cpp's conversion and the values in real public GGUF files; differences in the number of
  layers and so on for other architectures are reported as `gguf_config_differs_from_hf` (warning) as before. Whether
  it matches what was declared is for a person to check.
- When a GGUF-only distribution (it has GGUF files, and no safetensors or pickle-type weights) is compared with a base
  folder in Hugging Face format, and at least one GGUF had its metadata (vocabulary, template, config values) compared
  with the base, auxiliary files and weights that exist only in the base (`file_only_in_base`) and GGUF files that exist
  only in the derivative (`file_only_in_deriv`) are notice (`reason: "gguf_distribution"` in the detail). This is because
  GGUF holds the config, vocabulary and template inside the file, and these are compared as GGUF metadata. GGUF files
  only in the derivative are lowered only when their structure check is complete (no structural warning / danger and no
  `gguf_structure_undetermined`) and their metadata was compared, or they are of a kind that is legitimately not
  compared (the second or a later part of a split, a GGUF without a tokenizer). Other files only in the derivative (code,
  executables, archives, pickles, unknown formats, `.gitattributes`, and so on) and actual differences in template,
  vocabulary and config are handled as before. **The weight contents (whether the quantized values are consistent with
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
  tokens in the derivative. Vocabulary differences are still reported as `tokenizer_changed`. Missing preprocessor
  configs (`preprocessor_config.json` and so on) and files that exist only in the derivative are handled as before.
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
  format cannot be identified, `pickle_extension_unknown_format` as before. If the contents are safetensors / GGUF,
  their structure is also checked. ONNX graphs and Keras contents are not inspected (only identified and reported).
- `.bin` files of OpenVINO IR (where the `.xml` with the same name starts as IR) and CoreML (under `.mlmodelc/` or
  `.mlpackage/`) are notice `known_nonpickle_weight_format`. If they start as pickle, zip, an executable or an archive,
  they go to the usual checks as before. Their contents are not inspected, so they are listed under "not inspected".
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
  what was read up to that point). Otherwise, `pickle_extension_unknown_format` as before. Archives other than zip, such
  as 7z, rar, tar and gzip, are not opened and are listed under "not inspected" (`format_not_inspected`).
- Templates are not rendered, so anything that only shows up when a template is rendered is not checked.

**How this differs from gguf-radar**: gguf-radar (MIT, https://github.com/Root0ne/gguf-radar ), published by the author
of the Malspark report, is a tool that scans a single file on its own to find dangerous templates and trailing bytes, and
can also rebuild a cleaned GGUF without changing the weights. Assay is an acceptance inspection tool that compares against
the base and looks at differences in templates and metadata and, for safetensors, in the weights. Their purposes differ,
so we recommend using both.

## Tutorial

[`docs/tutorial.md`](docs/tutorial.md): using a small public model (HuggingFaceTB/SmolLM2-135M-Instruct, Apache-2.0) as
the base, you make two harmless derivatives without any training and run files, shape and report in a few minutes on CPU
only. `bash examples/tutorial/run_all.sh` runs everything. There is also a section that tries trailing bytes and chat
template markers on synthetic GGUF files (requires `gguf`).

## Safety policy

- **Untrusted files are never deserialized.** Pickles are only read as opcodes with `pickletools` and never unpickled
  (`pickle.load` and `torch.load` are not used). For `.npy` (including those inside `.npz`), only the header is parsed
  with `ast.literal_eval`; the arrays are not loaded. safetensors headers are parsed by Assay's own code, and only the
  byte ranges of the tensors that are needed are read. The safetensors structure check reads only the header and the
  bytes outside the tensor ranges (gaps and trailing bytes). The GGUF metadata (KV) and structure checks parse the header
  with Assay's own code and read only the trailing bytes and the padding between tensors (the weight data is not read;
  metadata can be compared even for files with tensor types the gguf package does not know).
- Chat templates are not rendered (not executed with jinja2). Markers are counted with string matching and light lexical
  scanning.
- The model under inspection is never run (the checks in this version only read files and weights; `trust_remote_code`
  is not used).
- Bundled code (`*.py`) is not run; differences and references such as `auto_map` become findings.
- Reports do not include the text of chat templates or bundled code (only hashes, line counts and counts).
- The tutorial's `fetch.py` fetches only allowlisted files from a pinned commit, and sends only the URL and a fixed
  User-Agent.

Report vulnerabilities privately through GitHub's private vulnerability reporting (the repository's Security tab → "Report a vulnerability"); see `SECURITY.md`. Report false positives and missed detections through the repository's Issues.

For anything else (adopting Assay, using it at work, other inquiries), use the contact form on the QueryEye website: <https://queryeye.jp/en/contact.html>. We do not publish an email address.

## License and origins

Copyright 2026 QueryEye Inc. Apache License 2.0 (`LICENSE`). Parts derived from third-party code, and the licenses of the dependencies, are described in `NOTICE`.

The ideas behind this tool owe to the following prior research and practice (those relevant to this version). Unless
noted otherwise, these are conceptual references and no code was taken from them.

| Source | Where it applies in this version |
|---|---|
| The safetensors (Hugging Face) format and the practice of distributing per-tensor hashes. Related research: Casey et al., *An Empirical Study of Safetensors' Usage Trends and Developers' Perceptions*, arXiv:2501.02170 (2025) | `kbi/core/io_safetensors.py` (the format is read with Assay's own numpy code; the safetensors package is used only in unit tests, to compare with the official implementation), `kbi/core/safetensors_layout.py` (the structure check; implemented independently with the standard library only, referring to the validation rules of the official implementation: rejecting gaps, overlaps and trailing bytes, the header limit of 100,000,000 bytes, and the bit widths of dtypes), `kbi/checks/shape.py` |
| Hu et al., *LoRA*, arXiv:2106.09685 (ICLR 2022). Ilharco et al., *Editing Models with Task Arithmetic*, arXiv:2212.04089 (ICLR 2023). Shah et al., *ModelDiff*, arXiv:2211.12491 (ICML 2023) | `kbi/core/svd.py` (spectral statistics of ΔW) |
| Zhong & Raghunathan, *Watch the Weights: Unsupervised monitoring and control of fine-tuned LLMs*, arXiv:2508.00161 (ICLR 2026) | The spectral statistics in `kbi/core/svd.py` (the idea of focusing on the top singular vectors of weight differences) |
| Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, arXiv:2406.11717 (2024). In practice: Maxime Labonne, *Uncensor any LLM with abliteration* (2024), FailSpy `abliterator` (2024) | `kbi/core/direction.py` (the basis for treating abliteration as "removal of a single-direction component" and checking it from the weights) |
| Meng et al., ROME, arXiv:2202.05262 (NeurIPS 2022). Meng et al., MEMIT, arXiv:2210.07229 (ICLR 2023). Li et al., BadEdit, arXiv:2403.13355 (ICLR 2024) | The fit residual in `kbi/checks/shape.py` and `kbi/core/direction.py` (the idea of separating a low-rank edit layered on top of the declared modification) |
| The conventions of `chat_template` and `tokenizer_config.json` in Hugging Face Transformers. ModelScan (Protect AI, Apache-2.0), picklescan (MIT) | `kbi/checks/files.py` (picklescan is called as a required dependency, ModelScan as an optional one) |
| gguf-py / llama.cpp (MIT) | `kbi/core/gguf_layout.py` (the table `GGML_TYPES` of elements and bytes per block for each ggml type; the values are the same as `GGML_QUANT_SIZES` in gguf-py, and a unit test checks that they agree. The header reader was written from the description of the GGUF format; see `NOTICE` for details). `kbi/core/io_gguf.py` only calls the package of the optional dependency gguf (gguf-py) to read files; its code is not included |
| Malspark, *Malicious GGUF models on Hugging Face* (2026-11, https://malspark.com/blog/malicious-gguf-models-hugging-face/). gguf-radar (Root0ne, MIT, https://github.com/Root0ne/gguf-radar) | The motivation for `kbi/core/gguf_layout.py` (the GGUF structure check) and `kbi/checks/template_markers.py` (chat template markers), and the idea of what to check (trailing bytes, non-zero padding, template rewrites). Conceptual reference only; gguf-radar's code was not read or included (implemented independently) |
| Kestrom / kestrom-verify (CAPH TECH Inc., https://github.com/CAPHTECH/kestrom) | Report determinism (the same bytes for the same input) and the idea of "declaring the changes and checking whether they stay within the declaration" (`kbi/core/declare.py`). No Kestrom code is included, and it was not used as a reference for the implementation |

Parts of our own design: the sign-independent direction alignment check (combining, as acceptance metrics, the direction
of action q = u1ᵀ·W_base·v1, the coefficient λ = −σ1/q, the fit residual, the ratio to the bf16 re-rounding floor and the
residual spectral ratio), the declaration file format and its decision rules (content and structural rules, coverage,
vacuous rules, the detection floor), the classification of findings in the files check, and the inspection that matches
GGUF templates and structure against the base (counting only the added markers, and cross-checking the GGUF files within
a folder).

## Unrelated projects with similar names

This repository (distribution name `queryeye-assay`) is **unrelated** to other projects with "assay" in their names, such
as `assay` and `assay-ai` on PyPI and `assay-core` on crates.io. `pip install assay` does not install this tool.
