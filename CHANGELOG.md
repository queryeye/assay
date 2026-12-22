# Changelog

This file is in English only.

## 0.2.5 (2026-12-22)

### Added

- `assay quant static`, GGUF: the IQ types (IQ4_XS, IQ3_S, IQ4_NL, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S and IQ1_M) are
  now compared. Before, their rows were `unsupported` ("dequantization or step definition not available") and nothing
  was measured. They store weights as indices into a fixed non-uniform grid or a grid of 4- or 8-element vectors, so
  no uniform step per element exists: they get their own kind `codebook`, measured from the dequantized values only,
  in the same way as EXL3. Each row gives the tensor relative error (the same definition as for the other types), the
  relative error per storage block (`stats.storage_block_rel_error`, record only) and a spectral ratio: the largest
  singular value of the error divided by that of the same error with pseudo-random sign flips (`params.codebook.spectral`).
  It is about 1 for errors like independent noise and grows when a low-rank component stands out, but it is not 1 for
  every unchanged tensor: where the weights have a strong low-rank component, the quantization error has one too, the
  more so the fewer the bits per weight (without any change, 1.00 to 1.13 for IQ4_XS and up to 1.87 for IQ3_S on a few tensors of
  released files, up to 3.17 for IQ1_S on synthetic weights; `params.codebook.spectral.baseline`). Compare it
  between tensors of the same type and the same kind of layer. Deviations in steps, step ratios, clipped counts and
  byte comparison with a re-quantization are not defined for these types (`stats.not_applicable`; `requant.attempted`
  is false with the reason). These types have **no pass criterion** in this version: declared `max_tensor_rel_error`
  and `spectral_ratio_max` (one number, applied both to the ratio of the other types and to this one) are applied to
  them and fail when exceeded, but the types stay uncovered, so the verdict of an input with IQ tensors is at most
  `not_judged`; rules on steps and blocks do not apply to them and, when no other tensor has steps, fail as not
  evaluable with the reason. Quantized-side IQ tensors that were not compared (unsupported, shape mismatch, or not
  matched) also keep their type uncovered when `allow_unsupported` / `allow_unmatched` is true
  (`results.codebook.compared`). The dequantization is that of the installed `gguf` package; it agreed bit for bit
  with the C dequantization of llama.cpp on blocks made by its quantizer, on random bytes and on blocks of released
  files. With a `gguf` that cannot dequantize a type, its tensors stay `unsupported` as before.
  New report items, present only when IQ tensors are in the input: rows of kind `codebook` (with `quant_type`,
  `scheme.format` `gguf_iq_codebook`, `stats.storage_block_rel_error`, and `spectral.ratio_noise_bound` /
  `sigma_sign_flipped_top`), `results.codebook` (with `compared` when some IQ tensors were not compared),
  `params.codebook`, `params.expected_step.codebook`, the `codebook` record in the result of the rule
  `spectral_ratio_max`, `summary.spectral.by_metric` and `summary.spectral.top_ratio[].metric` (which definition of
  the ratio applies), one or two lines in `verdict_notes` and two lines in `notes`. These rows are also counted in
  `summary.requant.no_guarantee` and `summary.blocks` (as tensors without blocks) and in `summary.spectral`. Reports of
  inputs without IQ tensors do not change.

### Changed

- Reports carry `kbi_version` `0.2.5`.

## 0.2.4 (2026-12-21)

### Added

- `assay quant static`, safetensors to GGUF: a GGUF whose architecture is `muse-glimmer` (text model) can now be compared
  with its full-precision safetensors folder. Before, nothing was matched ("unknown architecture or block_count") when the
  installed `gguf` package did not know the name, and the converter's own rules were not applied in any case. Assay now
  carries a small table of conversion rules per architecture name (only `muse-glimmer` in this version), written to match
  the GGUF converter of llama.cpp (`conversion/muse_glimmer.py`, `MuseGlimmerModel`): `language_model.` is removed from
  the names before they are looked up; the vision tensors, which the converter writes to a separate mmproj file, are not
  matched and not counted as unmatched (`mapping.arch_rules.mmproj_excluded`); attn_q / attn_k are expected in the
  reordered arrangement (the choice from the data is recorded as before, with `expected` `permuted`); the per-layer norms
  whose names end in `layernorm.weight` are compared after adding 1.0 in the converter's arithmetic (float32, or float16
  for an F16 tensor), as a fixed rule and not a choice from the data (the row's `transform` has `op` `norm_shift`,
  counted in `results.summary.norm_shift`); and `attn_q_norm` / `attn_k_norm`, which the converter synthesizes without a
  full-precision counterpart, are compared with the values of the rule (every element `qk_scale_factor` of
  `config.json`, and every element 1.0) under the names `synthesized:<GGUF name>` (`results.summary.synthesized`). A
  wrong value counts like any other difference of an unquantized tensor, and a missing one as an unmatched name; when
  the value cannot be read from `config.json`, only that every element is equal is checked and the row is unsupported,
  not a pass (with `allow_unsupported = true` it stays uncovered, and `verdict_notes` says so); when `head_dim` cannot
  be read either, the length is taken from the GGUF's `key_length`, so the length of `attn_k_norm` is then not checked
  against the full-precision side. With several full-precision sources, a source without a readable value leaves
  these tensors not compared between the sources, which fails the default rule `allow_inconsistent_sources = false`.
  Names that do not fit the rule are not matched and are listed with the reason in `mapping.arch_rules.not_mapped`. When
  the installed `gguf` knows the architecture, its tensor name map is used as well and only names on which both tables
  agree are matched (`mapping.map_source`, `mapping.arch_rules.name_table_check`), so the result does not depend on the
  `gguf` version. New report items, present only for such an architecture: `results.mapping.arch_rules`,
  `results.summary.norm_shift` (`n_identical` counts the `n_unquantized` rows compared as unquantized values; the
  field `counting` says so), `results.summary.synthesized` (what `n_other` counts is in its `rule`),
  `results.rows[].mapping` and `results.rows[].synthesized_check` for the synthesized tensors, the coverage unit
  `synthesized tensors (value not read)` and one line in `verdict_notes` when such a value could not be read, and one
  line in `notes`. Reports for other
  architectures and for GGUF-to-GGUF comparisons do not change.

### Changed

- Reports carry `kbi_version` `0.2.4`.

## 0.2.3 (2026-12-21)

### Fixed

- `assay quant static`, GGUF on the quantized side: a file that writes its tensors with extra dimensions of length 1
  (every tensor with four dimensions, so a `[4096, 4096]` weight is stored as `[1, 1, 4096, 4096]` and a `[4096]` norm
  as `[1, 1, 1, 4096]`) had every tensor reported as a shape mismatch, and nothing was compared. A tensor whose stored
  shape has extra dimensions of length 1 compared with the full-precision shape (the full-precision shape is the stored
  shape with some dimensions of length 1 deleted, the others in the same order) is now compared in the full-precision
  shape, GGUF to GGUF and safetensors to GGUF alike: dimensions of length 1 do not change the order of the elements,
  and GGUF dequantization and quantization blocks follow that order, so the values, scales, re-quantization, spectral
  ratio and the attn_q / attn_k reordering choice are measured exactly as for the same file written without those
  dimensions (the reordering candidate is now also found for such attn_q / attn_k). Any other difference in shape is
  still a shape mismatch: extra dimensions of length 1 on the full-precision side instead, the same elements in another
  arrangement, and for a block-quantized type a different innermost dimension. When such tensors are present, the
  report has three new items: the row keeps the stored shape in `length1_dims_ignored.quant_shape`,
  `results.summary.length1_dims_ignored` gives the count, the first 50 names, the count by stored number of dimensions
  and the rule, and one line in `notes` says so. Reports for inputs without such tensors do not change. When both
  sides store a tensor with the same extra dimensions of length 1, the shapes are equal and the tensor is compared as
  before, in the stored shape; its spectral ratio is then computed on a single row and is much less sensitive. Give a
  full-precision side in the ordinary shape.

### Changed

- `assay quant static`: with `--workers` above 1, the BLAS library used by numpy is limited to the number of cores
  divided by the number of workers (at least 1 thread) while the workers run, and restored afterwards. Each worker's
  BLAS used to start one thread per core, so the workers got in each other's way. On our 16-thread machine, 15 large
  tensors with `--workers 14` took 420 s instead of 550 s. The report does not change. Nothing is done when
  `OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` or `BLIS_NUM_THREADS` is set, or
  when no OpenBLAS, MKL or BLIS is found (Linux, or any system where `threadpoolctl` is installed).
- Reports carry `kbi_version` `0.2.3`.

## 0.2.2 (2026-12-18)

### Fixed

- `assay quant static`: the memory guard no longer divides its budget by the number of workers. With `--workers N`
  the budget used to be 80% of the available memory divided by N, so large tensors that would have fitted were
  skipped only because several workers were running. The workers now share one budget: each tensor reserves its
  estimate before it is read, and a tensor that does not fit beside the ones in progress waits for them to finish.
  A tensor is skipped only when its estimate exceeds 80% of the memory available with no other tensor in progress,
  so which tensors are skipped no longer depends on `--workers`. The record of a skipped tensor
  (`results.skipped_memory`, `params.memory_guard`) no longer has the `workers` key. `--workers 1` behaves as before.
  The memory guard of `assay shape` is unchanged.

### Added

- `assay quant static`, FP8: one more scale rule among the re-quantization candidates, `amax_div_fmax_pow2ceil`
  (scale = the smallest power of two that is not below amax / format max), with both code constructions (`:div`,
  `:mul_recip`). It is tried last, after the five existing candidates, so tensors that were already reproduced keep
  their `reproduced_by`. The rule was chosen because it reproduces the bytes of a published FP8 file; it is not taken
  from a quantizer's source, and the report says so. With a power-of-two scale the two code constructions give the
  same value, so a tensor reproduced by this rule is counted as `either` in `reproduced_by_code_op`. The case
  amax = 0 (scale 0) is this tool's choice, with no evidence.

### Changed

- `assay quant static` reports of inputs with FP8 rows differ in bytes from 0.2.1: `params.fp8` (`requant_rules`
  has seven entries, `requant_order`, `code_rule`) and each FP8 row's `requant.rules` (two more keys) and
  `requant.code_rule`. Counts and verdicts change only for tensors that the new rule reproduces. In a run where the
  memory guard skips tensors, the sentence of its rule (`params.memory_guard`, the reason in each skipped row) is
  reworded. Other reports are the same as 0.2.1 except for `kbi_version`.
- Reports carry `kbi_version` `0.2.2`.

## 0.2.1 (2026-12-15)

### Fixed

- `assay shape` and `assay quant static` no longer stop when a safetensors file has a tensor whose dtype this
  version does not know. Such a tensor is hashed and counted as identical or changed by the sha256 of its bytes, its
  values are not read, and the report says so with a reason (`inputs.*.unknown_dtype`, and in the row). In shape it
  is a changed tensor that was not analyzed (status `skipped_dtype_or_shape`, fail side with a declaration); in quant
  static it is `unsupported` unless both sides have the same dtype and the same bytes. The check "byte range = number
  of elements x element size" cannot be made for an unknown dtype, and the report records that.
- `F8_E8M0` (one byte per element) is a known dtype. Its codes are kept as codes; they are not converted to values.
  A folder containing it is no longer reported by `assay files` as having unreadable safetensors metadata.
- `assay quant static`: when the tensor on the full-precision side is itself quantized (FP8 codes with a scale
  tensor) and the quantized side is in another form, the row is now `unsupported` with a reason
  (`full_side_quantized`) instead of numbers measured against the stored codes, which had no meaning. NVFP4 and EXL3
  inputs keep their own handling.

### Added

- `assay shape` has a memory guard, on by default, in the same way as `assay quant static`: before reading a changed
  tensor it estimates the memory the analysis needs, and a tensor that does not fit 80% of the memory available at
  that moment is skipped without reading it (status `skipped_memory`, `results.skipped_memory`, listed on the
  screen). Skipped tensors still count as changed, fail the rule `changed.unanalyzed` when there is a declaration,
  and keep the run from being a pass. `--no-memory-guard` turns it off and `--max-tensor-elements N` replaces it
  (status `skipped_too_large`). When nothing is skipped the rows and the verdict are the same as without the guard.
- `assay shape` prints the sha256 counts on one line as soon as the hashing ends, and its progress lines now say what
  is counted (`analyzing tensors that differ 2/95999`: the denominator is the number of changed tensors).
- `assay shape` writes its progress to `<-o path>.partial.jsonl`. The counts and the names of the changed tensors
  are written first, before any analysis, so they remain if the process is killed later. A run stopped with SIGTERM
  or Ctrl-C, or failing during the analysis, writes `<-o path>.partial.json` (`"status": "incomplete"`,
  `"verdict": null`) and exits with code 4.
- Reports state what they cannot show. `assay files` reports have `results.claim_limits` (`"weights_compared": false`
  and fixed sentences such as: this report cannot show that the weights are the same as the base), and the screen
  summary says in one line that weight values were not compared (not with `-q`). `assay shape` reports have
  `results.claim_limits` (the counts cover every tensor by sha256; how many changed tensors had their values
  analyzed; behavior was not checked).
- The merged report (`assay report`) has a separate item "Weight comparison" at its head
  (`results.weights_comparison`: `not_compared`, `file_sha256_only` or `compared`, with the numbers of each shape or
  quant static report), and "Rules for summarizing this record" (`results.summary_rules`) in the JSON and the
  Markdown.
- `AGENTS.md` and `docs/for-llm-agents.md` (English and Japanese): for LLM agents that run Assay or summarize its
  reports. What each command checks and does not check, which evidence a conclusion needs, rules for running and
  for summarizing, and a template for a summary.

### Changed

- Every `assay files` and `assay shape` report has the new `results.claim_limits` field and one more line in
  `notes`, and every merged report has `results.weights_comparison`, `results.summary_rules`, a `weights` field per
  check and the matching Markdown lines. Reports of the same input therefore differ in bytes from 0.2.0. Verdicts,
  findings, counts and exit codes are unchanged, except for the fixes above. `assay quant static` reports change
  only for inputs with an unknown dtype or a quantized full-precision side.
- The explanation of `changed.unanalyzed` in `docs/findings.md` covers the new statuses.
- Reports carry `kbi_version` `0.2.1`.

## 0.2.0 (2026-12-14)

### Added

- `assay quant static FULL QUANT`: compares a quantized version with the full-precision version it was made from,
  tensor by tensor, without running the model. Formats: GGUF (Q8_0, Q4_0, Q5_0, Q4_1, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K,
  Q6_K, and F32 / BF16 / F16 / F64 tensors as unquantized), FP8 (F8_E4M3 / F8_E5M2, and U8 / I8 with
  `quant_method` `fp8`), NVFP4 (two storage styles) and EXL3 (exllamav3) in safetensors.
- `assay quant cross FULL QUANT`: runs a full-precision version and its quantized version on the bundled prompts and
  compares their next-token distributions and greedy outputs. Backends: `gguf` (llama-cpp-python on the CPU, the
  default) and `hf` (transformers, safetensors folders).
- `assay behavior BASE DERIV`: runs a base and a derivative (both at full precision) on the bundled prompts and
  compares their next-token distributions and greedy outputs, and lists tokens whose probability rose consistently.
- `assay report` merges the reports of the new checks, and `--require` accepts them (`quantstatic`, `quantcross`,
  `behavior`).
- New optional dependencies (extras): `hf` (torch, transformers, jinja2, accelerate) and `run` (llama-cpp-python,
  jinja2, gguf). The `gguf` extra is also used for `.gguf` input to `assay quant static`, and the `torch` extra for
  `assay quant static --spectral-device`.
- `assay quant static` has a memory guard, on by default: before reading a tensor it estimates the memory needed from
  the number of elements, and a tensor that does not fit 80% of the memory available at that moment (divided by
  `--workers`) is skipped without reading it. Skipped tensors are not checked: they are listed on screen, in
  `results.skipped_memory` and in the verdict notes, count as unsupported and keep the run from being a pass. An
  explicit `--max-tensor-elements` replaces the guard; `--no-memory-guard` turns it off. When nothing is skipped the
  report is the same as without the guard. Where the available memory cannot be read (in practice, outside Linux),
  the guard does nothing and says so on the screen and in `<report name>.runinfo.json`; the report does not change.
- `assay quant static` and `assay quant cross` write their progress to `<-o path>.partial.jsonl` (one line per
  tensor or prompt, flushed each time, so it survives the process being killed). When stopped with SIGTERM or Ctrl-C,
  or when the check fails part way, they write `<-o path>.partial.json`, marked `"status": "incomplete"` with no
  verdict, and do not write the report. Both files are removed when the run completes.
- `assay quant cross` adds a verdict note and a screen warning (English and Japanese) when the full-precision side's
  top-1 token differs between its greedy generation and the teacher-forced pass (`teacher_forcing_self_mismatch`),
  with the count, the share of positions and how to read it.
- `assay quant static --names`: when no name matches, the check stops with exit code 2, says so and lists close
  names (including units cut out of bundled tensors, such as `<name>[13, 0:512]`, and the full-precision name for a
  quantized-side name). Names that partly do not match are listed on screen with suggestions
  (`results.mapping.selected_but_not_matched_suggestions`).
- `assay quant cross --backend gguf`: when `LLAMA_CPP_LIB_PATH` is set, Assay calls
  `ggml_backend_load_all_from_path` of the `libggml` in that folder (if it has that function) before llama-cpp-python
  is loaded (the outcome is in `<report name>.runinfo.json`). With one pair of versions on Linux (llama-cpp-python
  0.3.38 and one newer llama.cpp build), setting only this variable made a model load that 0.3.38 could not read with
  its own library; other pairs may need more, such as `LD_LIBRARY_PATH`. This is outside what Assay tests. Without
  the variable nothing changes.
- `assay quant static` prints a one-line note when a file looks like one part of a split GGUF
  (`-00001-of-00003.gguf`): only the given file is read.

### Changed

- The README (English and Japanese) was rewritten to cover the new commands.
- When an optional dependency is missing, the one-line message suggests `pip install '.[extra]'` (install from the
  repository).
- Reports carry `kbi_version` `0.2.0`.
- The merged report lists the new checks under `results.not_run` when their reports are not given.
- `assay files --max-pickle-bytes` defaults to 256MiB per file or zip entry (it was 1GiB in 0.1.0.dev0). Pickles
  larger than this are reported as `pickle_scan_incomplete` with `scan_truncated`; raise the option to scan them fully.
- Bundled Python files are parsed into a syntax tree up to 1MiB (5MiB in 0.1.0.dev0); larger files get a text scan
  of the first 1MiB and a `size_limit` row.
- `gguf_split_incomplete` is a warning when `split.count` is outside the accepted range.
- The `test` extra also installs gguf, which several unit test files need.
- Report text that was partly in Japanese is in English: the `note` of `pickle_extension_unknown_format` in files
  reports, and in shape reports the `declaration_check.note` without a declaration and the
  `declaration_check.detection_floor.label`.
- Some text of the finding guide (`results.finding_guide` and the merged report) was reworded; the verdicts, levels
  and reason codes are the same. The Japanese screen and merged Markdown point to `docs/findings.ja.md`, and the merged
  Markdown points to the README sections for declaration rules not met by checks other than files and shape.
- Dependency floors: `picklescan>=1.0`; the `hf` extra requires `transformers>=5.23,<5.40` and `jinja2>=3.1.6`; the
  `run` extra requires `llama-cpp-python>=0.3.37` and `jinja2>=3.1.6`.
- Chat templates with `{% generation %}` … `{% endgeneration %}` (a training marker) now render in quant cross and
  behavior: the body is rendered as it is, under the same sandbox and limits (rendering stopped with
  `TemplateSyntaxError` before).

### Security

- Size limits on untrusted input: GGUF KV arrays, strings, `block_count` and split counts; safetensors dimensions,
  and overlapping tensor ranges are a format error; chat template size (2,097,152 characters or 4,096 lines), the
  line comparison with the base (at most 4,000,000 for the product of the two line counts) and the marker scan's
  matching steps; pickle opcodes, stack and memo; the total inflated size of zip files; `.npy` header length.
  Whatever hits a limit becomes a finding (`chat_template_not_scanned`, `pickle_scan_incomplete`, ...), a coverage row or a format error, never a pass.
- Files whose pickle scan Assay cut off at a limit, and files with more than 2,000,000 opcodes, are not passed to
  the external scanners (`skipped_scan_limit`; the scanner's status is `partial`). They get a warning:
  `pickle_scan_incomplete` or `pickle_external_scan_skipped`.
- Chat template rendering in quant cross and behavior is limited in template size, rendered size (including text
  collected in blocks), time, the length of strings and lists built by repetition, concatenation, padding or
  formatting, integer size and exponents, and requires jinja2 3.1.6 or later (exit code 2 otherwise).
- quant cross and behavior with the `hf` backend load with `local_files_only=True` and set `HF_HUB_OFFLINE=1` by
  default before transformers is imported.
- Text from inspected files is neutralized before it is printed (control and bidirectional characters, length) and
  escaped before it goes into the merged Markdown report (Markdown and HTML syntax). JSON reports keep the values as
  they are.
- A malformed `FETCH_MANIFEST.json` is reported as `manifest_unreadable` (warning), and deeply nested JSON is
  reported as a parse error, instead of stopping with exit code 4.

## 0.1.0.dev0 (2026-12-04)

### Added

- First public release (`assay files`, `assay shape`, `assay report`). Reports written by this release carry
  `kbi_version` `0.1.0.dev0`.
