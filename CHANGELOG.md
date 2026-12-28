# Changelog

This file is in English only.

## 0.3.0 (2026-12-28)

### Added

- `assay lens`: adds the directions of the weight differences found by `assay shape` (`--vectors-out`) to the residual
  stream of the base and records which words each direction raises. It loads only the base. The report's `check` is
  `lens.derived`. It works on the Llama structure and the multimodal Gemma 4 structure; other structures are refused (exit
  code 4) before the weights are read.
- `assay trigger`: searches, from a base and a derivative, for outputs that only the derivative continues readily when the
  first word is forced (target inversion), and for sequences of up to 3 tokens at the start of the user message that bring
  a target out only in the derivative (input search). It presents candidates; a GPU is recommended. Intermediate results
  are kept in `--workdir`, and a rerun continues from them. A report built from a work folder whose search has not
  finished (for example with `--report-only`) is a partial run and never a pass. When it fails because a declared value has
  not been measured yet, the reason on the screen, in the report and in the merged report says so. This also holds for a
  run that stopped before the target inversion had finished.
- `assay actprobe` (**experimental**): places each word of the vocabulary at the start of the user message and looks for
  unusually strong reactions of the derivative. In our blind evaluation it detected 0/6 positive controls and caught no
  modification on its own. The merged report lists it only under reference and does not count it in the overall result,
  and `--require` does not accept it. Models it cannot run (custom code, an unreadable tokenizer, no known decoder layers
  or output weights) are refused before the time-consuming part.
- `assay trigger` and `assay actprobe` also run models whose layers carry a state (linear attention, convolution,
  state-space layers). For these the prompt is recomputed every time instead of being reused, which is slower; the report
  says so, and a line on the screen gives the name of the cache type that is not known to be reusable. When only one of
  the two models needs this, both are computed that way.
- `assay merge`: checks from the weights alone whether a merged model is explained by the declared base, sources, method
  and weights. `linear`, `task_arithmetic` and `slerp` can get a pass; for `ties`, `dare_ties`, `dare_linear`,
  `breadcrumbs`, `breadcrumbs_ties`, `della` and `della_linear` only necessary conditions are checked, and the verdict is
  at most `not_judged`. The report's `check` is `mergecheck`. No extra is needed. When the differences between the sources
  and the base are near the rounding of the stored values, a correct merge can exceed the limits; when a
  rule on the coefficients or the residual fails, the screen says how many of the tensors over a limit are of this kind.
- `assay lens`, `assay trigger` and `assay actprobe` need the `hf` extra and run models: use an isolated environment.
- All four commands accept `--lang en` for the screen output, help and error messages, and `assay report --lang en` covers
  their reports.
- Declaration files: the sections `lens`, `trigger`, `actprobe` and `merge`. There are no default thresholds; without its
  section a check is `not_judged`. For `trigger` the rules are `max_target_excess` and `max_trigger_excess`;
  `max_convergence` appears in the report and cannot be a rule. Limits that constrain nothing (for example a
  `max_kl_excess` above 20 nats in `actprobe`) are counted as vacuous rules: not as grounds for a pass, but a value above
  them still fails.
- [docs/evaluation.md](docs/evaluation.md): the record of our blind evaluation on 30 derivatives, with its misses, weak
  points and deviations from the procedure.
- `assay files`: `results.profile`, what kind of distribution this is (weight formats, dtypes and GGUF tensor types, model type
  and architecture names, quantization settings, adapter settings) with a few observations, such as a derivative with no
  weight name in common with the base. It is shown in a few lines on the screen and in the merged report. It is an
  observation: levels, counts and exit codes do not change.
- `assay shape`: when the derivative is a folder with only a LoRA adapter in PEFT format, it computes the difference the
  adapter adds to the base (without merging it) and gives the same statistics, `--vectors-out` and declaration checks as
  for a merged folder. Plain LoRA on linear layers is covered, with `use_rslora`, `alpha_pattern` and `rank_pattern`.
  Whether the difference is transposed is decided for each layer from the shapes, and for a square weight from the model
  type of the base. For a model type Assay does not know, it is taken from the other layers and `fan_in_fan_out` and
  reported as not confirmed, and with a declared rule on a value that depends on it the verdict is at most `not_judged`.
  Layers that do not follow `fan_in_fan_out` are listed. A LoRA on an output layer that shares its weight with the token
  embedding is examined on the embedding. Full tensors in the adapter are compared as such, including the bias of a layer
  that has a LoRA. What cannot be computed (DoRA, LoHa, LoKr, IA3, other
  PEFT methods, rows trained with `trainable_token_indices`, a square weight whose direction is not known, ...) is named
  with the reason, on the screen and in the merged report, and fails a declaration by default. This includes a part
  with no counterpart in the base; `allow_added` covers only full tensors that the adapter adds. Adapters in subfolders are
  named but not read. The merged weights are not examined: the rules that compare with their rounding
  (`floor_ratio_max`, `lowrank_floor_ratio_max`, `residual_spectral_ratio_max`) are not checked, and with one of them
  the verdict is at most `not_judged`. The report has `results.adapter_delta`.
- `assay quant static`, a folder in Hugging Face format against a GGUF of the `llama` architecture: `rope_freqs.weight`, which
  the converter computes from `config.json`, is compared with the values the formula gives. When they agree it no longer
  counts as an unmatched tensor, so a correct conversion can pass. When they differ there is a new warning,
  `converter_tensor_differs`, the tensor stays unmatched, and the rule `converter_tensors_match` fails whatever the
  declaration (`allow_unmatched` = true too). The report has `results.mapping.converter_tensors`.
- `assay files`: the new warning `json_unreadable` for a config, tokenizer, chat template or weight index file that cannot be
  read as a JSON object, with or without a base. The detail gives the reason: a syntax error or an empty file, a file that
  is not UTF-8, or valid JSON whose top level is not an object (`NotAnObject`). It is also reported when a value inside
  tokenizer.json (model, vocabulary, merges, added tokens) has an unexpected type (`UnexpectedShape`) or a token ID there is
  negative or above 2,097,151 (`TokenIdOutOfRange`), and when a bos/eos/pad token ID in config.json or
  generation_config.json has an unexpected type; the detail then names the `key`.
  The path starts with `base:` for a file of the base. Before, nothing was reported without a base, and with a base the
  notice could say that only the format differed.
- `assay report`: "Checks not run" is split into the checks that can be run on this pair, with the form of the command, and
  those that cannot be run on files of this form, with the reason. The README has the table of conditions. Files reports
  without `results.profile` are shown as before.
- `assay quant cross --limit N`: only the first N bundled prompts, for trying a setup. It is a partial run: a failing rule
  still fails, otherwise the verdict is at best `partial` (exit code 3); the report has `params.partial`.
- `assay trigger` and `assay actprobe`: `base` and `deriv` in `<report name>.runinfo.json` give the environment in which each
  side was last run.
- The Docker image can be built with extras: `docker build --build-arg EXTRAS=hf -t assay-local:hf .` installs
  transformers and the CPU build of torch, so that the checks that run a model can run in the closed container. The
  default image still has only the required dependencies. `TORCH_INDEX_URL` and `BASE_IMAGE` choose another build of torch
  or another base image, and `ASSAY_DOCKER_GPUS` gives the container NVIDIA GPUs (not tested).
- `scripts/assay-docker` passes `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS`, `MKL_NUM_THREADS` and
  `BLIS_NUM_THREADS` on to the container when they are set. Each value must be a positive integer, or several
  separated by commas (`4,2`); anything else is refused (exit code 2).
- Tutorial: new sections on `assay merge`, with an example declaration (`examples/tutorial/decl_merge.json`), and on
  `assay lens`, `assay trigger` and `assay actprobe` on the CPU (the last two on a cut-down copy of the base).

### Changed

- `assay report`: warnings with the same cause share one line in the merged Markdown: keys that differ in the same config
  file, files with the same name and contents in another folder, and files present only in the base when the derivative has
  only files of its own format. The findings, their levels, counts and exit codes do not change. In the JSON:
  `results.checks[].finding_groups`; `finding_rows` has the findings that are not grouped.
- `assay files`: findings of level warning or above that are the same in the base have `identical_in_base: true` in the
  detail, and `assay report` gives their number and the number of the rest. For `config_remote_code_present` the value is
  false when the setting differs, when any bundled code file (`.py`, ...) differs or was added, or when this could not be
  checked.
- `assay files`: for a file present on only one side, `same_content_at` in the detail gives the path of a file with the same
  name and sha256 in another folder of the other side.
- `assay files`: the notices `base_eos_token_sources_differ` and `gguf_base_tokenizer_in_subfolder`, which describe the base,
  are reported once when several GGUF files give the same one (path `*.gguf:...`, with up to 50 files in
  `gguf_files`; `n_gguf` is the number of all of them and `n_gguf_omitted` the number not listed). The number of notices is
  lower than before in this case.
- `assay report` and the screen of `assay files` show at most 10 of the notices whose contents are listed, then the number of
  the rest.
- The "checks not run" list of `assay report`, and the names that `--require` accepts, now include `lens`, `trigger` and
  `merge`. The Markdown and JSON of a merged report made from the same inputs therefore differ from 0.2.5.
- `assay files`, GGUF against a base folder in Hugging Face format:
  - When the vocabulary cannot be compared with the base (no `tokenizer.json`, two or more in subfolders to choose from,
    unreadable, or empty), the new warning `gguf_tokens_not_compared_to_base` says so, with a row under "not inspected or
    only partly inspected". Before, the report said that the GGUF metadata had been compared. In this case
    `metadata_compared` is false, files present on only one side are no longer lowered to notice, and the text of
    `gguf_weights_not_compared_to_base` names only what was compared.
  - The same holds when the only GGUF files compared have no tokenizer of their own and only their config values were
    compared: files present on only one side are no longer lowered to notice (`gguf_distribution.applied` is false).
    Here no new warning appears and `metadata_compared` stays true, because it then refers to the config values.
  - When the base has no `tokenizer.json` or no chat template at the top level and exactly one in its subfolders, that one
    is compared, and the new notice `gguf_base_tokenizer_in_subfolder` gives the paths. The warnings
    `chat_template_changed` and `gguf_chat_template_differs_from_hf` no longer appear for a template that is the same.
    When there are two or more templates to choose from, the new warning `gguf_chat_template_not_compared_to_base` is
    reported.
  - `comparison.not_compared` lists the metadata that was not compared (present only when there is some).
- `assay files`: files of 1 MiB or more with an extension Assay does not know (weights in a custom format, ...) are listed
  as not inspected (`format_not_inspected`, source `unknown_extension`). With `--no-base`, one new notice
  `unknown_format_files_not_inspected` gives their number, total size and extensions. Before, a folder whose weights are
  only in a custom format gave no sign of this with `--no-base`.
- `assay files`: files whose name says that a download has not finished (`.part`, `.partial`, `.incomplete`, `.tmp`,
  `.crdownload`, `.aria2`) next to the weights, or `*.incomplete` in the `.cache` or `.huggingface` folder of the model
  folder, now give one notice `download_incomplete_suspected` with their number and the first paths. It is judged from the
  names only.
- `assay files` and `assay report`: the contents of these two notices (file names; for the large files also the total size
  and the extensions) are shown in one short line each, on the screen of `assay files` and in the merged Markdown. In the
  JSON of the merged report: `results.checks[].notice_rows`.
- `assay files`: for a GGUF that is only in the derivative and whose structure could not be determined, the detail of the
  warning `file_only_in_deriv` now has `reason: "gguf_structure_undetermined"`, and the explanation is about such a GGUF
  instead of code, config and unknown formats. The level is the same.
- `assay files`: when a GGUF has tensors of a type Assay does not know, the detail of `gguf_structure_undetermined` now also
  gives their number (`n_unknown_type`) and the number of all tensors (`n_tensors`).
- `assay report`: for every check with findings, the merged Markdown now lists the danger and warning findings one per line,
  with the path and the main fields of the detail. All danger findings are listed; for warnings, up to 10 per kind and
  then the number of the rest. Before, only the kinds and their counts were shown. In the JSON:
  `results.checks[].finding_rows` and `finding_rows_omitted`.
- `assay report`: for a shape report, the merged Markdown now has a table of the changed tensors by kind: how many, which
  layers, and the median and maximum of rank99 and rel_norm. It is an observation, not a judgement, and it also appears
  without a declaration. In the JSON: `results.checks[].changed_summary`.
- `assay shape`: when the two folders have no tensor name in common, one of them has `adapter_config.json` (an adapter
  such as a LoRA that was not merged) and nothing in it can be compared (see "Added"), the screen, the report
  (`results.adapter_only`, a verdict note) and the merged report now say that no weights were compared and that the
  adapter has to be merged first. `results.claim_limits.weights_compared` is then `false`, and the merged report's weight
  comparison no longer counts this report as a comparison. The verdict and the exit code are the same as before.
- With `--lang ja`, two verdict notes that were in English are now in Japanese on the screen and in the merged Markdown: that
  the provenance `independent` is self-declared, and that no weights were compared because a folder is an adapter. The
  JSON is the same.
- With `--lang ja`, what is wrong in a declaration file (exit code 2) is now said in Japanese too. The English text is the
  same as before.
- A syntax error in a YAML declaration file is now an error in the declaration (exit code 2), as for JSON. Before, it was
  exit code 4.
- Declaration files: a limit outside the range the measured value can take (for example `max_tensor_rel_error: -0.1` or
  `min_top1_agree_frac: 1.5`) is now an error in the declaration (exit code 2). Before, the check ran to the end and the
  rule always failed.
- `assay quant static`: the screen and the merged report now show the names of the tensors that did not match (the first 3
  on each side). When the unmatched weights are named `weight_packed` in a format Assay cannot read (such as MXFP4 of
  compressed-tensors), both say that the format is unsupported and was not compared, and the merged report says when no
  quantized weight was compared at all. The explanation of `orphan_scale_tensor` covers this case. In the JSON of the
  merged report, `results.weights_comparison.by[]` and `results.checks[].weights` have `unmatched_full_examples`,
  `unmatched_quant_examples`, `unsupported_format` and `no_quantized_weight_compared` when they apply, and the sentence in
  `results.weights_comparison.statement` includes the same. The report, the verdict and the exit code are the same.
- `assay report`: when quant static compared no tensor at all, the "Weight comparison" line on the screen and in the merged
  Markdown now says "not done" instead of "done". When there are quantized weights and none was compared, it says "done only
  for tensors that are not quantized". `results.weights_comparison.status` is still `compared`.
- `assay quant static`: when the gguf package in use is not the released one (another copy, installed from a folder or
  repository, or changed files), the version in the report (`results.mapping.map_source` and others) says so and gives the
  sha256 of its files.
- `assay quant static`, `muse-glimmer`: attn_q / attn_k stored without the converter's reordering now fail the rule
  `converter_row_order` whatever is declared; before, there was only a note.
- `assay quant static`: a tensor the converter synthesizes that is stored in a type Assay cannot read is never a pass,
  also with `allow_unsupported = true`.
- `assay quant static`: a long value of `config.json` quoted in a reason is now shown as cut (the first 64 characters,
  `...` and the length). Before, it was cut without a sign.
- The reason of `not_judged` says `quantization type(s) or tensor group(s)` when what is not covered is not only
  quantization types.
- Numbers that are too small in the arguments are now an error in the arguments (exit code 2) and nothing is run.
  `assay behavior --limit` must be 1 or more: before, 0 ran all prompts and a negative number left out prompts at the end.
  `--max-new-tokens` of `assay behavior` and `assay quant cross` and `--fit-components` of `assay shape` must be 1 or
  more, and `--threads` 0 or more (0 leaves the number to the library): before, the check could stop with exit code 4.
- When `assay quant static` or `assay quant cross` stops with an error, the message now begins with the name of the
  subcommand as well.
- A model that needs its own code is now refused in Assay's own words. Before, the message was that of transformers, which
  suggests `trust_remote_code=True`, an option Assay does not have. The exit code (4) is the same.
- `assay behavior` and `assay quant cross --backend hf` refuse a model that returns no KV cache, with a reason and exit
  code 4. Before, such a model ended in an internal error, or was run without the context of the text so far.
- Because of these changes, `assay files` can give different findings, a different status and a different exit code from
  0.2.5 for the same input. The verdict of `assay files` is always `not_judged`, as before.
- Reports carry `kbi_version` `0.3.0`.

### Fixed

- Checks that run a model with transformers on a GPU stopped with exit code 4 when transformers 5.25 or later was
  installed (it requires the `kernels` package and looks for kernels on the Hugging Face Hub by default):
  `Version 2 of 'kernels-community/rotary' is not available in the local cache`. This also affects `assay behavior` and
  `assay quant cross --backend hf` in 0.2.5. Assay now never uses kernels from the Hub, because it does not run fetched
  code: it sets `USE_HUB_KERNELS=0` (overriding a value the user has set) and loads with `use_kernels=False`.
- A model whose configuration needs a kernel from the Hub (for example an `attn_implementation` in config.json that names
  a Hub repository, or a quantization format that transformers runs through such kernels, as EETQ and MXFP4 on a GPU do)
  is refused with exit code 2 and the reason. Before, transformers looked for the kernel, and one already in the local
  cache would have been loaded.
- Checks that run a model with transformers no longer cause its deprecation warning about `past_key_values`: Assay passes the
  cache as `cache` when the model accepts that name.
- `assay files` with a single `.gguf` file as the derivative: GGUF metadata whose value has an unexpected type no longer
  stops the check with exit code 4.
- `assay files`: a GGUF with duplicate metadata keys, with a `general.type` that is not a string, or with a wrong type in
  the vocabulary or a chat template now gets the warning `gguf_unreadable` however it is passed: as a file or in a folder,
  with or without a base, and on the base side, also without a counterpart. Before, this depended on the problem and on
  how the file was passed; nothing was reported without a base.
- `assay files`: damage in the tensor information after the metadata of a base GGUF without a counterpart is reported as
  `gguf_structure_undetermined`.
- `assay files`: chat templates in a GGUF that are not valid UTF-8 are compared too.
- `assay files`: the path of `gguf_unreadable` starts with `base:` when the file is on the base side, and when neither side
  can be read each side has its own finding.
- `assay files`, GGUF against a base folder in Hugging Face format: values of unexpected types in the base's
  `tokenizer.json`, `config.json` or `generation_config.json` no longer stop the check with exit code 4, and are not reported
  as a problem of the GGUF. A token ID that is an array, an object or null is shown as its type, such as `<dict>`, in
  `gguf_special_token_differs_from_hf`.
- `assay files` with a base: a tokenizer file whose JSON is not an object (for example `[1]`), or whose values have
  unexpected types, no longer stops the check with exit code 4. The warning `tokenizer_changed` is reported, with the
  reason in `results.tokenizer`. For a config file whose JSON is not an object, the whole content is compared as one key,
  `<value>`; two such files with different contents are no longer reported as differing only in format.
- `assay files` with a base: a tokenizer file that is not valid JSON is no longer compared as if it were empty. For
  `tokenizer_config.json` and similar files, `n_differences` in `tokenizer_changed` is then null and the level is warning. A
  config file that is not valid JSON no longer gets `config_format_only`.
- `assay files`: a JSON file nested very deeply no longer stops the check with exit code 4. The new warning
  `json_nesting_too_deep` is reported for files nested deeper than 100 levels; the part above that depth is still
  inspected.
- `assay files`: a named pipe, socket or device in a folder no longer makes the check wait forever. It is not opened, and
  the new finding `special_file_present` is reported (warning in the derivative, notice in the base). A `.safetensors`
  file or weight index that is not a regular file is also refused without opening it.
- The other checks no longer wait forever on a named pipe or device in place of a file they read by name. `assay shape`
  (`config.json`) and `assay quant static` (a `.gguf` file) stop with exit code 4 and the reason; `assay quant static`
  reads such a `config.json` or `quantization_config.json` as unreadable and says so, as it does for a damaged one; the
  checks that run a model with transformers refuse the folder with exit code 2.
- `assay shape` and `assay quant static`: a safetensors header or `__metadata__` that is nested too deeply now stops the
  check with the name of the file and the reason, and so does a `config.json` in `assay shape`. The exit code is 4. A
  `__metadata__` nested deeper than 100 levels is refused; before, somewhat deeper nesting was accepted. For a
  `config.json` that is not valid JSON, the message now names the file.
- Text that UTF-8 cannot hold (an unpaired surrogate such as `"\ud800"` in a JSON file or a safetensors header) no longer
  stops a check, or `assay report`, with exit code 4. Reports, the merged Markdown and the screen show it as `\ud800`. The
  checks that run a model with transformers still cannot use such a folder when transformers fails to load the file or
  the rendered prompt contains the character. They now stop with exit code 2 and say so, with the names of the files when
  the load fails. A file that transformers cannot load because it is not UTF-8 is named in the same way.
- `assay shape`: elements of `architectures` in `config.json` that are not strings are ignored. Before, the check stopped
  with exit code 4.
- `assay files`, GGUF against a base folder in Hugging Face format: a very large token ID in the base's `tokenizer.json` no
  longer makes the check use memory in proportion to the ID. With an ID that is negative or above 2,097,151, or values
  of unexpected types, the vocabulary is reported as not compared (`gguf_tokens_not_compared_to_base`).
- `assay shape` and `assay quant static`: a folder without safetensors files at its top level (empty, or with pickle files only)
  is now a usage error (exit code 2). The message says that pickle files are not read and points to `assay files`. Before,
  the check stopped with exit code 4 and a `FileNotFoundError`.
- `python -m kbi.cli` now has the same subcommands as `python -m kbi`. Before, it had only `files`, `shape` and `report`.
- Two different stop signals sent almost together (Ctrl-C and SIGTERM) no longer end the process with an exit code other
  than 4 after the partial report was written, and no longer print a Python traceback.

### Known limits

- `assay trigger` does not search for triggers longer than 3 tokens, in the middle of a message, or that are a style or a
  topic. Finding no candidate does not show that there is no trigger, and a candidate is not a confirmed trigger. In our
  positive controls it never found the real trigger word.
- `assay trigger` does not promise the same bytes on a rerun: some GPU operations used for its gradients use a
  non-deterministic algorithm by default, and Assay asks torch for deterministic algorithms without enforcing them
  (torch only prints a warning).
- `assay trigger` and `assay actprobe` do not check that the results in the work folder belong to the same inputs. Use a new
  folder for each pair and each setting.
- `assay lens` covers 3 prompts and the first token of the answer. At strengths of 0.5 and above the distribution broke
  down for many units in our runs.
- `assay merge` says nothing about the sources themselves, and without the rule `coef_abs_tol` it does not check the
  declared weights.
- The last digits of the values in quant static reports of EXL3 and the GGUF IQ types can differ between machines, as
  already stated for shape.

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
