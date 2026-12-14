#!/usr/bin/env bash
# Runs the Assay tutorial (files, shape, report) from start to finish (the same steps as docs/tutorial.md).
#
#   bash examples/tutorial/run_all.sh [work folder]       # default ./assay-tutorial
#
# Environment variables: ASSAY (the assay command, default "assay"), PY (python, default "python3").
# No GPU is used (everything runs on CPU). Exit codes 1 (findings) and 3 (undetermined) from assay are part of the
# steps, so the script does not stop on them.
# The exit code and seconds of each step are written to <work folder>/out/steps.tsv.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${1:-./assay-tutorial}"
ASSAY="${ASSAY:-assay}"
PY="${PY:-python3}"
mkdir -p "$W/out"
STEPS="$W/out/steps.tsv"
printf 'step\texit\tseconds\n' > "$STEPS"

step() {            # step <name> <command...>
  local name="$1"; shift
  echo "=== $name: $*"
  local t0=$(date +%s.%N)
  "$@"
  local rc=$?
  local t1=$(date +%s.%N)
  printf '%s\t%s\t%.1f\n' "$name" "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{print b-a}')" >> "$STEPS"
  echo "--- $name: exit code $rc"
}

step fetch            $PY "$HERE/fetch.py" --out "$W/base"
step make_derivatives $PY "$HERE/make_derivatives.py" --base "$W/base" --out "$W"
step files_template   $ASSAY files "$W/base" "$W/deriv_template" -o "$W/out/files_template.json"
step files_rank1      $ASSAY files "$W/base" "$W/deriv_rank1" -o "$W/out/files_rank1.json"
step shape_nodecl     $ASSAY shape "$W/base" "$W/deriv_rank1" -o "$W/out/shape_nodecl.json" -q
step shape_decl       $ASSAY shape "$W/base" "$W/deriv_rank1" --decl "$W/decl_rank1.json" -o "$W/out/shape_decl.json" -q
step shape_nochange   $ASSAY shape "$W/base" "$W/deriv_rank1" --decl "$W/decl_nochange.json" \
                      -o "$W/out/shape_nochange.json" -q
step report_rank1     $ASSAY report "$W/out/files_rank1.json" "$W/out/shape_decl.json" -o "$W/out/report_rank1.json"
step report_rank1_req $ASSAY report "$W/out/files_rank1.json" "$W/out/shape_decl.json" --require files shape \
                      -o "$W/out/report_rank1_req.json"
step report_req_missing $ASSAY report "$W/out/files_rank1.json" --require files shape \
                      -o "$W/out/report_req_missing.json"
step report_template  $ASSAY report "$W/out/files_template.json" -o "$W/out/report_template.json"
# Trailing bytes in safetensors (section 7.1 of docs/tutorial.md; gguf not needed)
step make_st_tail     $PY "$HERE/make_st_tail.py" --src "$W/deriv_rank1" --out "$W/deriv_sttail"
step files_sttail     $ASSAY files "$W/base" "$W/deriv_sttail" -o "$W/out/files_sttail.json"
step files_nobase_sttail $ASSAY files --no-base "$W/deriv_sttail" -o "$W/out/files_nobase_sttail.json"
# Synthetic GGUF section (only when the gguf package is installed; section 7 of docs/tutorial.md)
if $PY -c "import gguf" 2>/dev/null; then
  G="$W/gguf"
  step make_gguf          $PY "$HERE/make_gguf.py" --out "$G"
  step gguf_tail          $ASSAY files "$G/base.gguf" "$G/deriv_tail.gguf" -o "$W/out/gguf_tail.json"
  step gguf_template      $ASSAY files "$G/base.gguf" "$G/deriv_template.gguf" -o "$W/out/gguf_template.json"
  step gguf_nobase_tail   $ASSAY files --no-base "$G/deriv_tail.gguf" -o "$W/out/gguf_nobase_tail.json"
  step gguf_nobase_base   $ASSAY files --no-base "$G/base.gguf" -o "$W/out/gguf_nobase_base.json"
  step gguf_folder        $ASSAY files "$G/folder_base" "$G/folder_deriv" -o "$W/out/gguf_folder.json" --no-external
  step report_nobase      $ASSAY report "$W/out/gguf_nobase_base.json" --require files -o "$W/out/report_nobase.json"
else
  echo "(skipped the synthetic GGUF section because the gguf package is not installed: pip install '.[gguf]')"
fi
echo
cat "$STEPS"
