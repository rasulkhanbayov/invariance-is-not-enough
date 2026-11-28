#!/bin/bash
# Runs every number script. MODE=off reproduces the stored outputs (patch check); MODE=on writes *_noamb_output.txt.
# Run from the release root with the rendequiv env on PATH.
A=analyses; PY=${PY:-python}
for f in nopie_all_numbers method_audit_numbers math_verification_checks claim_evidence_checks adversarial_within_type adversarial_checks x1_tolerance_sweep x2_out_of_class_errors table_audit analyze_gpu_runs theory_threshold_gap; do
  case $f in nopie_all_numbers|method_audit_numbers) ARG=".";; *) ARG="";; esac
  if [ "$MODE" = on ]; then OUT=$A/${f}_noamb_output.txt; export REND_EXCLUDE_AMBIGUOUS=1; else OUT=$A/_check_${f}.txt; unset REND_EXCLUDE_AMBIGUOUS; fi
  ( $PY $A/$f.py $ARG > $OUT 2> $OUT.err; echo "$f exit $?" ) &
done
wait
