# Q4 projection experiments for #35

## Acceptance fixed before screening

Use the [scaling reference](scaling.md#correctness-criteria) with unchanged
FP32 checks on the 16 counting steps. Compare full 151936-element vectors
at identical positions, feeding the oracle continuation even on disagreement.
For mixed arithmetic require finite values, RMS ≤ 0.1 and maximum absolute
error ≤ 0.5 **at each step** against expanded llama.cpp FP32, and exact
greedy IDs whenever its margin exceeds 1.0. Apply the same limits after
prefill and on cached decode, including Japanese, arithmetic, English
explanation and long inputs. Record every disagreement. Require valid
Series 3 outputs and matching continuations for generation comparisons.
Review free generations against A and reject material quality loss.
A failed numerical or quality gate disqualifies adoption regardless of time.
