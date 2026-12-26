# Q6_K and adaptive prefill evaluation

## Protocol fixed before timing

Use hardware Chrome and Dawn on the reference Mac serially. A is unforced
production after #56. Keep all runs. Use the existing two-second GPU activity
monitor and its three quiet startup intervals. Flag a session for repetition
if background GPU time exceeds 150 ms for three consecutive intervals during
the run, a thermal warning occurs, or another GPU benchmark overlaps it.
Inspect isolated spikes and ranges too. Reject fallback, mismatched IDs,
invalid clocks or incomplete trials as evidence. No post-hoc trimming.

Screen the unchanged GGUF head with 8, 16 and 32 lanes on both widths.
Prefer the lowest typical GPU time across backends on 3B. Compare tiled
and subgroup attention on real final slabs. Check short tails separately.
Screen absolute end thresholds 128 through 384 in steps of 64 against
always tiled and always subgroup. Favor broad wins on both backends at
225 and 480 without short-prompt losses. Freeze one candidate before
testing neighboring lengths and three fresh primary sessions.

B changes only the head, C only attention, D both. P repeats unforced A
on another load. Use within-round differences, direction across sessions,
A/P variation, actual first ID, prefill, decode rate and total time. Require
repeatable practical improvements distinguishable from that variation,
including repeat trials for ambiguous outcomes. Keep A when unresolved.
Apply the existing FP32 and mixed quality gates throughout.
