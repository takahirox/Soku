# Qwen2.5 size comparison

## Series 3 protocol

Use the Series 2 [measurement boundaries and balanced schedule](comparing.md#measurement)
on the same Mac, now with Chrome 159.0.8154.113. Use the same counting
request at 42 → 17 and 42 → 49. For 225 → 17, prepend `Ignore this list:`,
178 repetitions of ` apple` and a newline. This replaces the variable-length
tag answer before timing any models. Validate every input ID and require the
counting prefix, exact budget and stable outputs. An EOS, failed workload
or unsupported engine has no speed ratio. Both GGUF engines must pass and
match exactly before publication. Preserve the Series 2 report until all
three size records pass validation.

## Correctness criteria

On each Q4 file, evaluate the first 16 counting steps with llama.cpp
bb4caa754 on CPU, clearing KV and recomputing from scratch each time.
Use those same prefixes on Chrome and Dawn. Require finite logits across
the whole vocabulary, root-mean-square logit difference at most 0.5 and
maximum absolute error at most 2.0 per step versus llama.cpp (which uses
quantized activation dot products and f16 KV). Require exact greedy
decisions whenever the reference top-two margin exceeds 1.0, with at least
three such decisions. Compare serial and batched prefill and all subsequent
decode logits within 0.001 absolute error. Require the same 16 streamed
counting tokens on both backends, including after an interrupted request.
