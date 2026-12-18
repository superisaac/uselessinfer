# M7 (pool item): Speculative Decoding by Prompt Lookup

Plan for the first item taken from the M7 extension pool of [`initiative.md`](initiative.md) (§6.10, §8, §9). It fixes the
design and the test list before the code is written; the "As built" section at the end is filled in when the work lands.

## 1. Goal and starting point

Let a request emit more than one token per engine step when the text it is writing repeats text it has already
seen (a copied passage, a quoted prompt, a list, code, a loop). The tokens that follow the earlier occurrence of the
current tail are guessed (*drafted*), computed together with the real next token in the same step, and kept as far as the
model agrees with them (*verified*). No second model is needed: the guess comes from the request's own tokens (prompt
lookup, as in Hugging Face's `prompt_lookup_num_tokens` and llama.cpp's `llama-lookup`).

| Item | Target |
|---|---|
| Exactness | a request with speculation, greedy or sampled (with the same seed), produces the tokens, the finish reason and (on the CPU) the logits rows, bit for bit, of the same request without it: across cache layouts and types, windows, chunking, preemption, the prefix cache and its tiers, hybrid and MoE models, stop ids, `max_tokens`, the context limit, penalties and logprobs |
| Safety | a rejected draft never leaves anything behind: the block tables, the prefix cache (blocks are hashed only when final) and the sliding window see exactly what they would see without speculation |
| Speed | measured on SmolLM2-135M Q8_0 and OLMoE-1B-7B q4_0, CPU and Metal, on repetitive and on ordinary generations; the numbers are reported as they are |
| Cost when it does not help | text without repetition runs within noise of the speed without speculation (a request whose drafts keep failing backs off) |
| CLI | `--spec-draft N` (0 = off, the default), `--spec-ngram-max`, `--spec-ngram-min` on `run` and `serve`; counters in `run`'s output and in `/metrics` |

Already in place and reused as is: chunked prefill (the engine already computes several positions of one sequence in a
step, with causal attention inside the step), append-only block tables (a position that is not kept is simply
overwritten by the next step), the CPU contract that a token's arithmetic does not depend on what else is in the step
(which is what makes bit-exact verification possible), and the engine's single sampling path.

Not in this item: rejection sampling (it is not needed, see 2.4), a draft model, tree or multi-candidate verification,
speculation as an API setting (it is an engine option; the API does not change).

## 2. Design

### 2.1 Where the draft comes from (`src/engine/spec.zig`)

`lookup(tokens, ngram_max, ngram_min, out)`: for `n` from `ngram_max` down to `ngram_min`, look for the latest earlier
occurrence of the last `n` tokens; among the occurrences of the longest `n` that has any, take the continuation that
gives the longest draft (the most recent one on a tie), up to `out.len` tokens. The continuation may run up to the current
end of the tokens, so a text that repeats with period `p` drafts `p` tokens at a time and more from an older copy.
`Config.source` replaces the lookup by any function with the same shape (a draft model would plug in here; the tests use
it to script drafts that are right, wrong or partly right).

A per-request controller `State` keeps the drafts cheap when they do not work: the next draft is as long as what was
accepted last time plus one (doubled when everything was accepted, up to `max_draft`), and a draft that is rejected in
full makes the request skip the next 1, 3, 7, 15 (and then 15) steps, resetting at the first accepted token.

### 2.2 Executor

`SeqStep` gets `draft: []const u32` (computed after `tokens`, at the following positions) and `rows: u32` in place of
`want_logits`: the logits of the last `rows` tokens of the step are returned, one row of `n_vocab` each, in order.
`Limits.max_rows` (default `max_seqs`) sizes the logits buffers: `max_num_seqs * (1 + max_draft)` with speculation.

### 2.3 Scheduler

Drafts take what real work leaves over, and never preempt anything. After running requests and admissions have been
scheduled, every entry that reaches the end of its tokens in this step (it will sample), has room to emit more than one
token (`max_tokens`, `max_model_len`) and is not backing off asks the source for a draft
no longer than the budget left, the room and the controller allow; blocks for the draft positions are taken if they are
free (a shorter draft if not) and the entry carries the draft. `Stats` gains the draft counters.

### 2.4 Engine

For an entry with a draft the step has `1 + k` rows (when the entry's own tokens end at the end of the request's tokens).
Row `j` is the logits after the `j`-th token of the draft. Verification samples row 0 with the request's history; the
sampled token is emitted exactly as without speculation (observer, logprobs, stop id, `max_tokens`, context limit); if it
equals `draft[0]` row 1 is valid and is sampled next, and so on: after the first mismatch the sampled token is the
correction, after `k` matches it is the bonus token. The request's `n_computed` advances by the tokens it had plus the
drafted tokens that were confirmed (never the correction or the bonus token: it is the next step's pending token), and only
then the blocks that became full are registered in the prefix cache. `req.tokens` holds real tokens only, so
`history()`, penalties and the finish checks need no change; the draft lives in the scheduler's buffer until the step ends.

**Why this is exact for sampled requests too.** The engine does not compare the draft with a distribution (that would be
rejection sampling, which keeps the distribution of the output but not the stream). It samples every token itself, from
the row the token has without drafts, with the request's own sampler: the same penalties over the same history, the same
random stream, one draw per emitted token. A draft only decides which rows are computed ahead of time, and row `j` is
used only when the tokens before it are the ones the request really has. So the tokens, the logprobs and the random draws
are those of the request without speculation, for any sampler; what changes is the chance that a guess is right (the
sampled token has to be the drafted one: high for text that is copied, lower the hotter the temperature).

### 2.5 CLI and server

`run` and `serve` take `--spec-draft`, `--spec-ngram-max` and `--spec-ngram-min` (`serve` also exposes the counters in
`/metrics`); `run` prints the acceptance rate and the tokens per step. The OpenAI API is unchanged, and so are its answers:
a request with a `seed` gets the same text whether or not the server drafts.

## 3. Tests

| Layer | What |
|---|---|
| `spec.zig` | the lookup (longest n-gram first, longest continuation, ties to the latest, overlap with the tail, no match, `out` too short, `ngram_min`), the controller |
| Scheduler (fake model) | a draft is added only for a request that reaches the end of its tokens; budget accounting; no preemption for a draft; a shorter draft when blocks are short; room limits from `max_tokens` and `max_model_len`; backoff skips steps |
| Engine on tiny models (`tests/engine_spec.zig`, CPU bit for bit, GPU to the batching tolerance) | natural prompt lookup against the single-stream runner; scripted drafts (all right, all wrong, partly right, random) over cache types, block sizes, windows, chunking, thread counts; stop ids and `max_tokens` inside an accepted run; penalties and logprobs; sampled requests; nothing computed twice; preemption in tight caches; the prefix cache (a second turn hits blocks that speculation filled); a hybrid model; an MoE model; aborts |
| Random workloads | the existing random-workload test with speculation on |
| Server | the same answer with and without speculation, counters in `/metrics` |
| Mutation checks | hand-made mutants of the verification, the clipping and the bookkeeping, each of which must be caught |
| Oracle | `llama-lookup` on the same prompts: the same greedy text as without (a sanity check of the idea, not of our code) |

## 4. Steps

1. `spec.zig` with tests; `SeqStep` / `Limits` / `Executor` and `Runner`.
2. Scheduler drafts and stats; engine verification; tests on tiny models.
3. CLI, server counters; server test.
4. Measurements; mutation checks.
5. Docs, README, AGENTS.md, one commit.

## 5. Acceptance

- `zig build test` (also `-Dmetal=false`, `-Dsimd=false`), the model-gated run, `fmt-check` and the cross builds pass.
- Every exactness test passes bit for bit on the CPU, for greedy and for sampled requests.
- Speed numbers for both models and both backends are in section 7, with acceptance rates; where speculation does not
  pay, that is stated and the default stays off.

## 6. Risks and open questions

| Risk | Answer |
|---|---|
| Verifying `k` extra tokens costs more than it saves (compute-bound CPU steps; an MoE layer touches more experts) | the controller, `max_draft` small by default, speculation off by default; measured in section 7 |
| GPU kernels sum in an order that depends on the number of tokens in a step, so a verified token can differ from the plain one at a near-tie | the same tolerance as any batching on the GPU (`Target.batchTol`); the CPU is exact; documented |
| The logits buffers grow with `max_draft` (`max_num_seqs * (1 + max_draft)` rows of the vocabulary) | 72 rows of 49k floats for 8 sequences and 8 drafted tokens: 14 MiB |
| A draft that is accepted past a stop id or `max_tokens` | the verification loop applies the finish rules token by token, and the scheduler never drafts past the room |

## 7. As built

Speculative decoding by prompt lookup landed on both backends, for greedy and for sampled requests, and it is exact: with
the same seed a request gives the same tokens (on the CPU the same logits, bit for bit) with and without it. It is off
unless `--spec-draft N` (or `Options.spec`) is given. Measured on this machine (M2 Max, 30-core GPU, macOS 26, Zig 0.16.0,
ReleaseFast, a machine that was never idle: load average 4 to 8) with SmolLM2-135M Q8_0 and OLMoE-1B-7B q4_0. 7.1 says what
was built, 7.2 how it is tested, 7.3 what it gives, 7.4 where it differs from the plan and what is open, 7.5 the size.

### 7.1 Structure

- **`engine/spec.zig`.** `Config` (`max_draft`, `ngram_max`, `ngram_min`, `source`), `lookup` (the prompt lookup: longest tail
  first, the longest continuation, the latest copy on a tie), `State` (the controller of a request) and `Source` (any
  function that guesses; the tests script one). The n-gram lengths left at 0 are chosen for the model (`resolved`): 2 to 3
  for a dense model, 4 to 6 for one with experts.
- **Executor.** `SeqStep` has `draft` (tokens computed after `tokens`, at the next positions) and `rows` (the logits of
  the last `rows` tokens of the step, one row each) in place of `want_logits`; `Limits.max_rows` sizes the logits buffers
  (`max_num_seqs * (1 + max_draft)` rows). The decoder did not change: it already took an arbitrary list of rows.
- **Scheduler.** After the running requests and the admissions, `addDrafts` walks the entries that reach the end of their
  tokens in this step and gives each a draft of at most `min(max_draft, cap, budget left, room - 1)` tokens, where `room`
  is how many tokens the request may still emit before `max_tokens` and `max_model_len`. Blocks for the draft positions
  come from the free ones only (`canGrow`, a shorter draft if they are short): a draft never preempts. `advanceBy(req, n)`
  replaces the fixed advance, `settleDraft` records how a draft fared (statistics and the controller).
- **Engine.** `step` advances and samples entry by entry. An entry with a draft goes through `verify`: sample row 0 with
  the request's own sampler (observer, logprobs, stop id and limits exactly as without drafts); if the sampled token is
  the first drafted one, sample row 1; and so on until a token differs from the draft (the correction), the draft is
  used up (the bonus token), or the request is done. `n_computed` advances by the request's own tokens plus the drafted
  tokens that were confirmed, and only then are the blocks that became full registered in the prefix cache, so a rejected
  draft is never cached. The next step overwrites the rejected positions.
- **Controller.** The next draft of a request is as long as what was accepted last time plus one (twice as long when all of
  it was); a draft rejected in full makes it skip the next 1, 3, 7, 15 steps (15 from then on) until a token is accepted.
- **CLI and server.** `--spec-draft`, `--spec-ngram-max`, `--spec-ngram-min` on `run` and `serve`; `run` prints
  "speculation: N tokens drafted in M steps, K confirmed, T tokens per drafted step"; `/metrics` has
  `spec_steps_total`, `spec_draft_tokens_total` and `spec_accepted_tokens_total`; `tools/bench_spec.py` measures speed and
  checks that the text is the same.

**Why it is exact for sampled requests as well.** The engine does not compare the draft with a distribution. It samples
every token itself from the row the token has without drafts, with the request's own sampler: the same penalties over the
same history, the same random stream, one draw per emitted token. A draft decides which rows are computed ahead of time,
and row `j` is used only if the tokens before it are the ones the request really has. So the tokens, the logprobs and the
random draws are those of the request without speculation, and no rejection sampling is needed (which would keep the
distribution but not the stream). The price is that a guess is right only if the *sampled* token is the drafted one.

### 7.2 Tests

`zig build test` runs them all (Debug); CPU and Metal where it says so. The whole suite: 368 of 385 tests pass and 17 are
skipped (the ones that need `USELESSINFER_MODELS`); with the models, in ReleaseFast, 382 pass and 3 skip; `-Dmetal=false`
308 of 362; `-Dsimd=false` 368 of 385; the cross builds for x86_64-linux and aarch64-linux and `fmt-check` are clean.

| Where | What |
|---|---|
| `engine/spec.zig` | the lookup against a plain search on 3000 random token lists, ties, overlap with the tail, degenerate inputs; `Config` validation and the model-dependent defaults; the controller |
| `engine/scheduler.zig` | a draft rides on the last chunk of a request, out of the budget the real work left; room limits; any sampler; only free blocks (a shorter draft, none, never a preemption); backoff and growth; the blocks of a rejected draft stay and are reused |
| `tests/engine_spec.zig` (CPU bit for bit, GPU to the batching tolerance) | scripted drafts (right, spoiled, wrong) over cache types, layouts, windows, chunking and threads, with nothing computed twice; all drafts wrong; a stop id, `max_tokens` and the model length inside a confirmed run; penalties and logprobs (the same events); tight caches that preempt, with and without the prefix cache; random workloads; the real lookup alone; the prefix cache holds only confirmed tokens and a second turn finds the reply; aborts; sampled requests; refused settings and the defaults per model |
| `tests/engine_hybrid.zig`, `tests/model_moe.zig` | a model with sliding and full groups (roomy and tight pools); models with experts (OLMoE-like, Qwen3-MoE-like with shared experts) |
| `tests/server_e2e.zig` | the same texts, counts and finish reasons with and without drafts (whole, streamed, greedy, sampled), counters in `/metrics` |
| `tests/chat_models.zig` (`USELESSINFER_MODELS`) | SmolLM2 with the real lookup, greedy and sampled, against the single-stream runner |
| `cli/args.zig` | the options |

**Mutation checks.** 29 hand-made mutants of the verification, the scheduler's draft pass, the executor's rows and the
lookup and controller (a draft token accepted without comparison, never accepted, compared with the wrong one; confirmed
tokens not credited, or too many; the loop going on after a finish or a mismatch; wrong statistics; a finished request not
released; row 0 read every time; rows asked for when the step does not end; the draft not passed on; no check of free
blocks; no room for the last token; backoff ignored; the draft free of budget; the controller's cap ignored; drafts not
counted as computed; all rows taken from the last token; the context or the positions ignoring the draft; the tie rule,
the growth rule and the backoff of the controller, the n-gram loop). 27 are caught. The two that survive are equivalent:
`>` against `>=` in the lookup's tie rule (two copies of the tail that give the same continuation shorter than the room
cannot exist: the continuation lengths of different copies differ, and equal ones are cut at the room, where the search
has stopped), and the check that an entry reaches the end of its tokens before it gets a draft (an entry that does not has
used the whole budget, which leaves nothing for drafts; the check stays as the statement of the rule). The first run found
three gaps, now tests: confirmed tokens that were not credited only cost speed, so a test now checks that no token is
computed twice; the stop test put its stop id at the first token, where no draft was in play, so it now looks for a
prompt whose reply has a new token at index 3 or later and runs that request alone; and four mutants did not compile and
were rewritten.

### 7.3 What it gives

`tools/bench_spec.py`: the same request with and without `--spec-draft N`, interleaved, the median time of the whole
request (time to the first token plus generation) over 5 to 7 runs, at most 200 tokens, `--chat`, seed fixed. "confirmed"
is the share of drafted tokens that the model agreed with, "tok/step" the tokens a step that carried a draft gave. The
text printed was the same as without drafts in every row of every table below, except where it says so.

**SmolLM2-135M Q8_0, CPU (8 threads) and Metal, greedy** (draft 4 / draft 8):

| Workload | CPU speedup | CPU confirmed | Metal speedup | Metal confirmed |
|---|---:|---:|---:|---:|
| copy a 100-word passage | 2.23x / 2.54x | 97% / 98% | 3.14x / 3.86x | 97% / 98% |
| a JSON list of 12 objects | 0.97x / 0.97x | 9% / 7% | 1.01x / 1.00x | 10% / 7% |
| count from 1 to 60 | 1.01x / 0.99x | 10% / 9% | 1.00x / 1.00x | 10% / 9% |
| a Python class | 1.14x / 1.14x | 54% / 49% | 1.19x / 1.19x | 54% / 49% |
| explain why the sky is blue | 1.09x / 1.08x | 45% / 40% | 1.09x / 1.10x | 44% / 38% |

Plain, the CPU runs at 229 to 288 tokens/s on these requests and Metal at 313 to 345; with drafts the passage runs at 509
to 580 tokens/s on the CPU and 998 to 1225 on Metal.

**The same with temperature 0.8** (seed fixed; draft 4 / draft 8): copy 1.96x / 2.08x on the CPU and 2.54x / 2.76x on
Metal (87% and 84% confirmed), a Python class 1.09x / 1.08x and 1.13x / 1.12x, the explanation 0.99x / 1.01x on the CPU and
0.99x on Metal (nothing was confirmed: no draft was ever right at this temperature, and the backoff kept the cost at 1%).

**OLMoE-1B-7B q4_0** (n-grams 4 to 6, which the engine picks for a model with experts; draft 4 / draft 8):

| Workload | Metal | confirmed | CPU | confirmed |
|---|---:|---:|---:|---:|
| copy | 1.43x / 1.41x | 95% / 81% | 1.16x / 1.10x | 95% / 81% |
| JSON | 1.02x / 1.03x | 70% / 63% | 1.02x / 1.00x | 70% / 63% |
| count | 1.00x / 1.00x | no drafts | | |
| a Python class | 0.99x / 0.98x | 65% / 46% | 0.98x / 0.98x | 58% / 48% |
| explanation | 0.98x / 0.97x | 36% / 28% | 0.98x / 0.97x | 29% / 22% |

With temperature 0.8 on Metal: copy 1.24x (95%), the class 1.00x, the explanation 0.97x. A model with experts gains much
less than a dense one, as expected: the extra tokens of a verification step wake more experts, so a step that carries
four drafted tokens costs noticeably more than one that does not, and only text that is copied pays for it. With the
n-grams that suit a dense model (2 to 3) the same model lost 3 to 7% on every workload but copying (Metal: JSON 0.98x, count
0.97x, class 0.97x, explanation 0.95x; CPU: class 0.97x, explanation 0.95x), which is why the engine asks for longer
ones there. (The OLMoE CPU rows are from runs at load average 7, where plain generation ran at 48 to 69 tokens/s instead
of 72: read them as a direction.)

**What the controller is worth** (SmolLM2, CPU, greedy, draft 4 / draft 8, with the controller switched off in a scratch
build): JSON 0.91x / 0.87x, count 0.76x / 0.60x, the explanation 1.06x / 1.00x, the class 1.10x / 1.00x. With it: 0.97x /
0.97x, 1.01x / 0.99x, 1.09x / 1.08x, 1.14x / 1.14x. A request whose drafts keep failing is the case it exists for.

**N-gram lengths** (SmolLM2, CPU, draft 4): 2 to 3 (the default for a dense model) gives copy 2.23x, class 1.14x,
explanation 1.09x; 3 to 5 gives 1.95x, 1.13x, 1.04x; 4 to 6 gives 2.08x, 1.06x, 1.00x.

**Against llama.cpp** (SmolLM2 Q8_0, CPU, a 174-token prompt that asks for a passage to be repeated, 120 tokens, greedy, raw
prompt): ours takes 557 ms without drafts and 267 ms with `--spec-draft 8` (2.09x, 84% confirmed); `llama-lookup` takes
about 300 ms (0.09 s for the prompt, 0.21 s for the generation; 77% accepted). The same order, with a lookup of its own
kind on each side.

**Through the server** (SmolLM2 on the CPU, `serve --spec-draft 8` against `serve`, the same requests to both): the answers
to a greedy copy request, to a sampled one (temperature 0.8, seed 5) and to a chat request with the default temperature 1
(seed 9) had the same text and the same `usage`; the copy requests took 89 and 113 ms against 278 and 315 ms; `/metrics`
counted 36 steps with a draft, 288 drafted tokens and 280 confirmed.

**Exactness on real models.** On the CPU every output above was the same as without drafts, greedy and sampled. On Metal
SmolLM2 was the same in every row; OLMoE was the same except for the explanation with the dense n-grams, which went another
way at one near tie (generated token 85: 19.4253 against 19.4305 in Metal's own logits, a gap of 0.005 and below the
near-tie threshold of 1e-2 of the initiative): the GPU adds in an order that depends on how many tokens share a step, so a
step that verifies five tokens and a step that computes one differ in the last bits of the logits. The CPU does not have
this, and the gap on the CPU there is 0.19.

### 7.4 Deviations from the plan, and what is open

- **Sampled requests are drafted too** (the plan said greedy only, expecting rejection sampling): the verification replays
  the request's own sampling, which makes drafts exact for any sampler (7.1). A request that samples at a high temperature
  simply confirms fewer guesses.
- **The n-gram lengths depend on the model** (the plan fixed 2 to 3): measured on the only MoE model that is here. Other
  models with experts may want something else; `--spec-ngram-min` and `--spec-ngram-max` override it.
- **Speculation costs a little where it does not help**, up to 3% on a dense model and on a model with experts when the
  guesses are mostly wrong but sometimes right (the controller only reacts to a draft that is rejected in full). A cost
  model that knows what a step with `k` more tokens costs on this model and backend (the CPU and a model with experts
  pay, Metal on a small dense model hardly does) could decide better; it is not built.
- **The logits of every drafted position are computed in full** (`n_vocab` rows through the output matrix): for SmolLM2 the
  output matrix is a fifth of the weights, and a step with eight drafted tokens pays for nine of its rows. Only the
  argmax of a row is needed when a request is greedy and has neither penalties nor logprobs; that would be a kernel
  of its own and is not built.
- **No draft model, no tree of candidates**; `Config.source` is where a draft model would plug in.
- **Off by default.** Metal's near ties can turn a different step shape into a different token (7.3), and a dense model
  with text that does not repeat gains nothing; the user asks for it.

### 7.5 Size

`src/` without the `test "..."` blocks and the `*_tests.zig` files: 16.2k lines of core Zig, 12.9k without comments and blank
lines (M6: 15.8k and 12.7k). `spec.zig` is 145 lines, the scheduler's draft pass and bookkeeping 85, the engine's
verification 60, the options 40. No file has more than 500 lines outside its tests; with their inline tests
`scheduler.zig` has 679 and `engine.zig` 523, and `tests/engine_spec.zig` 572 (test files may be longer).
