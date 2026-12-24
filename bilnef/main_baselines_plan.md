# Single-model baselines on the main 1,000 prompts

Written 2026-12-24T12:39:54Z, before any of these runs. **Exploratory.** The cohort's outcomes, Lite and BiLNEF-33 results are already known, and these baselines looked strong on FinanceBench under a stopgap label.

Same archived prompts (818 English, 182 mixed), adapted Qwen3-8B, 192-token limit.

- **Token probability:** mean negative log probability of generated tokens in one greedy replay (seed 42). Report how many replayed answers differ from the archived answer.
- **Self-consistency:** share of samples (temperature 0.7) that disagree with the archived answer, by the panel's own comparison rule. Two samples (seeds 71, 72) as in the paper, and four (71 to 74) to match the panel's four calls. Also with ties ordered by rule count, as Lite does.
- **Judge:** unadapted Qwen3-8B, yes/no, no reference answer.

**Comparisons at half review, primary label:** (a) token probability minus Lite, (b) four-sample self-consistency with rule-count ties minus Lite, (c) both minus BiLNEF-33. English first, then mixed. Then average precision, 25% and 75% review, and the strict, scale-marker and EM labels. 2,000 source-group bootstrap draws, seed 241226. No baseline is dropped or tuned after scoring. A combination of signals is not tested here.

## Amendment, 2026-12-24T13:01:15Z, after scoring the first samples

Each sampling pass used one seed for all questions, so every question received the same random draws. Disagreement with the archived answer was 29% to 35% for three seeds and 43% for seed 72. Samples were therefore correlated across questions, which the bootstrap does not show. Four new passes give each question its own seed (derived from the pass number and row_id). These replace the shared-seed samples as the main self-consistency result. Both versions are reported. The paper's FinanceBench self-consistency baseline has the same flaw.

## Second amendment, 2026-12-24T13:47:15Z, before computing the combinations below

The paper now asks what extra model calls add and where the readable checks help. Three fixed combinations are added on the main cohort and on FinanceBench. Each is the plain average of two within-batch percentile ranks (ties get their mean rank), with no weights and no tuning.

- Token probability + rule count, against token probability alone.
- Token probability + panel disagreement, against token probability alone.
- Four-sample self-consistency + panel disagreement, against self-consistency alone.

Also compared with paired intervals: panel with rule-count ties against panel alone, and self-consistency with rule-count ties against self-consistency alone. All are reported whatever they show.

## Third note, 2026-12-24T13:50:14Z, after seeing the combinations

Token probability + panel gave the lowest unchecked mismatch on the main cohort. Two contrasts were added after that: this combination against Lite and against BiLNEF-33, and token probability averaged with the single Qwen3-14B vote. They are post hoc and labelled so.
