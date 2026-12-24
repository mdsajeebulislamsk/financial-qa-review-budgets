# FinanceBench rerun with complete evidence

Written 2026-12-24T12:30:06Z, before any generation in this rerun. **Exploratory.** The first run and its labels have been seen, so this cannot confirm anything.

**Why.** The archived selector joins all lines before splitting sentences. A table then becomes one "sentence", and any sentence over 700 tokens is dropped. In the first run 19 of 150 questions had no evidence and 32 had under 100 characters. The automatic label also marked many correct short answers as wrong.

**One change to the inputs.** Every model receives the complete supplied evidence passage. No sentence selection. The saved tokenizer's 1,024-token cut is switched off for these prompts. Questions, models, prompts, greedy decoding, 192-token limit, panel votes, rule count, forest settings and training rows stay as they were. Context per slot is raised to 4,096 tokens to fit.

**Labels.**
1. Main: two human raters working separately from scores and from each other, with a third for conflicts. Only this label can support a claim.
2. The original automatic rule, for comparison with the first run.
3. A mechanical core-answer rule, fixed here. Correct if the original rule accepts, or the answer starts with yes/no and the reference starts with the same word, or (when the answer has no digits) every item in the answer appears in the reference after normalization. It ignores the quality of explanations and is only a stopgap.

**Comparisons at half review, in this order.** (a) Lite minus rule count. (b) BiLNEF-33 minus rule count. (c) BiLNEF-33 minus Lite. Also panel only, 32 features refitted, Qwen3-14B vote plus rule count, two-sample self-consistency, token probability and the local judge. Average precision, and 25% and 75% review, are secondary. 2,000 company bootstrap draws, seed 241226. All results are reported whichever way they fall.

## Notes added after the run

- The counts under "Why" (19 with no evidence, 32 under 100 characters) came from the `evidence_len` feature. That feature uses its own 1,600-character selector, not the passage placed in the prompt. `Review/redteam2/evidence_loss.py` now measures the prompt itself.
- The archived feature code therefore still uses its own selector in this rerun, as the plan's frozen settings imply. "BiLNEF-33, seen evidence" recomputes the three evidence features from the passage the model saw. It was added after the results were seen.

## Amendment, 2026-12-24T13:46:42Z

The self-consistency samples used one seed for all questions, which ties the samples together. Four new passes give each question its own seed, exactly as in Review/main_baselines_plan.md. They replace the shared-seed samples.

## Amendment, 25 December 2026, after all other results were known

Independent human ratings were not obtained. A generative AI tool drafted verdicts for the 150 answers, and two volunteers checked and in places changed them. These are reported as a secondary label (`checked_wrong`), not as the main label planned above. An answer is correct only if both final sheets say Correct. `checked_clear` leaves out items with an undecided verdict or a conflict on that rule. No screen was changed after scoring.
