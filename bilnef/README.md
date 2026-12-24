# BiLNEF

Derived data and analysis code for "BiLNEF: Screening LLM answers to bilingual English–Bengali financial questions with interpretable features".

## Run

Python 3.12. No model weights, API keys or network access are needed.

~~~sh
pip install -r requirements.txt
python RUN.py
~~~

This takes about half a minute and rewrites the tables and figures in `results/`.

## Data

| File | Content |
|---|---|
| `history.csv.gz` | 300 earlier answers used to fit the forests |
| `test.csv.gz` | 818 English and 182 mixed questions, one row per question and model |
| `all_models.csv.gz` | 10,000 answers from ten models, with panel votes. A model has no vote on itself |
| `external.csv.gz` | 150 FinanceBench answers, rerun with complete passages |
| `external_first.csv.gz` | First FinanceBench run |
| `single_model.csv.gz`, `external_single.csv.gz` | Token probability, repeated samples and model judge |
| `evidence_share.csv.gz` | Share of the report text that reached each prompt |
| `matched.csv.gz` | Scoring diagnostics on TAT-QA |
| `checked_ratings.csv` | Paired verdict counts for the two FinanceBench raters |
| `aggregate.csv` | Counts from an earlier 300-answer specialist record, not used in the results |
| `timings.csv`, `runtime.csv` | Measured generation time |

`row_id` identifies a prompt and `group` the source used for resampling. `vote0` to `vote3` are 1 when SmolLM2, Phi, Qwen3-8B or Qwen3-14B disagrees with the screened answer. `NLL` is the mean negative log probability from a repeat pass. `s1` to `s4` are 1 when a repeated sample differs. Files with `_plan` in the name, and `plan.md`, are the dated analysis plans with their amendments.

## Error labels

- `wrong`: primary automatic label. `strict_wrong` and `scale_wrong` are stricter versions. `tat_em` is 1 for a TAT-QA exact match.
- `form_wrong`: form-tolerant label, defined in `labels.py`. It accepts the right value written in another form.
- `core_wrong`: core-answer label for FinanceBench.
- `checked_wrong`: secondary human label for the 150 FinanceBench rerun answers. The authors report that the two volunteers worked independently. An answer counts as correct only if both raters marked it correct (68 answers). All other answers count as wrong (82). No third rater adjudicated disagreements.
- `checked_clear`: the same rule after excluding the seven answers for which at least one rater selected “Cannot decide”. The field names are unchanged for compatibility. See the [rerun plan and correction](external_v2_plan.md).

## Code

`screen.py` compares the screens, `models.py` compares ten models and the two question forms, `review.py` holds the shared functions, `rules.py` computes the rule count from a question, report and answer, `scoring.py` tests the scoring rules and `plots.py` draws the figures. The Bengali font is under the license in `fonts/`.

Model responses, report passages and individual rating sheets are not included. Get the source questions from FinQA, TAT-QA and FinanceBench.
