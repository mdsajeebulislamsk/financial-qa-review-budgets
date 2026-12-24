# Ten models and a form-tolerant label

Written 25 December 2026, after all other results were known. **Exploratory and post hoc.**

The rule count and panel vote were first applied to ten models under the primary label. Lite then left clearly fewer unchecked mismatches than the rule count for nine models in English. A check of the rejected answers showed that the primary label is unfair to models that answer in sentences. It compares first numbers, so "$485.257 million" fails against a reference of 485257.

A second label was therefore written (`labels.py`). It accepts an answer if every reference number appears in it, allowing a missing sign, a factor of 1,000, one million or one billion, percent against fraction, and the rounding shown in either number up to 2%. References without numbers need 80% of their content words. An answer accepted by the primary label stays accepted.

A first version allowed any difference up to 0.5%. It was replaced by the rounding rule because it accepted a few wrong exact amounts. Both versions gave the same reading: a clear gain at half review for the same seven models and none for the three GPT-5.6 models. Panel votes and rule counts were not changed. Both labels are reported.
