**Supplementary Table S11. BED re-implementation under the answers of the official rules and with the stop conditions exchanged, on the validation set (132,448 patients)**

| Method | Answers | Stop | Accuracy, % (95% CI) | Evidence collected, mean (95% CI) | Accuracy after 30 questions, % |
|---|---|---|---|---|---|
| BED re-implementation | BED simulator | Utility below 0.01 | 99.44 (99.40–99.48) | 5.48 (5.46–5.50) | 99.66 |
| BED re-implementation | Official; "no" with BED's negative formula | Utility below 0.01 | 57.67 (57.41–57.94) | 8.46 (8.42–8.51) | 52.05 |
| BED re-implementation | Official; "no" as the default value | Utility below 0.01 | 99.19 (99.14–99.24) | 5.61 (5.59–5.63) | 99.64 |
| BED re-implementation | Official; "no" without information | Utility below 0.01 | 99.53 (99.50–99.57) | 7.13 (7.10–7.17) | 99.62 |
| BED re-implementation | BED simulator | Posterior 0.99 | 98.36 (98.29–98.42) | 5.60 (5.57–5.62) | 99.66 |
| P2, answer values | Official | Posterior 0.99 | 99.26 (99.22–99.31) | 5.10 (5.07–5.12) | 99.61 |
| P2, answer values | Official | Information gain below 0.01 nats | 99.38 (99.34–99.42) | 5.15 (5.13–5.16) | 99.61 |
| P2, answer values and record status | Official and record status | Posterior 0.99 | 99.36 (99.32–99.40) | 4.79 (4.77–4.82) | 99.68 |
| P2, answer values and record status | Official and record status | Information gain below 0.01 nats | 99.57 (99.53–99.60) | 4.75 (4.74–4.77) | 99.68 |

| First method | Second method | Accuracy difference at the stop, percentage points (95% CI) | Difference in evidence collected (95% CI) |
|---|---|---|---|
| BED re-implementation (Official; "no" with BED's negative formula; utility below 0.01) | BED re-implementation (BED simulator; utility below 0.01) | −41.77 (−42.04 to −41.51) | +2.99 (+2.95 to +3.03) |
| BED re-implementation (Official; "no" as the default value; utility below 0.01) | BED re-implementation (BED simulator; utility below 0.01) | −0.25 (−0.28 to −0.22) | +0.14 (+0.12 to +0.15) |
| BED re-implementation (Official; "no" without information; utility below 0.01) | BED re-implementation (BED simulator; utility below 0.01) | +0.09 (+0.07 to +0.12) | +1.66 (+1.64 to +1.68) |
| BED re-implementation (Official; "no" with BED's negative formula; utility below 0.01) | P2, answer values (Official; posterior 0.99) | −41.59 (−41.86 to −41.33) | +3.37 (+3.32 to +3.41) |
| BED re-implementation (Official; "no" as the default value; utility below 0.01) | P2, answer values (Official; posterior 0.99) | −0.07 (−0.10 to −0.04) | +0.52 (+0.50 to +0.54) |
| BED re-implementation (Official; "no" without information; utility below 0.01) | P2, answer values (Official; posterior 0.99) | +0.27 (+0.24 to +0.31) | +2.04 (+2.01 to +2.07) |
| BED re-implementation (BED simulator; posterior 0.99) | BED re-implementation (BED simulator; utility below 0.01) | −1.09 (−1.14 to −1.03) | +0.12 (+0.10 to +0.13) |
| BED re-implementation (BED simulator; posterior 0.99) | P2, answer values (Official; posterior 0.99) | −0.91 (−0.97 to −0.85) | +0.50 (+0.48 to +0.51) |
| BED re-implementation (BED simulator; posterior 0.99) | P2, answer values and record status (Official and record status; posterior 0.99) | −1.01 (−1.06 to −0.95) | +0.80 (+0.79 to +0.82) |
| BED re-implementation (BED simulator; utility below 0.01) | P2, answer values (Official; information gain below 0.01 nats) | +0.06 (+0.02 to +0.10) | +0.33 (+0.32 to +0.35) |
| BED re-implementation (BED simulator; utility below 0.01) | P2, answer values and record status (Official and record status; information gain below 0.01 nats) | −0.13 (−0.15 to −0.10) | +0.72 (+0.71 to +0.74) |

CI, confidence interval; P2, frequency-based method; BED, Bayesian experimental design.

Official answers: a binary evidence is positive when recorded, a categorical or multi-choice evidence when recorded with a value other than its default; nothing is filled in from the true disease. The three rules differ only in the likelihood of a "no" to a categorical or multi-choice evidence: BED's own negative formula; the share of the default value in the training patients of each disease that has the evidence, and 1 for the others; or 1 for every disease. Record status: whether the patient record holds a categorical or multi-choice evidence with any value. With BED's negative formula the probabilities of all diseases became 0 in 7,072 patients, counted as wrong. Question choice does not depend on the stop. The lower part gives the first method minus the second on the same patients; differences were computed before rounding.
