**Supplementary Table S11. BED re-implementation under the answers of the official rules and with the stop conditions exchanged, on the test set (134,529 patients)**

| Method | Answers | Stop | Accuracy, % (95% CI) | Evidence collected, mean (95% CI) | Accuracy after 30 questions, % |
|---|---|---|---|---|---|
| BED re-implementation | BED simulator | Utility below 0.01 | 99.47 (99.43–99.51) | 5.48 (5.45–5.50) | 99.71 |
| BED re-implementation | Official; "no" with BED's negative formula | Utility below 0.01 | 63.17 (62.91–63.43) | 7.06 (7.02–7.10) | 57.26 |
| BED re-implementation | Official; "no" as the default value | Utility below 0.01 | 99.23 (99.18–99.28) | 5.60 (5.58–5.62) | 99.67 |
| BED re-implementation | Official; "no" without information | Utility below 0.01 | 99.57 (99.54–99.61) | 7.13 (7.10–7.16) | 99.65 |
| BED re-implementation | Official; "no" as the default value, utilities included | Utility below 0.01 | 99.22 (99.17–99.27) | 5.11 (5.09–5.13) | 99.67 |
| BED re-implementation | BED simulator | Posterior 0.99 | 98.43 (98.37–98.50) | 5.59 (5.56–5.61) | 99.71 |
| P2, answer values | Official | Posterior 0.99 | 99.30 (99.26–99.35) | 5.10 (5.07–5.12) | 99.63 |
| P2, answer values | Official | Information gain below 0.01 nats | 99.42 (99.38–99.46) | 5.15 (5.13–5.17) | 99.63 |
| P2, answer values and record status | Official and record status | Posterior 0.99 | 99.39 (99.34–99.43) | 4.81 (4.79–4.83) | 99.72 |
| P2, answer values and record status | Official and record status | Information gain below 0.01 nats | 99.58 (99.55–99.62) | 4.77 (4.75–4.78) | 99.72 |

| First method | Second method | Accuracy difference at the stop, percentage points (95% CI) | Difference in evidence collected (95% CI) |
|---|---|---|---|
| BED re-implementation (Official; "no" with BED's negative formula; utility below 0.01) | BED re-implementation (BED simulator; utility below 0.01) | −36.30 (−36.55 to −36.04) | +1.58 (+1.55 to +1.61) |
| BED re-implementation (Official; "no" as the default value; utility below 0.01) | BED re-implementation (BED simulator; utility below 0.01) | −0.24 (−0.27 to −0.20) | +0.13 (+0.11 to +0.14) |
| BED re-implementation (Official; "no" without information; utility below 0.01) | BED re-implementation (BED simulator; utility below 0.01) | +0.10 (+0.08 to +0.13) | +1.65 (+1.63 to +1.67) |
| BED re-implementation (Official; "no" as the default value, utilities included; utility below 0.01) | BED re-implementation (BED simulator; utility below 0.01) | −0.25 (−0.28 to −0.21) | −0.36 (−0.37 to −0.35) |
| BED re-implementation (Official; "no" with BED's negative formula; utility below 0.01) | P2, answer values (Official; posterior 0.99) | −36.13 (−36.39 to −35.89) | +1.96 (+1.92 to +2.00) |
| BED re-implementation (Official; "no" as the default value; utility below 0.01) | P2, answer values (Official; posterior 0.99) | −0.07 (−0.11 to −0.04) | +0.50 (+0.48 to +0.52) |
| BED re-implementation (Official; "no" without information; utility below 0.01) | P2, answer values (Official; posterior 0.99) | +0.27 (+0.23 to +0.31) | +2.03 (+2.00 to +2.06) |
| BED re-implementation (Official; "no" as the default value, utilities included; utility below 0.01) | P2, answer values (Official; posterior 0.99) | −0.08 (−0.12 to −0.05) | +0.01 (0.00 to +0.03) |
| BED re-implementation (BED simulator; posterior 0.99) | BED re-implementation (BED simulator; utility below 0.01) | −1.04 (−1.09 to −0.98) | +0.11 (+0.09 to +0.13) |
| BED re-implementation (BED simulator; posterior 0.99) | P2, answer values (Official; posterior 0.99) | −0.87 (−0.94 to −0.80) | +0.49 (+0.47 to +0.50) |
| BED re-implementation (BED simulator; posterior 0.99) | P2, answer values and record status (Official and record status; posterior 0.99) | −0.95 (−1.01 to −0.90) | +0.78 (+0.76 to +0.79) |
| BED re-implementation (BED simulator; utility below 0.01) | P2, answer values (Official; information gain below 0.01 nats) | +0.05 (+0.01 to +0.08) | +0.33 (+0.31 to +0.34) |
| BED re-implementation (BED simulator; utility below 0.01) | P2, answer values and record status (Official and record status; information gain below 0.01 nats) | −0.11 (−0.13 to −0.09) | +0.71 (+0.70 to +0.72) |
| BED re-implementation (Official; "no" as the default value, utilities included; utility below 0.01) | P2, answer values (Official; information gain below 0.01 nats) | −0.20 (−0.23 to −0.17) | −0.04 (−0.05 to −0.03) |

CI, confidence interval; P2, frequency-based method; BED, Bayesian experimental design.

Official answers: a binary evidence is positive when recorded, a categorical or multi-choice evidence when recorded with a value other than its default; nothing is filled in from the true disease. The first three rules differ only in the likelihood of a "no" to a categorical or multi-choice evidence: BED's own negative formula; the share of the default value in the training patients of each disease that has the evidence, and 1 for the others; or 1 for every disease. The fourth uses the second rule and also chooses questions with it. Record status: whether the patient record holds a categorical or multi-choice evidence with any value. Question choice does not depend on the stop. The lower part gives the first method minus the second on the same patients; differences were computed before rounding.
