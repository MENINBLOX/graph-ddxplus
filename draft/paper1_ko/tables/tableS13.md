**Supplementary Table S13. Where the rules of the interactive evaluation are stated**

| Rule | DDXPlus paper | Code | This study |
|---|---|---|---|
| The agent starts with age, sex and one initial evidence | Section 4.2; Appendix I.1 | Casande-RL, chloe/simulator/simulator.py, lines 1517–1535 | Same |
| At most 30 questions after the initial evidence; the evidence collected counts the initial evidence | Section 4.2; Appendix H, equation 7 | Casande-RL, chloe/simulator/simulator.py, lines 1421, 2155, 2493; run_configs/config1_eng.yaml, line 24 | Same |
| A binary evidence is positive when recorded | Not stated | Casande-RL, chloe/simulator/simulator.py, lines 2023–2026 | Same |
| A categorical evidence gives its value, a multi-choice evidence all its values | Appendix I.1 (record format) | Casande-RL, chloe/simulator/simulator.py, lines 2028–2058 | Same; BED's simulator gives the last value of a multi-choice evidence |
| An evidence not recorded, or recorded with its default value, is negative | Appendix I.1 (default value) | Casande-RL, chloe/simulator/simulator.py, lines 2031–2045 | Same; BED's simulator answers a recorded default value as positive and fills in the evidences of the true disease |
| Answers to sub-questions are not filled in from other answers | Not stated | Casande-RL, chloe/simulator/simulator.py, lines 1917–1972 fill them in | Same as the official rules; the filling rule is a sensitivity analysis |
| The same question is not asked again | Not stated | Masked by the agents (Casande-RL, run_configs/config1_eng.yaml, line 59) | Same |
| Accuracy for the true disease (GTPA@1) | Section 4.3; Appendix H | Not applicable | Ties share the score; the official formula is in Supplementary Table S2 |

DDXPlus paper: reference [@ddxplus]. Code: the Casande-RL repository at commit 5279013 [@casande_code], the code of the interactive agents evaluated on DDXPlus by its authors. The rules in rows 3 to 7 are stated only in this code.
