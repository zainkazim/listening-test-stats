# Listening test statistics: headphone transparency in audio augmented reality

This is the statistical analysis pipeline from my M.Sc. thesis, *Investigating the Influence of Headphone Transparency on Perceptual Mismatch in Audio Augmented Reality* (TU Ilmenau, 2026).

## At a glance

```mermaid
flowchart LR
  G[make_synthetic_data.py] --> D[Made-up ratings]
  D --> R[run_all.py]
  R --> P[Python tests]
  R --> M[R models, if R is installed]
  P --> O[Tables and figures]
  M --> O
```

**Quick start:** run `make_synthetic_data.py`, then `run_all.py`. Setup: open “Running it” below.

## The study
- **Question:** in audio augmented reality, a virtual source is played over headphones in a real room. When the virtual reverberation doesn't match the room, does it matter whether the headphones are open or closed?
- **Listeners:** 36 in a between-groups design: 18 with open headphones, 18 with closed headphones (DT770). They sat in a real seminar room with head tracking.
- **Conditions:** 6 per listener. C1 is the measured room; C2 to C5 change the reverberation time to 0.4, 0.6, 1.4 and 1.8 s; C6 is the direct sound only.
- **Signals:** speech and saxophone, in two blocks, the second with distracting drums.
- **Questions:** 5, each rated on a 1–6 scale: externalization, source from the loudspeaker, sounds like the original room, integrates into the room, and liking.
- **Size:** 36 listeners × 24 trials × 5 questions = 4,320 ratings.
- **Main finding:** at long reverberation times, the closed-headphone group gave fewer high ratings for room match. The two headphones also differed in equalization and gain, so the difference can't be attributed to transparency alone.

<details><summary><b>Analysis design</b></summary>

- **Unit of analysis:** one mean per listener and condition, so trials from the same person are never treated as independent.
- **Rank-based tests:** the ratings are on an ordered 1–6 scale, so the tests are rank-based (Shapiro–Wilk rejected normality of the listener means in 35 of 84 cells, which agrees with that choice), with Bonferroni–Holm correction in fixed families (`docs/CORRECTION_FAMILIES.txt`).
- **Ordinal mixed models:** cumulative link mixed models (R `ordinal`) test the overall headphone × room interaction, which per-condition tests can't answer.
- **Evidence rule:** a statement is made only where a test supports it. "Not detected" never becomes "no difference". Equivalence is claimed only where a TOST test shows it.
- **Method sources:** `docs/METHOD_SOURCES.txt` lists where each test comes from, and which choices were my own.

| Step | Test | Answers |
|---|---|---|
| s01 | descriptive | ratings per condition and headphone |
| s02 | Wilcoxon, Kruskal–Wallis | do signal or drums matter; decides whether a question is split by signal |
| s11 (into `02_shapiro/`) | Shapiro–Wilk | normality check, and why rank tests are used |
| s03 | Friedman, then Wilcoxon vs C1, Holm | inside each headphone group: which conditions differ from the measured room |
| s04 | Kruskal–Wallis, Fisher exact, Holm | open vs closed at each condition |
| s05 | TOST (±0.5) | equivalence to the measured room |
| s06, s06b | subgroup refits | robustness: experience, gender, age and height |
| s07 | Wilcoxon signed rank | room questions vs source questions after a reverberation change |
| s08 | Holm across all tests | sensitivity: which differences survive global correction |
| s09 | leave-one-out (36 runs) | does a difference rest on a single listener |
| s12, s13 (R) | ordinal mixed model, likelihood-ratio test | overall headphone × room interaction and follow-up contrasts |
| s14 (R) | mixed logistic models at 3 cut points | the same question without the proportional-odds assumption |
| s15, s17 (R) | diagnostics and secondary tests | model vs change-score cells; signal and distractor effects |

</details>

<details><summary><b>Running it</b></summary>

The real ratings and participant details are personal data, so they aren't in this repository. A generator writes made-up data in the same format:
```
pip install numpy pandas scipy statsmodels matplotlib
python make_synthetic_data.py
python run_all.py        # Python steps; the R steps run too if Rscript is installed (packages: ordinal, lme4)
```
Results from the made-up data mean nothing; they only show that the pipeline runs end to end.

</details>

## Copyright
© 2026 Zain Ali. All rights reserved. The code is shared so it can be read. No license is granted to copy, modify or reuse it without written permission.
