# Bank Model Build Brief

**Project:** Binary classification — will a bank client subscribe to a term deposit?
**Metric:** ROC-AUC on predicted probabilities
**Deliverable:** `bank_classification.ipynb` (103 cells, verified end-to-end)

A ready-to-paste LLM prompt, hardened by an actual build. Every trap listed here cost a
failed run or a measurable fraction of AUC before it went into the prompt. The session
record that produced it follows.

**Companion files**

| File | Purpose |
|---|---|
| `prompt_v2.txt` | The prompt alone, plain text, ready to paste |
| `bank_classification.ipynb` | The pipeline it describes |
| `prompt.txt` | The original brief (RTF), preserved below |

---

## 1. The prompt

The full text lives in **[`prompt_v2.txt`](prompt_v2.txt)** — paste it into a fresh LLM
session with no other context. It is self-contained.

Its structure:

| Part | Covers |
|---|---|
| Role & objective | Task, target, metric, output shape |
| Data | File sizes, and the verified facts to assert on load |
| Req. 1 — Validation | Shared folds, nested OOF target encoding, what may be fitted where |
| Req. 2 — Leakage audit | Duplicates, univariate AUC, row-order, adversarial validation, the `duration` caveat |
| Req. 3 — Feature engineering | Financial ratios, the `pdays` sentinel, frequency encoding, group aggregates |
| Req. 4 — Models | Three GBDTs on one harness, native categoricals, Optuna with a tuning guard |
| Req. 5 — Ensembling | Weighted rank averaging, cross-validated meta-learner, correlation reporting |
| Req. 6 — Calibration | Why monotone calibration cannot help AUC, and how isotonic actively hurts |
| Req. 7 — Submission | Exact `id,y` format plus seven assertions |
| Req. 8 — Inference path | Persist transforms with models; round-trip test to 1e-9 |
| Req. 9 — Original UCI data | Five rules for augmenting without inflating CV |
| Environment notes | pandas 3.0 and macOS `libomp` gotchas |
| Acceptance criteria | Seven checkable conditions the output must satisfy |

---

## 2. What this adds to the original prompt

The original six-section architecture was sound and survives intact. These are the
additions, each traceable to something that went wrong or was measured during the build.

| Addition | Why it is there |
|---|---|
| **Verified data facts** | Stops the model inventing plausible-but-wrong assumptions. There are no NaNs here — missingness hides as `"unknown"` and `-1`, so a model told to "handle missing values" finds none and does nothing. |
| **Acceptance criteria** | The biggest upgrade. Turns "write good code" into checkable conditions, so output can be audited rather than trusted. |
| **Inference path (req. 8)** | Absent from the original entirely. A pipeline that only scores `test.csv` cannot score a customer next week — transforms must be persisted with the models. |
| **Calibration corrected (req. 6)** | The original said to calibrate "if needed". Measured: isotonic on a rank blend collapsed 250,000 predictions into 270 levels and *cost* 0.0002 AUC. |
| **Tuning guard** | The tuned LightGBM scored *worse* than baseline (−0.00063). Code assuming tuning helps would have shipped the weaker model. |
| **Correlation reporting** | The three GBDTs correlated above 0.99, so the ensemble gained +0.00004 over LightGBM alone. Worth knowing before spending hours on blend weights. |
| **Environment notes** | Two failures that cost real time: the pandas 3.0 `groupby.apply` change, and macOS LightGBM needing `libomp`. |
| **FAST_MODE** | A notebook nobody can run end-to-end in one sitting does not get reviewed. |

---

## 3. What the build actually found

Seven things not knowable from the dataset description, in rough order of what they would
have cost to miss.

### 3.1 No covariate shift at all
Adversarial validation scored **0.4989** — a model built purely to tell training rows from
test rows performed at chance. Plain `StratifiedKFold` is valid and CV scores transfer to
the leaderboard. No importance weighting needed.

### 3.2 The three boosters are nearly the same model
OOF correlation above 0.99. The blend reached 0.96836 against LightGBM's 0.96832 alone — a
gain of 0.00004, which is noise. Real ensemble headroom needs a non-GBDT member, not a
fourth tree model.

### 3.3 Isotonic calibration destroys AUC through ties
It is a step function, so 250,000 predictions collapsed onto 270 distinct levels and the
score fell from 0.96836 to 0.96813. Monotone calibration is often described as
"AUC-neutral"; on ranked outputs it is not.

### 3.4 Tuning lost to sensible defaults
The tuned LightGBM came in at 0.96769 against a 0.96832 baseline. The pipeline detects this
and drops the tuned model automatically — which is why the guard is a hard requirement.

### 3.5 Rank averages are not probabilities
A rank-averaged blend is uniform on [0,1] with a mean near 0.5, against a true base rate of
12%. It scores correctly under AUC but fails any sanity check written for probabilities — a
subtle trap when the same file feeds both a leaderboard and a business process.

### 3.6 CatBoost costs 2.5× the time for the lowest score
169 seconds against LightGBM's 72, for 0.96605 against 0.96832. It still earns its place in
the blend on decorrelation grounds, but it is the first thing to drop under a time budget.

### 3.7 The dataset is small enough to stop optimising
LightGBM trains 500 rounds on 600,000 rows in **6.7 seconds**. Full-data runs are
affordable, so any argument for subsampling is about reviewer patience, not compute.

---

## 4. Final scores

Five-fold cross-validation, 200,000 training rows, all models on identical folds.

| Model | OOF AUC | Time | Note |
|---|---|---|---|
| LightGBM | 0.96832 | 72s | best single model |
| XGBoost | 0.96764 | 66s | — |
| CatBoost | 0.96605 | 169s | slowest, weakest, still decorrelates |
| LightGBM (tuned) | 0.96769 | 81s | auto-dropped, lost to baseline |
| Logistic stack | 0.96835 | — | — |
| **Weighted rank average** | **0.96836** | — | **selected for submission** |

Supporting numbers:

- Adversarial validation AUC: **0.4989** (no train/test shift)
- Fold-to-fold spread: **±0.0009**
- Inference round-trip agreement: **0.000e+00** (exact)
- Scoring throughput: 250,000 rows in 11s (~22,800 rows/sec)

> **Read the headline number with one caveat.** The score leans heavily on `duration`, the
> call length — known only after the call ends, so unusable for deciding who to ring.
> Legitimate for the competition, misleading as a claim about production value. The notebook
> carries a `DROP_DURATION` switch to measure the honest gap.

---

## 5. Session record

What was asked, and what came out of it, in order.

| Asked | Delivered |
|---|---|
| Create and activate a `.venv`, then set up the notebook | Virtual environment on Python 3.12 (not the system 3.14 — better ML wheel coverage), `libomp` installed for LightGBM, ten packages verified, Jupyter kernel registered as **Python (bank-clf)** |
| "Setup notebook means I want `.ipynb`" | Switched from a generator script to writing the notebook file directly |
| Read `prompt.txt` and follow it | Full six-section pipeline built to the brief; smoke-tested on 40,000 rows before committing |
| "What is this command?" | Explained before running — patch script plus read-only validation |
| How do I know it is trained, and how do I score new data? | Found the gap: no inference path existed. Added Section 7 — persisted bundle, `predict_new()`, and a round-trip test asserting agreement to 1e-9 |
| Steps for a non-coder to demo it | Six-step runbook with expected on-screen output, three proof points, and troubleshooting |
| Section 7 is not visible | Diagnosed as a stale VS Code buffer, not a missing section — the file had 97 cells on disk |
| Score all test data in §7.4 | Added full 250,000-row scoring through the saved model, with call-list analysis |
| Output must be `id,y` format | `test_scored.csv` rewritten to the exact submission format, with the same seven assertions Section 6 applies |
| Give a prompt for my enterprise LLM, plus a doc of this session | `prompt_v2.txt` and this document |

### Bugs found and fixed during the build

| Bug | Symptom |
|---|---|
| pandas 3.0 `groupby.apply` | Grouping column no longer passed through, silently dropping `y`; surfaced later as an unrelated `KeyError` |
| Rank blend submitted as probabilities | Uniform on [0,1], mean 0.5 against a 12% base rate — would have failed the submission sanity check |
| Chart colours | Crashed when a fourth model entered the results table |
| Missing cell IDs | Hand-written notebook JSON was invalid under nbformat 4.5 |
| Isotonic default | Shipped tie-collapsed predictions, costing 0.0002 AUC on the stated metric |

---

## 6. Files produced

| File | Contents |
|---|---|
| `bank_classification.ipynb` | The pipeline — 103 cells, Sections 0–7 |
| `submission.csv` | 250,000 rows, `id,y` — the three-model blend. **Submit this one.** |
| `test_scored.csv` | 250,000 rows, `id,y` — same format, from the saved bundle |
| `artifacts/inference_bundle.joblib` | Models plus every transform needed to score new rows |
| `artifacts/run_summary.json` | All scores and settings from the run |
| `artifacts/oof_*.npy`, `test_*.npy` | Per-model prediction vectors, for blending across sessions |
| `requirements.txt` | Pinned package versions |
| `prompt_v2.txt` | The hardened prompt |

**Environment:** Python 3.12 in `.venv`, Jupyter kernel `Python (bank-clf)`.
System dependency: `brew install libomp` (required by LightGBM on macOS).

---

## 7. Where the remaining accuracy is

In rough order of expected return:

1. **Add a non-GBDT model.** The three boosters correlate above 0.99 — that is why the blend
   gains almost nothing. A neural net or a well-regularised linear model brings genuinely
   different errors to the stack.
2. **Seed-bag each member.** Re-run over 3–5 seeds and average within model before blending.
   Reliably worth ~0.0003–0.001 AUC and costs only compute.
3. **Run on full data.** Current figures use 200,000 of 750,000 rows.
4. **Tune XGBoost and CatBoost.** Only LightGBM has an Optuna objective wired up.
5. **Target-encode interaction keys** (`job × education`, `month × poutcome`) rather than
   single columns.

---

## Appendix — the original brief, preserved

`prompt.txt` as written, kept verbatim for the record. The prompt in `prompt_v2.txt`
supersedes it.

```text
You are a Lead Machine Learning Engineer and Kaggle Grandmaster with 15+ years of experience
building state-of-the-art tabular ML models in production and competitive environments.

### CONTEXT & GOAL
I am participating in a tabular competition to predict whether a bank client will subscribe
to a term deposit (`y` = 1 or 0).
- Dataset: Bank Marketing Dataset (synthetic version generated from a deep learning model,
  similar to Kaggle Playground Series).
- Files: `train.csv`, `test.csv`, `sample_submission.csv`.
- Primary Metric: ROC-AUC Score (Predict probabilities for target `y`).
- Domain Context: Bank marketing call campaigns (features include demographic info,
  financial standing, campaign interaction history, economic indicators).

### REQUIRED ARCHITECTURE & INSTRUCTIONS

Generate an end-to-end, modular, production-grade Python script using `scikit-learn`,
`LightGBM`, `XGBoost`, `CatBoost`, and `Optuna`. Walk me through each section step-by-step
with clean code and inline technical commentary.

#### SECTION 1: Exploratory Data Analysis (EDA) & Leakage Auditing
1. Conduct an automated data sanity check (missing values, data types, class imbalance ratio).
2. Check for synthetic artifacts: identify duplicate rows, potential target leakage, or
   train/test distribution shifts (Covariate Shift).
3. Outline a clear strategy to merge/leverage the original UCI Bank Marketing Dataset to
   augment training without over-fitting to the synthetic distribution.

#### SECTION 2: Advanced Tabular Feature Engineering
1. Financial Ratios & Interaction Features: financial health indices (e.g. `balance` vs
   `housing`/`loan` status, age-to-balance ratios).
2. Campaign Interaction History: ratios of `pdays`, `previous`, and `campaign` contact
   counts. Handle `-1` sentinel values in `pdays` correctly.
3. Categorical Encodings: Target Encoding (strictly inside Out-Of-Fold CV splits),
   High-Cardinality Frequency Encoding, and One-Hot Encoding where appropriate.
4. Aggregated Group Statistics: group numerical features by key categoricals (e.g. mean/std
   of `balance` grouped by `job` and `education`).

#### SECTION 3: Robust Validation Strategy
1. Implement a 5-Fold Stratified K-Fold Cross-Validation strategy (`StratifiedKFold`).
2. Ensure strict OOF pipeline execution so that zero target leakage occurs during scaling,
   encoding, or feature selection.
3. Compute and track both fold-level and overall OOF ROC-AUC scores.

#### SECTION 4: Multi-Model Baseline & Hyperparameter Optimization
Build 3 distinct GBDT models: LightGBM, XGBoost, CatBoost.
Provide an Optuna tuning script configured to optimize hyperparameters (learning rate, max
depth, subsample, colsample_bytree, l1/l2 regularization) for ROC-AUC on OOF predictions.

#### SECTION 5: Model Ensembling, Stacking, & Post-Processing
1. Blending/Rank Averaging across the three models.
2. Meta-Learner Stacking: Ridge or Logistic Regression on OOF probability predictions.
3. Probability Calibration using `IsotonicRegression` or `CalibratedClassifierCV` if needed.

#### SECTION 6: Submission Generation & Edge Case Verification
1. Output final test predictions formatted precisely according to `sample_submission.csv`.
2. Sanity checks: verify shape matches `test.csv`, check for `NaN`/`Null` or infinite
   probabilities, confirm probabilities fall strictly between `[0.0, 1.0]`.

### OUTPUT REQUIREMENTS
- Provide complete, runnable, production-ready Python code.
- Avoid pseudocode or placeholder comments like `# do feature engineering here`.
- Structurally break down code blocks by pipeline stage.
```
