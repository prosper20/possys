# POSSYS — AI Credit-Scoring System from POS Transaction Data for Nigerian MSMEs

Companion implementation for the M.IT research project *"An AI Credit-Scoring
System Using Point-of-Sale Transaction Data for Micro, Small and Medium
Enterprises in Nigeria"* (Miva Open University).

![POSSYS assessment: approved merchant with reason codes](screenshots/03_healthy_decision.png)

**Stack:** Python 3.13 · LightGBM · scikit-learn · SHAP · pandas · Streamlit · Plotly · SQLite · pytest

## What it does

A loan officer (or demo user) uploads a merchant's POS transaction history as
CSV. The system then:

1. **Validates** the file row by row and removes duplicates (FR-01, FR-02)
2. **Gates** the application: enough history? (FR-03) a real merchant rather
   than an agency-banking terminal? (FR-04)
3. **Computes** the nine contract features of Table 3.4 — the same code used
   to train the model (FR-05)
4. **Flags** manipulation: application-month sales spikes, round-amount
   padding, self-transfer loops (FR-06)
5. **Scores** probability of default with a monotone-constrained, calibrated
   LightGBM trained on the Berka/PKDD 1999 loan outcomes (FR-07); POS scores
   are labelled *illustrative* and out-of-support inputs are clamped
6. **Sizes** the loan from median monthly net sales (FR-10)
7. **Decides** approve / refer / decline under a 5:1 cost threshold with a
   refer band (FR-08, FR-09), with plain-language SHAP reason codes (FR-11)
8. **Records** every step in an append-only audit store (FR-13)

## Screenshots

| Upload and validate POS history | Decision with reason codes |
| --- | --- |
| ![Loaded merchant](screenshots/02_healthy_loaded.png) | ![Explanation](screenshots/04_healthy_explain.png) |
| **Anti-gaming flags send a merchant to review** | **Agency-banking terminal rejected as out of scope** |
| ![Gamed merchant referred](screenshots/06_gamed_review.png) | ![Agent out of scope](screenshots/07_agent_out_of_scope.png) |
| **Append-only decision log and audit trail** | **Model performance (nested CV)** |
| ![Decision log](screenshots/09_decision_log.png) | ![Model performance](screenshots/11_model_performance.png) |

All merchants shown are synthetic demo personas. More screens in [`screenshots/`](screenshots/).

## Model evaluation

| ROC / PR curves (E1) | Grouped SHAP importance |
| --- | --- |
| ![ROC and PR curves](figures/ch5/fig5_1_roc_pr_e1.png) | ![SHAP importance](figures/ch5/fig5_4_shap_importance_e1.png) |

Calibration, cost-threshold and robustness results are in [`figures/ch5/`](figures/ch5/) and
[`results/ch5/`](results/ch5/).

## Layout

```
config/config.yaml          all assumed parameters (Tables 3.2/3.3/3.6/3.7)
src/features/contract.py    shared feature contract + monotonicity priors
src/features/engine.py      sufficiency gate, agent gate, anti-gaming flags
src/ingest/posfile.py       CSV validation & idempotent ingestion
src/ingest/berka.py         Berka adapter -> E1 analytics base table
src/models/train_e1.py      Experiment E1 (nested CV, calibration, threshold)
src/models/registry.py      versioned model registry + support guardrail
src/affordability/engine.py loan sizing (Section 3.4.4)
src/explain/reasons.py      grouped SHAP -> reason-code dictionary
src/decide/engine.py        decision policy + end-to-end pipeline
src/store/db.py             SQLite decisions + audit trail
src/ui/app.py               Streamlit front end
scripts/make_demo_data.py   five synthetic Nigerian merchant personas
tests/                      acceptance tests (FR-01..FR-13)
```

## Run it

```bash
pip install -r requirements.txt
python src/ingest/berka.py          # build the E1 table (needs data/berka)
python src/models/train_e1.py       # train & register the model (~35 min)
python scripts/make_demo_data.py    # synthesise demo merchants
streamlit run src/ui/app.py         # open the app
pytest -q                           # acceptance tests
```

Berka data: https://github.com/jlacko/berka-dataset (place the `.asc` files
in `data/berka/`).

The registered models (`registry/`), evaluation results (`results/`) and demo
merchants (`data/demo/`) are committed, so the app runs straight from a clone
without retraining: `./run_app.sh` on Ubuntu/WSL, or
`streamlit run src/ui/app.py` in any Python 3.13 environment.

## Deploy

**Streamlit Community Cloud (recommended):** sign in at share.streamlit.io with
GitHub → *Create app* → choose this repository, branch `main`, main file
`src/ui/app.py`, and Python 3.13 under *Advanced settings* → *Deploy*.

**Render:** *New* → *Blueprint* → select this repository; `render.yaml`
configures the service. The free plan sleeps after inactivity (first load
takes about a minute) and its disk is temporary, so the decision log and
consent records reset whenever the service restarts.

A new deployment generates its own identity salt (`data/.identity_salt`) and
seeds the synthetic demo consents on first start. It is a demonstrator: enter
only synthetic BVN/NIN values, never real ones.

## Author

Bobson Prosper Paebi · [GitHub](https://github.com/prosper20) · [Portfolio](https://bubstack-dev.vercel.app)
