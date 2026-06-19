# Legal Notice Classifier — legal-classifier-lab-[studentID]

A multi-class text classifier that sorts short legal notices into one of three
categories — **A: Contract Dispute**, **B: Intellectual Property Claim**,
**C: Regulatory Compliance** — built for the *Programming For AI* end-term lab
(Spring 2026).

## Project description

Two off-the-shelf models (Logistic Regression and Multinomial Naive Bayes)
are each combined with two text representations (Bag-of-Words and TF-IDF),
giving 4 model/feature combinations. All four are trained and evaluated on
an 80/20 stratified split, the best combination is further tuned with a
hyperparameter sweep, and every run is logged to MLflow. See
`notebooks/legal_classifier.ipynb` for the full, executed walkthrough with
all rubric tasks (Part 1–5) addressed inline.

## Repository structure

```
legal-classifier-lab-[studentID]/
├── data/
│   ├── raw/legal_notices.csv      # original dataset
│   └── processed/                 # (reserved for cleaned exports if needed)
├── notebooks/
│   └── legal_classifier.ipynb     # main, fully executed notebook
├── src/
│   ├── preprocess.py               # reusable text cleaning pipeline
│   ├── features.py                 # BoW / TF-IDF vectorizer builders
│   ├── evaluate.py                 # metrics + confusion matrix plotting
│   └── run_pipeline.py             # headless script version of the notebook
├── config.json                     # all hyperparameters & random seed
├── requirements.txt                # pinned dependencies
├── mlflow.db / mlruns/             # MLflow tracking backend + artefacts
├── results/                        # charts, confusion matrices, CSVs
└── README.md
```

## Setup instructions (VS Code, step by step)

1. **Open the folder in VS Code:** `File → Open Folder…` → select
   `legal-classifier-lab-[studentID]/`.
2. **Create a virtual environment** (terminal inside VS Code, `` Ctrl+` ``):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Download the NLTK stopwords corpus once:**
   ```bash
   python3 -c "import nltk; nltk.download('stopwords')"
   ```
5. **Install the Jupyter extension** in VS Code (Extensions panel → search
   "Jupyter" → Install), then open
   `notebooks/legal_classifier.ipynb` and select the `.venv` kernel
   (top-right kernel picker).
6. **Run all cells:** `Run → Run All Cells`. Everything — EDA charts,
   training, evaluation, MLflow logging — happens in this one notebook.

## How to view the MLflow runs (for your screenshot)

After running the notebook at least once, launch the MLflow UI from the
terminal in the project root:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open the printed `http://127.0.0.1:5000` link in your browser. You should
see **9 runs** (4 base model/feature combinations + 5 hyperparameter-sweep
runs) under the `legal-notice-classification` experiment, each with logged
params, metrics, and a confusion-matrix artefact. **Take your own screenshot
of this page** — it has to come from your machine for the submission to be
genuine, and you'll be asked about it in the viva.

## Config file explanation (`config.json`)

| Key | Meaning |
|---|---|
| `random_seed` | Used everywhere a random_state is needed, for reproducibility |
| `test_size` | Fraction of data held out for testing (0.2 = 20%) |
| `max_features` | Vocabulary cap for both BoW and TF-IDF vectorisers |
| `model_1` | Logistic Regression name + hyperparameters (`C`, `max_iter`, `solver`) |
| `model_2` | Multinomial Naive Bayes name + hyperparameter (`alpha`) |
| `hyperparameter_experiment` | Which parameter (`C`) and which values to sweep in Part 3.3 |

## Results summary

See `results/model_comparison.csv` for the full 4-combination comparison
table and `results/hyperparameter_sweep.csv` for the `C` sweep. Confusion
matrix heatmaps for every run are saved as PNGs in `results/`.

## Before you submit — checklist

- [ ] Fill in `Task 5.3 — AI Usage Statement` in the notebook with your own
      honest 150–250 word reflection (a template/guidance is provided in the
      notebook cell — **do not submit it unedited**).
- [ ] Take your own MLflow UI screenshot (see above) and add it to your PDF
      report.
- [ ] Write the 1–2 page technical report (Part 5 reflections + AI Usage
      Statement + comparative table) and export it as a PDF.
- [ ] `git init`, commit after each Part (≥4 commits with descriptive
      messages), then push to a **public** GitHub repo named
      `legal-classifier-lab-[studentID]`.
- [ ] Be ready to explain and live-modify any function in `src/` during the
      viva — that's the whole point of building this yourself instead of
      copy-pasting.
