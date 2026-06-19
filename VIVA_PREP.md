# Step-by-Step Walkthrough & Viva Prep (read this like a tutorial)

You said you don't know this material at all — that's fine, this file
explains **what each piece does and why**, in plain language, in the order
you'll actually do things in VS Code. Read it once before the lab, then
keep it open during the viva.

---

## 0. The big picture in one paragraph

You have 600 short legal letters ("notices"), each already labelled A, B,
or C. You want to teach a program to read a *new* notice and guess its
label correctly. To do that you: (1) clean up the text, (2) turn the text
into numbers (computers can't read words), (3) show a model lots of
labelled examples so it learns patterns, (4) test it on examples it hasn't
seen, (5) measure how good it is, (6) try to make it better, (7) keep
records of every experiment.

That's it. Everything below is just "how" for each of those 7 steps.

---

## 1. Opening the project in VS Code

1. Open VS Code.
2. `File → Open Folder` → pick the `legal-classifier-lab-[studentID]` folder.
3. Open the built-in terminal: `` Ctrl+` `` (backtick).
4. Run these commands one at a time (copy-paste them):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   python3 -c "import nltk; nltk.download('stopwords')"
   ```
   - **What this does:** creates an isolated Python environment (`.venv`) so
     your project's libraries don't clash with anything else on your
     machine, then installs every library the project needs (pandas,
     scikit-learn, mlflow, etc.), then downloads a list of common English
     "filler" words (the, is, to, ...) used later in cleaning.
5. Install the **Jupyter** extension in VS Code (left sidebar → Extensions
   icon → search "Jupyter" → Install).
6. Open `notebooks/legal_classifier.ipynb`. Top-right, click the kernel
   picker and choose the `.venv` Python interpreter.
7. `Run → Run All Cells`. Watch it execute top to bottom.

If anything turns red (an error), read the last line of the error message —
it almost always tells you exactly what's wrong (e.g. a missing package).

---

## 2. What each file in `src/` actually does

- **`src/preprocess.py`** — cleans raw text. Computers/models work much
  better on clean, consistent text than on messy raw English. It removes
  HTML leftovers, lowercases everything, strips punctuation, splits into
  words, removes filler words, and shrinks words to their root form
  (e.g. "infringement" → "infring") so related words count as "the same"
  feature.
- **`src/features.py`** — turns cleaned text into numbers. Two ways:
  - **Bag-of-Words (BoW):** just counts how many times each word appears.
  - **TF-IDF:** also counts words, but down-weights words that appear in
    *every* document (like "notice") and up-weights words that are
    distinctive to a smaller set of documents (like "patent"). This
    usually gives a model better signal to work with.
- **`src/evaluate.py`** — once a model makes predictions, this file
  measures how good those predictions are (accuracy, precision, recall,
  F1) and draws a "confusion matrix" — a small grid showing exactly which
  classes get mixed up with which.

If asked in the viva "explain this function" — open the file, read the
docstring (the text in `"""..."""` right under the function name), and
explain it in your own words using the explanations above.

---

## 3. What's happening in the notebook, part by part

| Notebook section | In plain words |
|---|---|
| **Part 1** | Decide: is this classification, regression, or clustering? (It's classification — we're sorting into fixed categories.) Pick which 2 models to try and why. |
| **Part 2.1 EDA** | Just *look* at the data first: how many of each class, how long are the notices, anything weird (duplicates, missing text)? |
| **Part 2.2 Preprocessing** | Clean the raw text using the pipeline above. |
| **Part 2.3 Features** | Convert clean text to numbers two ways (BoW, TF-IDF) and check the top words per class make sense (sanity check). |
| **Part 3.1/3.2 Train & Evaluate** | Train 2 models × 2 feature types = 4 combinations, test each on unseen data, compare scores. |
| **Part 3.3 Hyperparameter sweep** | Take your best combination and try several "settings" (here: `C`, which controls how strongly Logistic Regression avoids overfitting) to see which setting works best. |
| **Part 3.4 Bonus: error analysis** | Look at any notices the model got wrong and try to understand *why*. |
| **Part 4 MLOps** | Software-engineering hygiene: a config file (so settings aren't buried in code), a results folder, an experiment tracker (MLflow) that remembers every run you did. |
| **Part 5 Reflection** | Step back and critically discuss: what worked, what's weak about the approach, and how AI tools were used honestly. |

---

## 4. Likely viva questions and how to answer them

- **"Why classification and not regression?"** — Because the output is one
  of 3 fixed categories, not a continuous number.
- **"Why TF-IDF over plain word counts?"** — Because very common words
  (like "notice", "date") appear in almost every document and don't help
  distinguish classes; TF-IDF reduces their weight automatically.
- **"Why did you remove stopwords?"** — They add noise; words like "the"
  or "is" appear equally often in every class so they don't help the model
  tell classes apart.
- **"Why Logistic Regression and not just always pick Naive Bayes?"** —
  Naive Bayes assumes every word is independent of every other word, which
  isn't true in real sentences (e.g. "patent" and "infringement" tend to
  co-occur). Logistic Regression doesn't make that assumption.
- **"What does `random_state`/seed do?"** — It makes the train/test split
  and any randomness in the model reproducible — run it twice, get the
  same split and the same result.
- **"Why is accuracy 100% / suspiciously high?"** — Be honest about this
  (it's discussed in the notebook's Limitations section): this dataset is
  synthetically generated from a small number of templates with swapped
  names/numbers, so the vocabulary per class is extremely distinctive.
  Real-world legal notices would likely be messier and harder to separate.
- **"Can you change `C` and re-run live?"** — Yes: in the hyperparameter
  cell, change the value in `sweep_cfg["values"]` in `config.json`, save,
  re-run that cell. That's the whole point of reading values from
  `config.json` instead of hardcoding them.
- **"What does MLflow give you that a printed table doesn't?"** — A
  permanent, queryable record of every run's exact parameters and metrics,
  so you (or a teammate) can come back weeks later and know exactly what
  was tried and what won, without re-running anything.

---

## 5. Your honesty checklist before submission

You used an AI assistant to scaffold this project — that's explicitly
**allowed** by the assignment, but only if you understand it well enough to
explain and modify it live. Before the viva:

1. Re-read every `.py` file in `src/` until you could explain each function
   to a friend without looking at the screen.
2. Try breaking something on purpose (e.g. change `max_features` to 50) and
   see how the results change — this builds real understanding fast.
3. Write your **own** AI Usage Statement (Part 5.3) — don't copy the
   placeholder text in the notebook. Be specific and honest about what you
   used AI for and one mistake you caught.
