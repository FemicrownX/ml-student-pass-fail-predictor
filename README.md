# Student Pass/Fail Predictor

A machine learning project that predicts whether a student will pass or fail based on their study hours, attendance, and previous exam score. Built and tested using both a synthetic dataset and the real UCI Student Performance dataset.

## What This Project Does

You give the model three numbers about a student — daily study hours, attendance percentage, and their previous exam score — and it predicts whether they are likely to pass or fail. The model also returns a confidence probability for each outcome.

For example, a student with 6 study hours, 75% attendance, and a previous score of 65 gets: **Pass (99% confidence)**.

This is a binary classification problem solved using a Random Forest classifier.

## Project Structure

```
ml_student_pass_fail_predictor/
│
├── student_pass_fail_predictor.ipynb   # Full notebook with all sections
├── student_dataset/
│   └── student-mat.csv                 # UCI Student Performance dataset
├── requirements.txt
└── README.md
```

## How to Run It

**Option 1 — Google Colab**

1. Upload the notebook and the `student_dataset` folder to [colab.research.google.com](https://colab.research.google.com)
2. Run all cells from top to bottom

**Option 2 — Local (VS Code or Jupyter)**

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
jupyter notebook student_pass_fail_predictor.ipynb
```

## Datasets

**Phase 1 — Synthetic dataset**

200 student records generated with NumPy. Each record has study hours, attendance percentage, and a previous exam score. The pass/fail label is assigned using a weighted formula that reflects realistic academic patterns.

| Column | Description |
|---|---|
| `study_hours` | Hours of study per day (1–10) |
| `attendance_pct` | Class attendance percentage (40–100) |
| `prev_score` | Score from previous exam (30–100) |
| `pass` | 1 = Pass, 0 = Fail |

**Phase 2 — UCI Student Performance dataset**

Real data from 395 secondary school students in Portugal. Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance). Features used: `studytime`, `absences`, `failures`, `G1` (first period grade), `G2` (second period grade). Pass/fail is derived from the final grade `G3` — a score of 10 or above is a pass.

## Results

**On the synthetic dataset (200 records, 40 test samples):**

| Metric | Fail | Pass |
|---|---|---|
| Precision | 1.00 | 0.95 |
| Recall | 0.33 | 1.00 |
| F1-score | 0.50 | 0.97 |

Overall accuracy: **95%**

The model predicts passing students very well. Recall on the fail class is lower (0.33), which is expected — the synthetic dataset has far fewer failing students (23 out of 200), so the model sees fewer examples of that class during training.

**Feature importance (synthetic data):**

| Feature | Importance |
|---|---|
| `prev_score` | 0.413 |
| `attendance_pct` | 0.299 |
| `study_hours` | 0.288 |

Previous exam score was the strongest predictor, followed closely by attendance and study hours.

## What is to be learnt

- Building an end-to-end ML pipeline from data creation to prediction
- How class imbalance affects recall and why it matters
- How to interpret precision, recall, F1-score, and a confusion matrix
- How to work with a real-world dataset and engineer a target label from raw grades
- How feature importance reveals what the model actually learned

## Planned Extensions

- Add cross-validation for a more reliable accuracy estimate across different data splits
- Compare Random Forest against Logistic Regression and Gradient Boosting
- Tune hyperparameters using `GridSearchCV`
- Expand features used from the UCI dataset beyond the five currently selected

## Libraries Used

- [pandas](https://pandas.pydata.org/) — data handling
- [NumPy](https://numpy.org/) — dataset generation
- [scikit-learn](https://scikit-learn.org/) — model training and evaluation
- [matplotlib](https://matplotlib.org/) — plotting
- [seaborn](https://seaborn.pydata.org/) — visualizations

## License

This project is open source and free to use.