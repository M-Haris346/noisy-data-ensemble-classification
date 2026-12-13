# Multi-Model Ensemble for Noisy Data Classification

**Complex Computing Problem — Assignment 2 (CLO-2, GA-5)**
Muhammad Haris · BS Artificial Intelligence · DUET Karachi

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M-Haris346/noisy-data-ensemble-classification/blob/main/Noisy_Data_Ensemble_Classification.ipynb)

ML pipeline on the noisy **Titanic Survival** dataset: preprocessing of missing values, outliers and irrelevant features → Decision Tree, Naïve Bayes and SVM with 10-fold stratified CV → pruning / regularisation → Bagging, Random Forest, AdaBoost and Gradient Boosting → accuracy, precision, recall, F1 and confusion matrices → a label-noise robustness experiment.

## Files
| File | What it is |
|---|---|
| `Noisy_Data_Ensemble_Classification.ipynb` | Main notebook: code, comments, visualisations, already executed |
| `Report.pdf` | 2-page report: preprocessing decisions, model comparison, conclusion |
| `figures/` | Exported plots |
| `data/titanic.csv` | Dataset copy (the notebook also loads it from a public URL) |

## Key results (10-fold CV on 712 training rows / held-out test on 179 rows)
| Model | CV acc | Overfit gap | Test acc | Test F1 | Acc drop at 30% label noise |
|---|---|---|---|---|---|
| Decision Tree (unpruned) | 0.775 | 0.213 | 0.799 | 0.743 | −21.1 pp |
| Decision Tree (pruned) | 0.833 | 0.062 | 0.760 | 0.661 | −5.3 pp |
| Naïve Bayes (tuned) | 0.803 | 0.006 | 0.799 | 0.757 | −3.1 pp |
| **SVM RBF (tuned)** | **0.834** | 0.007 | **0.816** | 0.756 | **−1.9 pp** |
| Bagging (unpruned trees) | 0.810 | 0.177 | 0.788 | 0.716 | −14.6 pp |
| Random Forest | 0.820 | 0.071 | 0.810 | 0.742 | −3.4 pp |
| AdaBoost (stumps) | 0.830 | 0.005 | 0.799 | 0.735 | −3.5 pp |
| Gradient Boosting | 0.831 | 0.090 | 0.810 | 0.739 | −9.5 pp |

**Takeaway:** ensembles add stability on noisy data only when their base learners are regularised. Bagging fully-grown trees still memorises the noise.

## Run
Open in Colab using the badge, or run it locally:
```bash
pip install -r requirements.txt
jupyter notebook Noisy_Data_Ensemble_Classification.ipynb
```
