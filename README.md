<div align="center">

![header](https://capsule-render.vercel.app/api?type=waving&color=0:1f3b6f,100:2e6fdb&height=200&section=header&text=Data%20Analysis%20%26%20ML%20Notebooks&fontSize=42&fontColor=ffffff&desc=Visualization%20%C2%B7%20Preprocessing%20%C2%B7%20Supervised%20Learning%20%C2%B7%20PCA&descAlignY=68&descSize=18)

**Four hands-on notebooks covering the data analysis toolkit in Python.**
Visualization · preprocessing · supervised learning · principal component analysis

![Python](https://img.shields.io/badge/Python-3.11-1f3b6f?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20wrangling-2e6fdb?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-models-0b1f3a?logo=scikitlearn&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-visualization-9db8e8)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-f37626?logo=jupyter&logoColor=white)

[Overview](#overview) · [Notebooks](#notebooks) · [Workflow](#workflow) · [Key results](#key-results) · [Design decisions](#design-decisions) · [Structure](#project-structure) · [Run it](#how-to-run)

</div>

---

## At a glance

| Notebooks | Datasets | PCA: variance on PC1 | K-NN test accuracy | Spam filter false positives |
|:---:|:---:|:---:|:---:|:---:|
| **4** | **10** | **89%** | **0.982** | **0** |

## Overview

This repository gathers the practical work of a data analysis and machine learning course (INSAT, ICT Networks and Telecommunications). Each notebook answers the workshop questions with **code, results and written interpretations**, and the PCA notebook recomputes every result **by hand from the course formulas** before checking it against `sklearn`.

> [!NOTE]
> The notebooks are independent. They can be read in any order, but the numbering follows the usual workflow: look at the data, prepare it, model it, then analyse its structure.

## Notebooks

| # | Notebook | Topic | Main tools |
|:---:|---|---|---|
| 01 | `Atelier1_Graphique_Python.ipynb` | Data visualization | matplotlib, seaborn |
| 02 | `Atelier2_Pretraitement_Donnees.ipynb` | Preprocessing and dimensionality reduction | pandas, scikit-learn |
| 03 | `Atelier3_Apprentissage_Supervise.ipynb` | Supervised learning | scikit-learn, statsmodels, NLTK |
| 04 | `ACP_Temperature_Anomalies.ipynb` | PCA, theory vs `sklearn` | NumPy, scikit-learn |

### 01. Data visualization (Titanic)

Exploratory analysis of the Titanic passenger dataset (loaded with `seaborn`).

- **Cleaning:** median imputation for `age`, mode for `embarked`.
- **Plots:** line plot of fare by age, survival rate by class, age histogram with KDE, scatter and box plots, pie and donut charts, correlation heatmap, age density by survival status, pair plot, bubble plot sized by family size.

### 02. Data preprocessing

| Part | Content |
|---|---|
| **Cleaning** | `groupby` / `describe` / `unstack`, duplicates, missing values (`fillna`, `dropna`), imputation with `SimpleImputer` (mean vs median with outliers), sorting, shuffling, train/test split |
| **Transformation** | One-hot encoding (and why `drop='first'`), Min-Max normalization on the CPU performance dataset, standardization vs Min-Max |
| **Discretization** | `cut` (equal width) vs `qcut` (equal frequency) on Iris |
| **Dimensionality reduction (Iris)** | Filter feature selection (chi2, F-score, mutual information) and PCA with and without standardization |

### 03. Supervised learning

| Question | Task | Dataset | Technique |
|:---:|---|---|---|
| 1 | Digit recognition | `load_digits` | K-NN, K chosen by 5-fold CV |
| 2 | Spam filter | SMS spam | TF-IDF + Multinomial Naive Bayes |
| 3 | Profit prediction | Food truck (97 cities) | Univariate linear regression |
| 4 | Price prediction | Houses (47 samples) | Multivariate OLS with feature scaling |
| 5-6 | Salary prediction | Position levels (10 rows) | Linear vs polynomial regression |
| 7-8 | Flower classification | Iris (setosa vs others) | Logistic regression, decision boundary |
| 9-10 | Diabetes prediction | Pima (768 patients) | Decision tree, Gini vs entropy |

Theory (least squares derivation, sigmoid, Gini and entropy criteria) is written next to each answer. The datasets are stored in the `DB/` folder.

### 04. PCA on global temperature anomalies

PCA on monthly global temperature anomalies since 1850 (CRU HadCRUT4): **172 years × 12 months**.

1. Exploratory analysis: statistics, correlations between months, trend of the annual anomaly against the 1961-1990 reference.
2. Reference results with `sklearn` PCA on standardized data.
3. **Step-by-step recomputation** with the course formulas: centering and scaling `Z`, correlation matrix `R = ZᵀDZ`, eigen-decomposition, principal components, correlation circle, squared cosines and contributions.
4. Final check of theory against `sklearn`.

## Workflow

```mermaid
flowchart LR
    A[(Raw data)] --> B[Cleaning and<br/>preprocessing]
    B --> C[Visualization<br/>and EDA]
    C --> D{{Question}}
    D -->|predict| E[Supervised models<br/>K-NN · NB · regression · tree]
    D -->|structure| F[Multivariate analysis<br/>PCA]
    E --> G[Evaluation<br/>and interpretation]
    F --> G

    style A fill:#e8f0fe,stroke:#2e6fdb,color:#0b1f3a
    style D fill:#fff4e5,stroke:#f59e0b,color:#0b1f3a
    style G fill:#e6f7ec,stroke:#16a34a,color:#0b1f3a
```

## Key results

### Supervised learning (notebook 03)

| Task | Result |
|---|---|
| K-NN on digits | CV on the training set selects **K = 1** (0.988 ± 0.005); honest test accuracy **0.982** |
| Spam filter | **39 errors out of 1,115** test messages (3.5%), all spam classed as ham, **no false positive** |
| Polynomial vs linear (level 7.5) | Linear predicts about 411,300, polynomial about 225,100, which fits the neighbouring levels (200,000 and 300,000) |
| Decision tree on diabetes | Test accuracy **0.693** (115 TN, 31 FP, 40 FN, 45 TP) with a 537 / 231 split |

> [!IMPORTANT]
> Accuracy alone hides the class structure: the spam filter never flags a real message by mistake but misses some spam, and the diabetes tree misses 40 diabetic patients out of 85. Confusion matrices and precision/recall are reported for that reason.

### PCA (notebook 04)

| Axis | Eigenvalue | % variance | Cumulative |
|:---:|:---:|:---:|:---:|
| Dim 1 | 10.65 | 88.8% | 88.8% |
| Dim 2 | 0.46 | 3.9% | 92.6% |

- All twelve months are strongly correlated with the first axis (from 0.89 for January to 0.97 for June), so **PC1 is a global warming axis**.
- On the factorial plane, the most recent years (2015, 2016, 2017, 2019) stand apart from the others.
- The manual computation matches `sklearn` to machine precision (differences below 1e-13 on eigenvalues, eigenvectors, components and correlations).

## Design decisions

<details>
<summary><b>Click to see the methodological choices</b></summary>

<br>

- **No leakage in model selection:** in notebook 03, K is chosen by cross-validation on the training set only, and the test set is used once. This gives a lower but honest 0.982, instead of the optimistic 0.993 obtained when picking K on the test set.
- **Split before fitting:** scalers, imputers and encoders are fitted on the training data only, then applied to the test data (notebook 02).
- **Theory checked against a reference:** notebook 04 recomputes every PCA quantity and compares it to `sklearn`. The `1/n` and `1/(n-1)` conventions differ, so the theoretical eigenvalues are corrected by `n/(n-1)` before comparison.
- **Modern library versions:** deprecated calls (`.ix`, `sort_index(by=...)`, `.as_matrix()`) were replaced by `sort_values`, `iloc` and `.values`.

</details>

## Limitations and notes

| Note | Detail |
|---|---|
| Small datasets | Salary (10 rows) and houses (47 rows) are for illustration, not for generalizing |
| Single split | The diabetes tree is evaluated on one train/test split, so the 0.693 accuracy has some variance |
| Online data source | Notebook 04 downloads the CRU file at run time and needs an internet connection |
| Local data files | Notebook 03 reads its datasets from the `DB/` folder |

## Project structure

```
data-analysis-notebooks/
├── Atelier1_Graphique_Python.ipynb
├── Atelier2_Pretraitement_Donnees.ipynb
├── Atelier3_Apprentissage_Supervise/
│   ├── Atelier3_Apprentissage_Supervise.ipynb
│   └── DB/
│       ├── BN.py
│       ├── diabetes.csv
│       ├── MultivariateLinearRegression.xlsx
│       ├── Position_Salaries.csv
│       ├── spam.csv
│       └── univariateLinearRegression.csv
├── ACP_Temperature_Anomalies.ipynb
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/SouMej/data-analysis-notebooks.git
cd data-analysis-notebooks

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```



Notebooks 01, 02 and 04 load their data online (seaborn, UCI, CRU). Notebook 03 reads the files in `DB/`, so run it from its own folder or keep the paths in its `read_csv` / `read_excel` calls consistent.

---

<div align="center">

**Sonia Mejri** · Engineering student (ICT Networks and Telecommunications) · INSAT

![footer](https://capsule-render.vercel.app/api?type=waving&color=0:2e6fdb,100:1f3b6f&height=100&section=footer)

</div>