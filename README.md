# Task 5: Exploratory Data Analysis (EDA) — Titanic Dataset

## Objective
Extract meaningful insights, patterns, trends, and anomalies from the **Titanic Passenger Dataset** using visual and statistical exploration in Python.

## Tools & Libraries
- **Python 3**
- **Pandas & NumPy** — data loading, `.info()`, `.describe()`, `.value_counts()`, correlation analysis
- **Matplotlib & Seaborn** — histograms, boxplots, countplots, scatterplots, `sns.heatmap()`, `sns.pairplot()`
- **Jupyter Notebook** — interactive analysis with inline observations

## Project Structure
```text
titanic-eda-task5/
├── data/
│   └── titanic.csv                          # Raw Titanic dataset (891 rows, 12 columns)
├── notebooks/
│   └── titanic_eda.ipynb                    # Executed Jupyter Notebook with outputs & observations
├── scripts/
│   └── titanic_eda.py                       # Standalone script to reproduce stats & save all charts
├── images/
│   ├── 01_missing_values.png                # Missing value percentages
│   ├── 02_univariate_categorical.png        # Countplots (Survived, Pclass, Sex, Embarked)
│   ├── 03_univariate_numerical_histograms.png # Histograms + KDE (Age, Fare, SibSp, Parch)
│   ├── 04_boxplots_outliers.png             # Boxplots for Age, Fare, and Age by Pclass
│   ├── 05_survival_bivariate.png            # Survival rates by Sex, Pclass, Embarked, Age
│   ├── 06_scatterplot_age_fare_survival.png # Age vs. Fare colored by Survived & styled by Pclass
│   ├── 07_correlation_heatmap.png           # Correlation heatmap of numerical features
│   └── 08_pairplot.png                      # Pairplot of key features by Survival
├── reports/
│   └── Titanic_EDA_Report.pdf               # Complete PDF report of findings & interview Q&A
├── INTERVIEW_QUESTIONS.md                   # Answers to all 7 EDA interview questions
├── requirements.txt                         # Python dependencies
└── README.md                                # Project overview
```

## Key Findings
1. **Overall Survival:** Out of 891 passengers, **342 (38.38%)** survived and **549 (61.62%)** did not.
2. **Gender Disparity:** Females had a **74.20%** survival rate compared to **18.89%** for males.
3. **Passenger Class:** 1st Class passengers survived at **62.96%**, 2nd Class at **47.28%**, and 3rd Class at **24.24%**.
4. **Embarkation Port:** Passengers embarking at Cherbourg (`C`) had the highest survival rate (**55.36%**), followed by Queenstown (`Q`, **38.96%**) and Southampton (`S`, **33.70%**).
5. **Data Quality & Skewness:** `Cabin` has **77.1%** missing values and `Age` has **19.9%** missing values. `Fare` is strongly right-skewed (median £14.45, mean £32.20, max £512.33).

## How to Run
```bash
pip install -r requirements.txt
python scripts/titanic_eda.py
jupyter notebook notebooks/titanic_eda.ipynb
```
