# Titanic Data Cleaning & Exploratory Data Analysis

A complete beginner-friendly data analysis project using the Kaggle Titanic dataset.

## Project Goals
- Clean missing and inconsistent data.
- Explore passenger demographics and survival.
- Analyze relationships between survival, gender, class, age, fare, family size, and embarkation port.
- Create clear visualizations.
- Summarize key findings.

## Repository Structure

```text
titanic-eda-project/
├── data/
│   └── README.md
├── notebooks/
│   └── titanic_eda.ipynb
├── src/
│   └── analysis.py
├── outputs/
│   └── README.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

Download the Titanic `train.csv` dataset from Kaggle and place it at:

```text
data/train.csv
```

The project expects the standard Kaggle Titanic training dataset.

## Run Locally

```bash
python -m venv .venv
```

Activate the environment, then:

```bash
pip install -r requirements.txt
```

Run:

```bash
python src/analysis.py
```

Or open:

```text
notebooks/titanic_eda.ipynb
```

in Jupyter Notebook, JupyterLab, or VS Code.

## Main Questions

1. What percentage of passengers survived?
2. How does survival differ by gender?
3. How does passenger class affect survival?
4. Is age related to survival?
5. Does ticket fare differ between survivors and non-survivors?
6. Does family size relate to survival?
7. Are there meaningful relationships among numerical variables?

## Key EDA Areas

- Missing-value analysis
- Duplicate detection
- Descriptive statistics
- Univariate analysis
- Bivariate analysis
- Feature engineering
- Correlation analysis
- Visualization
- Findings and conclusions

## Expected Outcome

The analysis should show strong relationships between survival and variables such as gender and passenger class, while age and family size show more nuanced patterns.

## License

This project is intended for educational use.
