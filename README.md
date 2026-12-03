# Employee Attrition Prediction and HR Analytics Dashboard

An MCA industrial project that (1) predicts whether an employee is likely to leave,
(2) explains *why*, and (3) shows HR analytics in an interactive dashboard.
Built with **Python, scikit-learn, Plotly and Streamlit**.

## Features
| Page | What it does |
|------|--------------|
| Dashboard | KPIs, filters (department, gender, age) and 8 charts: attrition by department, overtime, job role, age, income, satisfaction, tenure and top correlations |
| Predict Attrition | Form for one employee -> probability gauge, Low/Medium/High risk, rule-based retention suggestions |
| Batch Prediction | Upload a CSV of employees -> risk for everyone, download results |
| Model Performance | Comparison of 3 models, confusion matrix, ROC curve, feature importance |
| Data Explorer | Browse and download the dataset |

## Folder structure
```
employee-attrition-dashboard/
├── app.py                  # Streamlit dashboard (run this)
├── requirements.txt
├── data/hr_attrition.csv   # dataset (generated; or put the real IBM file here)
├── models/                 # saved model + metadata.json (created by training)
├── src/
│   ├── generate_data.py    # creates the synthetic dataset
│   └── train_model.py      # preprocessing, training, evaluation, saving
└── docs/PROJECT_REPORT_OUTLINE.md
```

## How to run in VS Code
1. Open the folder: **File > Open Folder > employee-attrition-dashboard**
2. Open the terminal: **Terminal > New Terminal**
3. Create and activate a virtual environment

   Windows:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
   macOS / Linux:
   ```
   python3 -m venv venv
   source venv/bin/activate
   ```
4. Install packages: `pip install -r requirements.txt`
5. Select the interpreter: **Ctrl+Shift+P > Python: Select Interpreter > venv**
6. (Optional, data and model are already included) regenerate and retrain:
   ```
   python src/generate_data.py
   python src/train_model.py
   ```
7. Start the dashboard: `streamlit run app.py`  (opens at http://localhost:8501)

## Using the real IBM HR dataset
Download `WA_Fn-UseC_-HR-Employee-Attrition.csv` from Kaggle ("IBM HR Analytics Employee
Attrition & Performance"), save it as `data/hr_attrition.csv`, then run
`python src/train_model.py`. The column names are identical, so nothing else changes.

## Method (short)
1. **Data:** 1470 employees, 30 features after dropping constant/ID columns (EmployeeCount, EmployeeNumber, Over18, StandardHours).
2. **Preprocessing:** StandardScaler for numeric (logistic regression), one-hot encoding for categorical, all inside one scikit-learn `Pipeline` so there is no data leakage.
3. **Imbalance:** only ~15% of employees leave, so models use `class_weight="balanced"`.
4. **Models:** Logistic Regression, Random Forest, Gradient Boosting; 5-fold stratified CV on 80% train, final test on 20% hold-out.
5. **Selection:** best **F1-score** (accuracy alone is misleading with imbalanced data).
6. **Explainability:** permutation importance on the original columns.
7. **Risk bands:** Low < 30%, Medium 30-60%, High >= 60% probability.

## Results (synthetic data, test set)
| Model | Accuracy | Recall | F1 | ROC-AUC |
|-------|---------|--------|----|---------|
| Logistic Regression (selected) | 0.72 | 0.70 | 0.43 | 0.77 |
| Random Forest | 0.86 | 0.16 | 0.25 | 0.77 |
| Gradient Boosting | 0.81 | 0.32 | 0.33 | 0.75 |

Random Forest has the highest accuracy but misses most leavers, which is why it is not chosen.
Your numbers will change if you switch to the real IBM data, so update this table afterwards.

## Note on the data
The bundled dataset is **synthetic** (generated with known rules such as overtime and low
satisfaction raising attrition risk). State this clearly in your report and viva, and
preferably also run the project once on the real IBM dataset.
