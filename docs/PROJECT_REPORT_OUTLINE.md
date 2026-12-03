# Report Outline - Employee Attrition Prediction and HR Analytics Dashboard

1. **Abstract** - problem, approach (ML + dashboard), best model and result.
2. **Introduction** - cost of employee turnover; need for data-driven HR; scope.
3. **Objectives** - predict attrition; find key drivers; give HR an interactive dashboard; suggest retention actions.
4. **Literature / Existing System** - manual HR judgement, exit interviews (reactive), static Excel reports.
5. **Proposed System** - predictive (proactive), explainable, interactive, batch capable.
6. **System Requirements** - Python 3.10+, pandas, scikit-learn, Plotly, Streamlit, VS Code; any laptop with 4 GB RAM.
7. **System Architecture** - Dataset -> Preprocessing -> Model training -> Saved model -> Streamlit UI (dashboard, predict, batch, performance).
8. **Modules** - Data generation/collection, Preprocessing, Model training and evaluation, Dashboard, Single prediction, Batch prediction, Recommendation engine.
9. **Data Description** - table of all 30 features with type and meaning; class imbalance (about 15% leavers).
10. **Algorithms** - Logistic Regression, Random Forest, Gradient Boosting; why each; hyper-parameters.
11. **Evaluation Metrics** - accuracy, precision, recall, F1, ROC-AUC, confusion matrix; why accuracy alone is not enough.
12. **Implementation** - screenshots of each page, key code snippets (pipeline, prediction, recommendations).
13. **Testing** - unit/functional test table (valid input, missing CSV columns, extreme values, empty filter), model validation (5-fold CV + hold-out).
14. **Results and Discussion** - model comparison table, top drivers (income, overtime, tenure, satisfaction), insights.
15. **Limitations** - synthetic data; correlation is not causation; fairness concerns (do not use gender/marital status for decisions); no real-time HRMS integration.
16. **Future Enhancements** - SHAP explanations, database (MySQL/PostgreSQL) back end, login roles, email alerts for high-risk employees, deployment on Streamlit Cloud, hyper-parameter tuning.
17. **Conclusion** and **References** (IBM HR Analytics dataset, scikit-learn, Streamlit docs).

## Likely viva questions
- Why F1 and not accuracy? (imbalanced classes)
- What is a Pipeline and how does it avoid data leakage?
- Why one-hot encoding? Why scale features for Logistic Regression only?
- What does ROC-AUC mean? What does permutation importance show?
- Why is the dataset synthetic and how would you validate on real data?
- Ethical issue: could the model be used unfairly against employees?
