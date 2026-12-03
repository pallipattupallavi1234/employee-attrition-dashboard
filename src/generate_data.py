"""
Generate a realistic synthetic HR dataset that uses the SAME columns as the
IBM HR Analytics Employee Attrition dataset (Kaggle).

Why synthetic?  It lets the project run offline with zero downloads.
To use the real dataset instead, download
"WA_Fn-UseC_-HR-Employee-Attrition.csv" from Kaggle, save it as
data/hr_attrition.csv and skip this script.

Run:  python src/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROLES = {
    "Research & Development": [
        "Research Scientist", "Laboratory Technician", "Manufacturing Director",
        "Healthcare Representative", "Research Director",
    ],
    "Sales": ["Sales Executive", "Sales Representative", "Manager"],
    "Human Resources": ["Human Resources", "Manager"],
}


def _calibrate_intercept(z: np.ndarray, target_rate: float) -> float:
    """Find the intercept so that the average attrition probability == target_rate."""
    lo, hi = -15.0, 15.0
    for _ in range(60):
        mid = (lo + hi) / 2
        p = 1 / (1 + np.exp(-(z + mid)))
        if p.mean() > target_rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def generate(n: int = 1470, seed: int = 42, target_rate: float = 0.16) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    def ordinal(probs, start=1):
        return rng.choice(np.arange(start, start + len(probs)), size=n, p=probs)

    # ---- demographics & job -------------------------------------------------
    age = np.clip(rng.normal(37, 9, n).round(), 18, 60).astype(int)
    dept = rng.choice(list(ROLES), size=n, p=[0.65, 0.30, 0.05])
    role = np.array([rng.choice(ROLES[d]) for d in dept])

    total_years = np.clip(age - 18 - rng.integers(0, 8, n), 0, 40)
    level = np.clip(np.round(total_years / 7 + rng.normal(0, 0.8, n)), 1, 5).astype(int)
    base_income = np.array([0, 2800, 5200, 9500, 13500, 18000])
    income = (base_income[level] * rng.lognormal(0, 0.12, n)).astype(int)

    years_company = (total_years * rng.beta(2, 3, n)).astype(int)
    years_role = (years_company * rng.uniform(0.3, 1.0, n)).astype(int)
    years_promo = (years_company * rng.uniform(0.0, 0.7, n)).astype(int)
    years_mgr = (years_company * rng.uniform(0.3, 1.0, n)).astype(int)
    num_companies = np.where(total_years == 0, 0, np.clip(rng.poisson(2, n), 0, 9))

    travel = rng.choice(["Non-Travel", "Travel_Rarely", "Travel_Frequently"], n, p=[0.10, 0.71, 0.19])
    marital = rng.choice(["Single", "Married", "Divorced"], n, p=[0.32, 0.46, 0.22])
    gender = rng.choice(["Male", "Female"], n, p=[0.60, 0.40])
    edu_field = rng.choice(
        ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"],
        n, p=[0.41, 0.32, 0.11, 0.09, 0.05, 0.02],
    )
    overtime = rng.choice(["Yes", "No"], n, p=[0.28, 0.72])
    distance = np.clip(rng.exponential(8, n).round() + 1, 1, 29).astype(int)

    education = ordinal([0.12, 0.19, 0.39, 0.27, 0.03])
    env_sat = ordinal([0.19, 0.19, 0.30, 0.32])
    job_sat = ordinal([0.20, 0.19, 0.30, 0.31])
    rel_sat = ordinal([0.19, 0.21, 0.31, 0.29])
    wlb = ordinal([0.05, 0.23, 0.61, 0.11])
    job_inv = ordinal([0.05, 0.26, 0.59, 0.10])
    performance = rng.choice([3, 4], n, p=[0.85, 0.15])
    stock = ordinal([0.43, 0.40, 0.11, 0.06], start=0)
    training = ordinal([0.04, 0.04, 0.30, 0.31, 0.07, 0.20, 0.04], start=0)
    hike = rng.integers(11, 26, n)

    # ---- hidden attrition mechanism ----------------------------------------
    z = (
        1.3 * (overtime == "Yes")
        - 0.35 * (job_sat - 3)
        - 0.30 * (env_sat - 3)
        - 0.30 * (wlb - 3)
        - 0.20 * (job_inv - 3)
        - 0.00025 * (income - 6500)
        - 0.08 * np.minimum(years_company, 15)
        + 0.12 * years_promo
        + 0.03 * (distance - 9)
        + 0.12 * (num_companies - 2)
        - 0.012 * (age - 37)
        + 0.60 * (travel == "Travel_Frequently")
        + 0.50 * (marital == "Single")
        - 0.35 * stock
    )
    z = z + _calibrate_intercept(z, target_rate)
    prob = 1 / (1 + np.exp(-z))
    attrition = np.where(rng.random(n) < prob, "Yes", "No")

    return pd.DataFrame({
        "Age": age,
        "Attrition": attrition,
        "BusinessTravel": travel,
        "DailyRate": rng.integers(100, 1500, n),
        "Department": dept,
        "DistanceFromHome": distance,
        "Education": education,
        "EducationField": edu_field,
        "EmployeeCount": 1,
        "EmployeeNumber": np.arange(1, n + 1),
        "EnvironmentSatisfaction": env_sat,
        "Gender": gender,
        "HourlyRate": rng.integers(30, 101, n),
        "JobInvolvement": job_inv,
        "JobLevel": level,
        "JobRole": role,
        "JobSatisfaction": job_sat,
        "MaritalStatus": marital,
        "MonthlyIncome": income,
        "MonthlyRate": rng.integers(2000, 27000, n),
        "NumCompaniesWorked": num_companies,
        "Over18": "Y",
        "OverTime": overtime,
        "PercentSalaryHike": hike,
        "PerformanceRating": performance,
        "RelationshipSatisfaction": rel_sat,
        "StandardHours": 80,
        "StockOptionLevel": stock,
        "TotalWorkingYears": total_years,
        "TrainingTimesLastYear": training,
        "WorkLifeBalance": wlb,
        "YearsAtCompany": years_company,
        "YearsInCurrentRole": years_role,
        "YearsSinceLastPromotion": years_promo,
        "YearsWithCurrManager": years_mgr,
    })


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "hr_attrition.csv"
    out.parent.mkdir(exist_ok=True)
    df = generate()
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
    print(df["Attrition"].value_counts(normalize=True).round(3).to_string())
