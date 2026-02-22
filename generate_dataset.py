"""
generate_dataset.py
Generates a synthetic but realistic Sri Lankan household poverty dataset
based on published HIES statistics from the Department of Census and Statistics Sri Lanka.
Run this ONCE before training or launching the Streamlit app.
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
N = 3000

# ── Districts ──────────────────────────────────────────────────────────────────
districts = [
    "Colombo", "Gampaha", "Kalutara", "Kandy", "Matale", "Nuwara Eliya",
    "Galle", "Matara", "Hambantota", "Jaffna", "Kilinochchi", "Mannar",
    "Vavuniya", "Mullaitivu", "Batticaloa", "Ampara", "Trincomalee",
    "Kurunegala", "Puttalam", "Anuradhapura", "Polonnaruwa", "Badulla",
    "Monaragala", "Ratnapura", "Kegalle"
]

# Poverty rates by district (approx. based on HIES 2019)
district_poverty_rate = {
    "Colombo": 0.04, "Gampaha": 0.05, "Kalutara": 0.07,
    "Kandy": 0.09, "Matale": 0.13, "Nuwara Eliya": 0.22,
    "Galle": 0.08, "Matara": 0.10, "Hambantota": 0.12,
    "Jaffna": 0.07, "Kilinochchi": 0.20, "Mannar": 0.18,
    "Vavuniya": 0.15, "Mullaitivu": 0.22, "Batticaloa": 0.17,
    "Ampara": 0.14, "Trincomalee": 0.13, "Kurunegala": 0.09,
    "Puttalam": 0.11, "Anuradhapura": 0.12, "Polonnaruwa": 0.10,
    "Badulla": 0.16, "Monaragala": 0.19, "Ratnapura": 0.14,
    "Kegalle": 0.10
}

district_col = np.random.choice(districts, N)

# ── Features ───────────────────────────────────────────────────────────────────
household_size   = np.random.randint(1, 9, N)
education_level  = np.random.choice(
    ["None", "Primary", "Secondary", "A/L", "Degree+"],
    N, p=[0.05, 0.20, 0.40, 0.25, 0.10]
)
employment_status = np.random.choice(
    ["Employed", "Self-Employed", "Unemployed", "Not in Labour Force"],
    N, p=[0.45, 0.30, 0.08, 0.17]
)
housing_type = np.random.choice(
    ["Permanent", "Semi-Permanent", "Temporary"],
    N, p=[0.65, 0.25, 0.10]
)
has_electricity  = np.random.choice([1, 0], N, p=[0.97, 0.03])
has_safe_water   = np.random.choice([1, 0], N, p=[0.85, 0.15])
has_internet     = np.random.choice([1, 0], N, p=[0.55, 0.45])

# Monthly income (LKR) — influenced by district, education, employment
edu_income_multiplier = {
    "None": 0.5, "Primary": 0.7, "Secondary": 1.0, "A/L": 1.4, "Degree+": 2.0
}
emp_income_multiplier = {
    "Employed": 1.2, "Self-Employed": 1.0, "Unemployed": 0.3, "Not in Labour Force": 0.5
}

base_income = np.random.lognormal(mean=10.5, sigma=0.6, size=N)  # ~36k LKR median
income_adj = (
    np.array([edu_income_multiplier[e] for e in education_level])
    * np.array([emp_income_multiplier[e] for e in employment_status])
    * np.array([1 - district_poverty_rate[d] * 2 for d in district_col])
)
monthly_income = np.clip(base_income * income_adj, 3000, 500000).astype(int)

# ── Target: Poverty Status ─────────────────────────────────────────────────────
# Sri Lanka national poverty line ~ LKR 8,688/person/month (2019 HIES)
poverty_line_per_person = 8688
poverty_income_threshold = poverty_line_per_person * household_size

# Base probability from income vs threshold
income_ratio = monthly_income / poverty_income_threshold
poverty_prob = np.clip(1 - income_ratio * 0.7, 0.02, 0.95)

# Adjust by district poverty rate
poverty_prob = (poverty_prob + np.array([district_poverty_rate[d] for d in district_col])) / 2

# Random draw
poverty_status = (np.random.random(N) < poverty_prob).astype(int)

# ── Build DataFrame ────────────────────────────────────────────────────────────
df = pd.DataFrame({
    "district":         district_col,
    "household_size":   household_size,
    "monthly_income":   monthly_income,
    "education_level":  education_level,
    "employment_status": employment_status,
    "housing_type":     housing_type,
    "has_electricity":  has_electricity,
    "has_safe_water":   has_safe_water,
    "has_internet":     has_internet,
    "poverty_status":   poverty_status          # 1 = below poverty line
})

out = Path("data/srilanka_poverty.csv")
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Dataset saved → {out}  ({len(df)} rows, poverty rate: {df.poverty_status.mean():.1%})")
print(df.head())
