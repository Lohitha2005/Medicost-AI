"""
Generate synthetic CMS Medicare-style healthcare data for MediCost AI.
"""
import numpy as np
import pandas as pd

np.random.seed(42)

def generate_medicare_data(n=5000):
    conditions = ['Diabetes', 'Heart Disease', 'COPD', 'Hypertension', 'Cancer',
                  'Stroke', 'Kidney Disease', 'Alzheimer', 'Arthritis', 'Depression']
    procedures = ['Surgery', 'Physical Therapy', 'Chemotherapy', 'Dialysis',
                  'Imaging', 'Lab Tests', 'Medication Management', 'Rehabilitation']
    regions = ['Northeast', 'Southeast', 'Midwest', 'Southwest', 'West']
    providers = ['Hospital', 'Outpatient Clinic', 'Physician Office', 'Home Health']

    age = np.random.randint(18, 90, n)
    gender = np.random.choice(['Male', 'Female'], n)
    bmi = np.round(np.random.normal(27, 5, n).clip(15, 55), 1)
    condition = np.random.choice(conditions, n)
    procedure = np.random.choice(procedures, n)
    region = np.random.choice(regions, n)
    provider_type = np.random.choice(providers, n)
    num_diagnoses = np.random.randint(1, 10, n)
    num_procedures = np.random.randint(1, 8, n)
    los = np.random.randint(0, 30, n)          # length of stay (days)
    readmission = np.random.choice([0, 1], n, p=[0.8, 0.2])
    smoker = np.random.choice([0, 1], n, p=[0.75, 0.25])
    insurance_type = np.random.choice(['Medicare A', 'Medicare B', 'Medicare Advantage', 'Dual Eligible'], n)

    # Cost formula with noise
    base = 3000
    cost = (
        base
        + age * 50
        + bmi * 30
        + num_diagnoses * 400
        + num_procedures * 600
        + los * 1200
        + readmission * 5000
        + smoker * 1500
        + np.where(condition == 'Cancer', 15000, 0)
        + np.where(condition == 'Heart Disease', 10000, 0)
        + np.where(condition == 'Kidney Disease', 8000, 0)
        + np.where(procedure == 'Surgery', 12000, 0)
        + np.where(procedure == 'Chemotherapy', 18000, 0)
        + np.where(procedure == 'Dialysis', 9000, 0)
        + np.where(provider_type == 'Hospital', 4000, 0)
        + np.random.normal(0, 2000, n)
    ).clip(500, 200000)

    df = pd.DataFrame({
        'age': age,
        'gender': gender,
        'bmi': bmi,
        'condition': condition,
        'procedure': procedure,
        'region': region,
        'provider_type': provider_type,
        'num_diagnoses': num_diagnoses,
        'num_procedures': num_procedures,
        'length_of_stay': los,
        'readmission': readmission,
        'smoker': smoker,
        'insurance_type': insurance_type,
        'treatment_cost': np.round(cost, 2)
    })
    return df

if __name__ == '__main__':
    df = generate_medicare_data()
    df.to_csv('medicare_data.csv', index=False)
    print(f"Generated {len(df)} records. Sample:\n{df.head()}")
