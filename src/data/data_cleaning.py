"""
Refined Data Cleaning and Preprocessing for Carbon Footprint ML Model
Real-world aligned: adds plausibility checks, realistic clipping, and robust scaling
"""
import pandas as pd
import numpy as np
import os
import sys
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import SYNTHETIC_DATA_DIR, PROCESSED_DATA_DIR, MODEL_CONFIG


def load_synthetic_data(filename: str = "synthetic_carbon_footprint.csv") -> pd.DataFrame:
    """Load the synthetic dataset"""
    filepath = os.path.join(SYNTHETIC_DATA_DIR, filename)
    print(f"📂 Loading data from: {filepath}")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Run data_collection.py first!")
    
    df = pd.read_csv(filepath)
    print(f"✅ Data loaded successfully! Shape: {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset:
    - Handle missing values
    - Remove unrealistic values
    - Winsorize outliers instead of hard dropping
    - Clip values to realistic ranges (domain knowledge)
    """
    print("🧹 Cleaning data with real-world constraints...")
    df_clean = df.copy()

    # 1. Handle missing values (rare in synthetic, but safeguard)
    missing_values = df_clean.isnull().sum()
    if missing_values.sum() > 0:
        print(f"⚠️ Found missing values:\n{missing_values[missing_values > 0]}")
        df_clean = df_clean.dropna()
        print(f"   Dropped rows with missing values. New shape: {df_clean.shape}")

    # 2. Define realistic ranges for each feature (domain knowledge)
    realistic_ranges = {
        "weekly_car_km": (0, 1000),                   # avg commuter ~200 km, extreme upper ~1000
        "weekly_public_transport_hours": (0, 60),     # 8 hrs/day max ~ 56
        "beef_meals_per_week": (0, 21),               # 3/day max
        "chicken_meals_per_week": (0, 21),
        "vegetarian_meals_per_week": (0, 35),         # some eat veg every meal
        "monthly_electricity_kwh": (50, 1500),        # UK avg ~350, upper bound ~1500
        "monthly_gas_kwh": (0, 2000),                 # upper bound for large houses
        "weekly_shopping_spend": (0, 2000),           # extreme luxury spending
        "flights_per_year": (0, 50),                  # frequent flyer cap
        "weekly_co2_kg": (10, 2000)                   # realistic human footprint range
    }

    # 3. Apply clipping (instead of dropping outliers → more robust)
    for col, (low, high) in realistic_ranges.items():
        if col in df_clean.columns:
            out_of_range = ((df_clean[col] < low) | (df_clean[col] > high)).sum()
            if out_of_range > 0:
                print(f"   ⚠️ Clipping {out_of_range} unrealistic values in {col}")
            df_clean[col] = df_clean[col].clip(lower=low, upper=high)

    print(f"✅ Data cleaning complete! Final shape: {df_clean.shape}")
    return df_clean


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features with domain-driven insights
    """
    print("⚙️ Engineering features...")
    df_eng = df.copy()

    # 1. One-hot encode categorical variable (transport mode)
    print("   📊 One-hot encoding transport mode...")
    transport_dummies = pd.get_dummies(df_eng['primary_transport_mode'], prefix='transport')
    df_eng = pd.concat([df_eng, transport_dummies], axis=1)
    df_eng.drop('primary_transport_mode', axis=1, inplace=True)

    # 2. Derived dietary features
    df_eng['total_meals_per_week'] = (
        df_eng['beef_meals_per_week'] +
        df_eng['chicken_meals_per_week'] +
        df_eng['vegetarian_meals_per_week']
    )
    df_eng['meat_ratio'] = (
        (df_eng['beef_meals_per_week'] + df_eng['chicken_meals_per_week']) /
        df_eng['total_meals_per_week'].replace(0, 1)
    )
    df_eng['high_impact_meat_ratio'] = (
        df_eng['beef_meals_per_week'] /
        df_eng['total_meals_per_week'].replace(0, 1)
    )

    # 3. Energy breakdown
    df_eng['total_monthly_energy_kwh'] = (
        df_eng['monthly_electricity_kwh'] + df_eng['monthly_gas_kwh']
    )
    df_eng['weekly_electricity_kwh'] = df_eng['monthly_electricity_kwh'] / 4.3
    df_eng['weekly_gas_kwh'] = df_eng['monthly_gas_kwh'] / 4.3
    df_eng['weekly_total_energy_kwh'] = df_eng['total_monthly_energy_kwh'] / 4.3

    # 4. Transport intensity (convert PT hours → km using ~5 km/hr)
    df_eng['transport_intensity'] = (
        df_eng['weekly_car_km'] + (df_eng['weekly_public_transport_hours'] * 5)
    )

    # 5. Lifestyle impact score (flights weighted more heavily)
    df_eng['lifestyle_impact'] = (
        df_eng['weekly_shopping_spend'] + (df_eng['flights_per_year'] * 500 / 52)
    )

    print(f"✅ Feature engineering complete! Shape: {df_eng.shape}")
    return df_eng


def prepare_ml_data(df: pd.DataFrame) -> tuple:
    """
    Prepare final dataset for ML:
    - Split features & target
    - Train/test split
    - Robust scaling (handles outliers better than StandardScaler)
    """
    print("🎯 Preparing data for ML...")
    target_col = 'weekly_co2_kg'
    feature_cols = [c for c in df.columns if c != target_col]

    X = df[feature_cols]
    y = df[target_col]

    print(f"   Features: {X.shape[1]}, Samples: {X.shape[0]}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=MODEL_CONFIG['test_size'],
        random_state=MODEL_CONFIG['random_state']
    )
    print(f"   Train: {X_train.shape}, Test: {X_test.shape}")

    # Robust scaling (less sensitive to outliers than StandardScaler)
    print("   📏 Scaling features (RobustScaler)...")
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Back to DataFrames
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)

    print("✅ ML data preparation complete!")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def save_processed_data(X_train, X_test, y_train, y_test, scaler):
    """Save processed data for later use"""
    print("💾 Saving processed data...")
    X_train.to_csv(os.path.join(PROCESSED_DATA_DIR, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(PROCESSED_DATA_DIR, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(PROCESSED_DATA_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(PROCESSED_DATA_DIR, "y_test.csv"), index=False)

    import joblib
    joblib.dump(scaler, os.path.join(PROCESSED_DATA_DIR, "scaler.pkl"))
    print(f"   Saved to: {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    print("🚀 Starting refined preprocessing pipeline...\n")

    df = load_synthetic_data()
    df_clean = clean_data(df)
    df_features = feature_engineering(df_clean)
    X_train, X_test, y_train, y_test, scaler = prepare_ml_data(df_features)
    save_processed_data(X_train, X_test, y_train, y_test, scaler)

    print(f"\n🎉 Preprocessing complete! Features: {X_train.shape[1]}, Train samples: {X_train.shape[0]}")
    print(f"   Target range: {y_train.min():.1f} - {y_train.max():.1f} kg CO2/week")
