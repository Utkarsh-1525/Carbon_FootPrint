"""
Data collection functions for carbon footprint calculation (realistic version)
"""
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import SYNTHETIC_DATA_CONFIG, SYNTHETIC_DATA_DIR

def create_synthetic_dataset(n_samples: int = 10000) -> pd.DataFrame:
    """
    Create a synthetic dataset for carbon footprint calculation.
    
    Features included (realistic assumptions):
    - Transportation: car km, public transport usage
    - Diet: beef, chicken, vegetarian meals per week  
    - Energy: electricity and gas usage
    - Shopping: weekly spending
    - Travel: flights per year
    
    Target: weekly CO2 footprint in kg
    """
    print(f"🔄 Creating synthetic dataset with {n_samples} samples...")
    
    np.random.seed(SYNTHETIC_DATA_CONFIG['random_state'])
    data = {}
    
    # Transportation features
    print("   🚗 Generating transportation data...")
    transport_modes = ['car', 'public_transport', 'bike', 'walk']
    data['primary_transport_mode'] = np.random.choice(
        transport_modes, n_samples, p=[0.45, 0.25, 0.2, 0.1]
    )
    
    # Weekly car kilometers
    car_users = data['primary_transport_mode'] == 'car'
    data['weekly_car_km'] = np.where(
        car_users,
        np.random.gamma(2, 60, n_samples),   # Car users ~120 km/week
        np.random.gamma(1, 5, n_samples)     # Others ~5 km/week
    )
    
    # Public transport hours per week
    pt_users = data['primary_transport_mode'] == 'public_transport'
    data['weekly_public_transport_hours'] = np.where(
        pt_users,
        np.random.gamma(2, 5, n_samples),    # PT users ~10 hrs/week
        np.random.gamma(1, 1, n_samples)     # Others ~1 hr/week
    )
    
    # Diet features (meals per week)
    print("   🥩 Generating diet data...")
    data['beef_meals_per_week'] = np.random.poisson(2, n_samples)        # 0–6 typically
    data['chicken_meals_per_week'] = np.random.poisson(4, n_samples)     # 0–10 typically  
    data['vegetarian_meals_per_week'] = np.random.poisson(7, n_samples)  # 3–15 typically
    
    # Energy usage (monthly kWh)
    print("   ⚡ Generating energy data...")
    data['monthly_electricity_kwh'] = np.random.gamma(3, 120, n_samples)  # ~360 kWh/month
    data['monthly_gas_kwh'] = np.random.gamma(2, 170, n_samples)          # ~340 kWh/month
    
    # Shopping and lifestyle
    print("   🛍️ Generating lifestyle data...")
    data['weekly_shopping_spend'] = np.random.gamma(3, 30, n_samples)     # ~£90/week
    data['flights_per_year'] = np.random.poisson(1.2, n_samples)          # 0–3 typically
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    # Calculate target: weekly CO2 footprint (kg CO2/week)
    print("   🎯 Calculating CO2 footprint targets...")
    df['weekly_co2_kg'] = calculate_co2_footprint(df)
    
    print(f"✅ Synthetic dataset created! Shape: {df.shape}")
    return df

def calculate_co2_footprint(df: pd.DataFrame) -> np.ndarray:
    """
    Calculate weekly CO2 footprint based on lifestyle factors.
    Uses approximate real-world emission factors.
    """
    co2_footprint = np.zeros(len(df))
    
    # Transportation emissions (kg CO2/week)
    # Car: ~0.192 kg/km (petrol average, UK DEFRA 2023)
    # Public transport (bus/rail avg): ~0.089 kg/km ~ 0.4 kg/hour (assuming 5 km/hr)
    co2_footprint += df['weekly_car_km'] * 0.192
    co2_footprint += df['weekly_public_transport_hours'] * 0.4
    
    # Diet emissions (kg CO2/meal, averaged from studies)
    # Beef: ~7.0 kg, Chicken: ~1.5 kg, Vegetarian: ~0.5 kg
    co2_footprint += df['beef_meals_per_week'] * 7.0
    co2_footprint += df['chicken_meals_per_week'] * 1.5
    co2_footprint += df['vegetarian_meals_per_week'] * 0.5
    
    # Energy emissions (weekly, divide monthly by ~4.3)
    # Electricity (UK grid 2022 avg): ~0.193 kg/kWh
    # Natural gas: ~0.184 kg/kWh
    co2_footprint += (df['monthly_electricity_kwh'] / 4.3) * 0.193
    co2_footprint += (df['monthly_gas_kwh'] / 4.3) * 0.184
    
    # Shopping emissions (approximate: £1 ~ 0.6 kg CO2, consumption studies)
    co2_footprint += df['weekly_shopping_spend'] * 0.6
    
    # Flight emissions (weekly avg from annual)
    # Average short-haul flight ~250 kg, long-haul ~1,000 kg, assume blended ~500 kg
    co2_footprint += (df['flights_per_year'] * 500) / 52
    
    # Noise for realism
    noise = np.random.normal(0, 3, len(df))
    co2_footprint += noise
    
    # Ensure no negatives
    co2_footprint = np.maximum(co2_footprint, 10)  # Min baseline
    
    return co2_footprint




def plot_dataset_overview(df: pd.DataFrame, save_plots: bool = True):
    """
    Create compact overview plots of the carbon footprint dataset.
    Shows distributions and relationships in a 2x3 grid.
    """
    print("📊 Creating dataset overview plots...")
    
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Carbon Footprint Dataset Overview', fontsize=16, fontweight='bold')
    
    # 1. CO2 distribution
    axes[0,0].hist(df['weekly_co2_kg'], bins=50, alpha=0.7, color='red')
    axes[0,0].set_title('Weekly CO2 Footprint Distribution')
    axes[0,0].set_xlabel('CO2 (kg/week)')
    axes[0,0].set_ylabel('Frequency')
    
    # 2. Transport mode breakdown
    transport_counts = df['primary_transport_mode'].value_counts()
    axes[0,1].pie(transport_counts.values, labels=transport_counts.index, autopct='%1.1f%%')
    axes[0,1].set_title('Primary Transport Mode')
    
    # 3. Diet vs CO2 scatter
    axes[0,2].scatter(df['beef_meals_per_week'], df['weekly_co2_kg'], alpha=0.5, s=10)
    axes[0,2].set_title('Beef Consumption vs CO2')
    axes[0,2].set_xlabel('Beef meals/week')
    axes[0,2].set_ylabel('CO2 (kg/week)')
    
    # 4. Energy usage correlation
    axes[1,0].scatter(df['monthly_electricity_kwh'], df['weekly_co2_kg'], alpha=0.5, s=10, color='orange')
    axes[1,0].set_title('Electricity vs CO2')
    axes[1,0].set_xlabel('Monthly electricity (kWh)')
    axes[1,0].set_ylabel('CO2 (kg/week)')
    
    # 5. Shopping impact
    axes[1,1].scatter(df['weekly_shopping_spend'], df['weekly_co2_kg'], alpha=0.5, s=10, color='green')
    axes[1,1].set_title('Shopping vs CO2')
    axes[1,1].set_xlabel('Weekly spend (£)')
    axes[1,1].set_ylabel('CO2 (kg/week)')
    
    # 6. Feature correlation heatmap (key features only)
    key_features = ['weekly_car_km', 'beef_meals_per_week', 'chicken_meals_per_week','vegetarian_meals_per_week',
                   'monthly_electricity_kwh','monthly_gas_kwh', 'weekly_shopping_spend', 'flights_per_year', 'weekly_co2_kg']
    corr_matrix = df[key_features].corr()
    
    # Create cleaner heatmap
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # Hide upper triangle
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r', 
                center=0, ax=axes[1,2], cbar_kws={'shrink': 0.6},
                xticklabels=[col.replace('_', '\n').replace('per', '/') for col in key_features],
                yticklabels=[col.replace('_', '\n').replace('per', '/') for col in key_features])
    axes[1,2].set_title('Feature Correlations (Lower Triangle)')
    axes[1,2].tick_params(axis='x', rotation=45, labelsize=8)
    axes[1,2].tick_params(axis='y', rotation=0, labelsize=8)
    
    plt.tight_layout()
    
    if save_plots:
        plot_path = os.path.join(SYNTHETIC_DATA_DIR, 'dataset_overview.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📈 Plots saved to: {plot_path}")
    
    plt.show()
    
    # Print key statistics
    print("\n📋 Dataset Summary:")
    print(f"Average weekly CO2: {df['weekly_co2_kg'].mean():.1f} kg")
    print(f"CO2 range: {df['weekly_co2_kg'].min():.1f} - {df['weekly_co2_kg'].max():.1f} kg")
    print(f"Most common transport: {df['primary_transport_mode'].mode()[0]}")

def save_synthetic_dataset(df: pd.DataFrame, filename: str = "synthetic_carbon_footprint.csv"):
    """Save the dataset to the synthetic data directory"""
    filepath = os.path.join(SYNTHETIC_DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"💾 Dataset saved to: {filepath}")
    return filepath

if __name__ == "__main__":
    # Create and save dataset
    dataset = create_synthetic_dataset(SYNTHETIC_DATA_CONFIG['n_samples'])
    save_synthetic_dataset(dataset)
    
    plot_dataset_overview(dataset)
    
    # Show basic info
    print("\n📊 Dataset Overview:")
    print(f"Shape: {dataset.shape}")
    print(f"Columns: {list(dataset.columns)}")
    print(f"\nFirst 3 rows:")
    print(dataset.head(3))
    print(f"\nTarget statistics (weekly_co2_kg):")
    print(dataset['weekly_co2_kg'].describe())
