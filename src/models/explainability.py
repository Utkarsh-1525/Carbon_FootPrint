"""
Enhanced Model explainability using SHAP for carbon footprint predictions
Updated to work with enhanced baseline model and comprehensive feature analysis
"""
import pandas as pd
import numpy as np
import os
import sys
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import PROCESSED_DATA_DIR

class CarbonFootprintExplainer:
    """
    Enhanced explainability class for carbon footprint ML model using SHAP
    Aligned with enhanced baseline model and comprehensive feature engineering
    """
    
    def __init__(self):
        self.model = None
        self.explainer = None
        self.X_test = None
        self.y_test = None
        self.feature_names = None
        self.scaler = None
        self.feature_importance = None
        
    def load_model_and_data(self):
        """Load trained model and test data"""
        print("📂 Loading enhanced model and data for explainability...")
        
        try:
            # Load enhanced model with updated filename
            models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'models')
            model_path = os.path.join(models_dir, 'xgboost_carbon_footprint_baseline.pkl')
            
            if not os.path.exists(model_path):
                # Fallback to old filename
                model_path = os.path.join(models_dir, 'xgboost_baseline.pkl')
            
            self.model = joblib.load(model_path)
            
            # Load scaler
            scaler_path = os.path.join(models_dir, 'feature_scaler.pkl')
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
            
            # Load feature importance for context
            importance_path = os.path.join(models_dir, 'feature_importance_analysis.csv')
            if os.path.exists(importance_path):
                self.feature_importance = pd.read_csv(importance_path)
            
            # Load test data
            self.X_test = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "X_test.csv"))
            self.y_test = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "y_test.csv")).iloc[:, 0]
            
            self.feature_names = list(self.X_test.columns)
            
            print(f"✅ Enhanced model and data loaded successfully!")
            print(f"   Test samples: {self.X_test.shape[0]}")
            print(f"   Features: {self.X_test.shape[1]}")
            print(f"   Model type: {type(self.model).__name__}")
            
            # Validate feature alignment
            expected_categories = ['transport_', 'meals_per_week', 'electricity', 'gas', 'shopping', 'flights']
            found_categories = {cat: any(cat in f for f in self.feature_names) for cat in expected_categories}
            print(f"   Feature categories found: {sum(found_categories.values())}/{len(expected_categories)}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading model/data: {e}")
            print("   Please ensure baseline_model.py has been run successfully")
            return False
    
    def create_shap_explainer(self, sample_size=8000):
        """Create SHAP explainer for the model with enhanced background sampling"""
        print(f"🔍 Creating SHAP explainer with {sample_size} background samples...")
        
        try:
            # Load training data for background
            X_train = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "X_train.csv"))
            
            # Use stratified sampling based on CO2 levels for better representation
            y_train = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "y_train.csv")).iloc[:, 0]
            
            # Create diverse background sample
            n_samples = min(sample_size, len(X_train))
            
            # Sample from different CO2 ranges for better representation
            low_co2 = y_train < y_train.quantile(0.33)
            mid_co2 = (y_train >= y_train.quantile(0.33)) & (y_train < y_train.quantile(0.67))
            high_co2 = y_train >= y_train.quantile(0.67)
            
            # Balanced sampling
            n_per_group = n_samples // 3
            low_sample = X_train[low_co2].sample(n=min(n_per_group, sum(low_co2)), random_state=42)
            mid_sample = X_train[mid_co2].sample(n=min(n_per_group, sum(mid_co2)), random_state=42)
            high_sample = X_train[high_co2].sample(n=min(n_samples - len(low_sample) - len(mid_sample), sum(high_co2)), random_state=42)
            
            background_data = pd.concat([low_sample, mid_sample, high_sample], ignore_index=True)
            
            print(f"   Background sample: {len(background_data)} samples")
            print(f"   CO2 range: {y_train[background_data.index].min():.1f} - {y_train[background_data.index].max():.1f} kg/week")
            
            # Create TreeExplainer for XGBoost
            self.explainer = shap.TreeExplainer(self.model, background_data)
            
            print("✅ Enhanced SHAP explainer created successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Error creating explainer: {e}")
            return False
        
    def calculate_shap_values(self, sample_size=None, random_state=42):
        """Calculate SHAP values for test data with progress tracking"""
        if self.explainer is None:
            print("❌ Please create explainer first!")
            return None
        
        print("🔄 Calculating SHAP values...")
        
        # Use subset of test data for speed (optional)
        if sample_size and sample_size < len(self.X_test):
            test_sample = self.X_test.sample(n=sample_size, random_state=random_state)
            corresponding_y = self.y_test[test_sample.index]
        else:
            test_sample = self.X_test
            corresponding_y = self.y_test
        
        try:
            # Calculate SHAP values with progress indication
            print(f"   Processing {len(test_sample)} samples...")
            shapp_values = self.explainer.shap_values(test_sample)
            
            print(f"✅ SHAP values calculated successfully!")
            print(f"   Shape: {shapp_values.shape}")
            print(f"   Mean absolute SHAP value: {np.abs(shapp_values).mean():.3f}")
            
            return test_sample, corresponding_y,shapp_values
            
        except Exception as e:
            print(f"❌ Error calculating SHAP values: {e}")
            return None, None
    
    def get_feature_importance_shap(self, shapp_values):
        """Get comprehensive global feature importance based on SHAP values"""
        print("📊 Analyzing global feature importance with SHAP...")
        
        if shapp_values is None:
            print("❌ SHAP values not calculated!")
            return None
        
        # Calculate mean absolute SHAP values
        mean_shap = np.abs(shapp_values).mean(axis=0)
        
        # Create comprehensive importance DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'shap_importance': mean_shap,
            'shap_importance_pct': (mean_shap / mean_shap.sum()) * 100
        }).sort_values('shap_importance', ascending=False)
        
        # Add cumulative importance
        importance_df['cumulative_pct'] = importance_df['shap_importance_pct'].cumsum()
        
        # Add feature categories
        importance_df['category'] = importance_df['feature'].apply(self._categorize_feature)
        
        print("\n🏆 Top 15 Features by SHAP Importance:")
        print("    Rank | Feature                    | SHAP Score | % Contrib | Category")
        print("    " + "-" * 75)
        
        for i, (_, row) in enumerate(importance_df.head(15).iterrows(), 1):
            feature_name = row['feature'][:25]
            shap_score = row['shap_importance']
            pct_contrib = row['shap_importance_pct']
            category = row['category']
            
            print(f"    {i:4d} | {feature_name:<25} | {shap_score:8.4f} | {pct_contrib:7.2f}% | {category}")
        
        # Category-wise analysis
        category_importance = importance_df.groupby('category')['shap_importance_pct'].sum().sort_values(ascending=False)
        
        print(f"\n🏷️  Feature Category Analysis (SHAP-based):")
        for category, importance in category_importance.items():
            print(f"    {category:<15}: {importance:6.2f}% of total importance")
        
        # Compare with XGBoost importance if available
        if self.feature_importance is not None:
            print(f"\n📈 Importance Comparison Available:")
            print(f"    XGBoost feature importance loaded for comparison")
            importance_df['xgb_importance'] = importance_df['feature'].map(
                dict(zip(self.feature_importance['feature'], self.feature_importance['importance_pct']))
            ).fillna(0)
        
        return importance_df
    
    def _categorize_feature(self, feature_name):
        """Categorize features for better analysis"""
        if 'transport_' in feature_name or 'car_km' in feature_name or 'public_transport' in feature_name or 'transport_intensity' in feature_name:
            return 'Transport'
        elif 'meals' in feature_name or 'meat_ratio' in feature_name:
            return 'Diet'
        elif 'electricity' in feature_name or 'gas' in feature_name or 'energy' in feature_name:
            return 'Energy'
        elif 'shopping' in feature_name or 'flights' in feature_name or 'lifestyle' in feature_name:
            return 'Lifestyle'
        else:
            return 'Other'
    

    def explain_individual_prediction(self, sample_idx=0, shapp_values=None, test_sample=None, corresponding_y=None):
        """Explain a single prediction with enhanced insights"""
        if shapp_values is None:
            print("❌ Please calculate SHAP values first!")
            return None

        if test_sample is None:
            sample = self.X_test.iloc[[sample_idx]]
            actual_co2 = self.y_test.iloc[sample_idx]
        else:
            sample = test_sample.iloc[[sample_idx]]
            actual_co2 = corresponding_y.iloc[sample_idx]

        print(f"\n🔍 Detailed Prediction Explanation for Sample {sample_idx}:")
        print("=" * 60)

        predicted_co2 = self.model.predict(sample)[0]
        error = abs(actual_co2 - predicted_co2)
        error_pct = (error / actual_co2) * 100

        print(f"   📊 Prediction Summary:")
        print(f"      Actual CO2:     {actual_co2:.1f} kg/week")
        print(f"      Predicted CO2:  {predicted_co2:.1f} kg/week")
        print(f"      Absolute Error: {error:.1f} kg/week ({error_pct:.1f}%)")

        if error <= 5:
            quality = "🎯 Excellent"
        elif error <= 10:
            quality = "👍 Good"
        elif error <= 20:
            quality = "👌 Fair"
        else:
            quality = "⚠️ Poor"
        print(f"      Prediction Quality: {quality}")

        shap_idx = sample_idx
        sample_shap = shapp_values[shap_idx]
        base_value = self.explainer.expected_value

        print(f"\n   🧮 SHAP Analysis:")
        print(f"      Base prediction: {base_value:.1f} kg/week (population average)")
        print(f"      Total SHAP contribution: {sample_shap.sum():.1f} kg/week")
        print(f"      Final prediction: {base_value + sample_shap.sum():.1f} kg/week")

        feature_contributions = pd.DataFrame({
            'feature': self.feature_names,
            'shap_value': sample_shap,
            'feature_value': sample.iloc[0].values,
            'category': [self._categorize_feature(f) for f in self.feature_names]
        })

        feature_contributions['abs_shap'] = np.abs(feature_contributions['shap_value'])
        top_contributors = feature_contributions.sort_values('abs_shap', ascending=False).head(8)

        print(f"\n   🎯 Top 8 Contributing Factors:")
        print("      Feature                  | Value    | Impact   | Effect")
        print("      " + "-" * 55)
        for _, row in top_contributors.iterrows():
            direction = "↑ increases" if row['shap_value'] > 0 else "↓ decreases"
            impact_magnitude = "strong" if abs(row['shap_value']) > 5 else "moderate" if abs(row['shap_value']) > 2 else "small"
            feature_display = row['feature'][:20]
            print(f"      {feature_display:<20} | {row['feature_value']:7.2f} | {row['shap_value']:+6.1f} | {direction} ({impact_magnitude})")

        category_impact = feature_contributions.groupby('category')['shap_value'].sum().sort_values(key=abs, ascending=False)
        print(f"\n   🏷️  Impact by Category:")
        for category, impact in category_impact.items():
            if abs(impact) > 1:
                direction = "increases" if impact > 0 else "reduces"
                print(f"      {category:<12}: {direction} footprint by {abs(impact):4.1f} kg/week")

        return {
            'sample_idx': sample_idx,
            'actual': actual_co2,
            'predicted': predicted_co2,
            'error': error,
            'error_pct': error_pct,
            'base_value': base_value,
            'top_contributors': top_contributors,
            'category_impact': category_impact,
            'sample_data': sample,
            'quality': quality,
            "Total_SHAP": sample_shap.sum()
        }

    
    def get_lifestyle_insights(self, sample_idx=0, test_sample=None, corresponding_y=None, explanation=None):
        """Get comprehensive human-readable insights about lifestyle impact"""
        if explanation is None:
            explanation = self.explain_individual_prediction(sample_idx, test_sample, corresponding_y)
    
        if explanation is None:
            return None
        
        print(f"\n🌍 Personalized Lifestyle Impact Analysis:")
        print("=" * 50)
        
        insights = []
        sample_data = explanation['sample_data'].iloc[0]
        
        # Generate insights from top contributors
        for _, row in explanation['top_contributors'].head(6).iterrows():
            feature = row['feature']
            value = row['feature_value']
            impact = row['shap_value']
            
            insight = self._get_enhanced_feature_insight(feature, value, impact, sample_data)
            if insight:
                insights.append(insight)
                impact_icon = "🔴" if impact > 5 else "🟡" if impact > 0 else "🟢"
                print(f"   {impact_icon} {insight}")
        
        # Overall lifestyle assessment
        total_above_average = explanation['category_impact'].sum()
        footprint_level = self._assess_footprint_level(explanation['actual'],explanation['base_value'])
        
        print(f"\n📈 Overall Assessment:")
        print(f"   Your carbon footprint: {explanation['actual']:.1f} kg CO2/week")
        print(f"   Population average: {explanation['base_value']:.1f} kg CO2/week")
        print(f"   Your footprint is {footprint_level}")
        
        return {
            'insights': insights,
            'footprint_level': footprint_level,
            'total_impact': total_above_average,
            'prediction_quality': explanation['quality']
        }
    
    def _get_enhanced_feature_insight(self, feature, value, impact, sample_data):
        """Convert SHAP results to detailed human-readable insights"""
        
        if abs(impact) < 1.5:  # Ignore very small impacts
            return None
        
        impact_size = "significantly" if abs(impact) > 8 else "moderately" if abs(impact) > 4 else "slightly"
        direction = "increasing" if impact > 0 else "reducing"
        
        # Enhanced feature-specific insights
        if 'beef_meals' in feature:
            if value > 4:
                return f"High beef consumption ({value:.0f} meals/week) is {impact_size} {direction} your footprint by {abs(impact):.1f} kg CO2/week - consider reducing red meat"
            elif value > 0:
                return f"Moderate beef consumption ({value:.0f} meals/week) contributes {abs(impact):.1f} kg CO2/week to your footprint"
            else:
                return f"No beef consumption is helping keep your dietary footprint low"
        
        elif 'chicken_meals' in feature:
            if value > 6:
                return f"High poultry consumption ({value:.0f} meals/week) adds {abs(impact):.1f} kg CO2/week - still better than beef!"
            
        elif 'vegetarian_meals' in feature:
            if value > 10:
                return f"High vegetarian meal frequency ({value:.0f}/week) is helping reduce your footprint by {abs(impact):.1f} kg CO2/week"
        
        elif 'weekly_car_km' in feature:
            if value > 150:
                return f"High car usage ({value:.0f} km/week) is {impact_size} {direction} your footprint by {abs(impact):.1f} kg CO2/week - consider carpooling or public transport"
            elif value > 50:
                return f"Moderate car usage ({value:.0f} km/week) contributes {abs(impact):.1f} kg CO2/week - room for improvement"
            else:
                return f"Low car usage ({value:.0f} km/week) is excellent for your carbon footprint"
        
        elif 'flights_per_year' in feature:
            if value > 3:
                return f"Frequent flying ({value:.0f} flights/year) is {impact_size} {direction} your footprint by {abs(impact):.1f} kg CO2/week - biggest impact factor"
            elif value > 0:
                return f"Occasional flying ({value:.0f} flights/year) adds {abs(impact):.1f} kg CO2/week - consider alternatives for short trips"
            else:
                return f"No air travel keeps your transport footprint low"
        
        elif 'weekly_shopping_spend' in feature:
            if value > 150:
                return f"High consumption spending (£{value:.0f}/week) is {impact_size} {direction} your footprint by {abs(impact):.1f} kg CO2/week"
            elif value > 75:
                return f"Moderate shopping (£{value:.0f}/week) has moderate impact - consider sustainable brands"
        
        elif 'weekly_electricity_kwh' in feature or 'monthly_electricity_kwh' in feature:
            weekly_val = value if 'weekly' in feature else value / 4.3
            if weekly_val > 100:
                return f"High electricity usage ({weekly_val:.0f} kWh/week) is {impact_size} {direction} your footprint by {abs(impact):.1f} kg CO2/week - consider energy efficiency"
            elif weekly_val > 60:
                return f"Moderate electricity usage - consider LED bulbs and efficient appliances"
        
        elif 'transport_car' in feature and value > 0:
            return f"Car as primary transport is {direction} your footprint by {abs(impact):.1f} kg CO2/week - consider alternatives"
        
        elif 'transport_public_transport' in feature and value > 0:
            return f"Using public transport as primary mode is helping reduce your footprint"
        
        elif 'transport_bike' in feature and value > 0:
            return f"Cycling as primary transport is excellent - reducing footprint significantly"
        
        elif 'transport_walk' in feature and value > 0:
            return f"Walking as primary transport has minimal carbon impact - great choice!"
        
        elif 'meat_ratio' in feature:
            if value > 0.7:
                return f"High meat consumption ratio ({value:.1%}) significantly impacts your diet footprint"
            elif value < 0.3:
                return f"Low meat consumption ratio ({value:.1%}) is helping reduce your footprint"
        
        elif 'lifestyle_impact' in feature:
            if value > 200:
                return f"High-impact lifestyle choices are adding {abs(impact):.1f} kg CO2/week to your footprint"
        
        # Generic insight for other features
        clean_name = feature.replace('_', ' ').replace('per week', '/week').replace('per year', '/year').title()
        return f"{clean_name} ({value:.1f}) is {impact_size} {direction} your footprint by {abs(impact):.1f} kg CO2/week"
    
    def _assess_footprint_level(self, actual_footprint, base_value):
        """Assess the overall footprint level"""
        if actual_footprint < 50:
            return "🟢 well below average (excellent!)"
        elif actual_footprint < 110:
            return "🟡 below average (good)"
        elif actual_footprint < base_value :
            return "🟠 around average"
        elif actual_footprint < 150:
            return "🟠 above average"
        else:
            return "🔴 significantly above average (consider major changes)"
    
    def compare_scenarios(self, base_sample_idx=0, modifications=None):
        """Compare different lifestyle scenarios using SHAP"""
        if modifications is None:
            modifications = {
                'reduce_beef': {'beef_meals_per_week': -2},
                'less_driving': {'weekly_car_km': -50},
                'no_flights': {'flights_per_year': 0}
            }
        
        print(f"\n🔄 Scenario Analysis for Sample {base_sample_idx}:")
        print("=" * 50)
        
        # Get base scenario
        base_sample = self.X_test.iloc[base_sample_idx:base_sample_idx+1].copy()
        base_prediction = self.model.predict(base_sample)[0]
        
        print(f"📊 Current footprint: {base_prediction:.1f} kg CO2/week")
        print(f"\n🎯 Potential improvements:")
        
        scenarios = {}
        for scenario_name, changes in modifications.items():
            # Create modified sample
            modified_sample = base_sample.copy()
            
            for feature, change in changes.items():
                if feature in modified_sample.columns:
                    if isinstance(change, (int, float)) and change == 0:
                        # Set to zero
                        modified_sample[feature] = 0
                    elif isinstance(change, (int, float)) and change < 0:
                        # Reduce by amount (ensure not negative)
                        new_val = max(0, modified_sample[feature].iloc[0] + change)
                        modified_sample[feature] = new_val
                    else:
                        modified_sample[feature] = change
            
            # Predict new footprint
            new_prediction = self.model.predict(modified_sample)[0]
            reduction = base_prediction - new_prediction
            reduction_pct = (reduction / base_prediction) * 100
            
            scenarios[scenario_name] = {
                'prediction': new_prediction,
                'reduction': reduction,
                'reduction_pct': reduction_pct,
                'changes': changes
            }
            
            if reduction > 0:
                print(f"   • {scenario_name.replace('_', ' ').title()}: "
                      f"{new_prediction:.1f} kg/week (-{reduction:.1f} kg, -{reduction_pct:.1f}%)")
            else:
                print(f"   • {scenario_name.replace('_', ' ').title()}: "
                      f"{new_prediction:.1f} kg/week (+{abs(reduction):.1f} kg, +{abs(reduction_pct):.1f}%)")
        
        return scenarios


if __name__ == "__main__":
    print("🎯 Starting Enhanced SHAP Explainability Analysis...\n")
    
    # Create enhanced explainer
    explainer = CarbonFootprintExplainer()
    
    # Load model and data
    if explainer.load_model_and_data():
        # Create SHAP explainer with better sampling
        if explainer.create_shap_explainer(sample_size=8000):
            
            # Calculate SHAP values on representative sample
            test_sample, corresponding_y,shapp_values = explainer.calculate_shap_values(sample_size=2000)
            
            if test_sample is not None:
                # Global feature importance analysis
                importance = explainer.get_feature_importance_shap(shapp_values)
                
                # Detailed individual explanations
                print(f"\n{'='*70}")
                print("INDIVIDUAL PREDICTION EXPLANATIONS")
                print(f"{'='*70}")
                
                # Analyze diverse samples (high, medium, low footprint)
                sample_indices = [0, len(test_sample)//2, len(test_sample)-1]
                
                for i, idx in enumerate(sample_indices):
                    if idx < len(test_sample):
                        print(f"\n--- Analysis {i+1}/3 ---")
                        explanation=explainer.explain_individual_prediction(idx,shapp_values,test_sample, corresponding_y)
                        insights = explainer.get_lifestyle_insights(idx, test_sample, corresponding_y,explanation)
                        
                        # Scenario analysis for first sample
                        if i == 0:
                            explainer.compare_scenarios(idx)
                        
                        print("-" * 70)
                
                print("🎉 Enhanced SHAP analysis complete!")
                print("📈 Key insights generated for:")
                print("   • Global feature importance ranking")
                print("   • Individual prediction explanations") 
                print("   • Personalized lifestyle recommendations")
                print("   • Scenario-based impact analysis")
                
            
            else:
                print("❌ Failed to calculate SHAP values")
        else:
            print("❌ Failed to create SHAP explainer")
    else:
        print("❌ Could not load model. Please run baseline_model.py first.")