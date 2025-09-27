"""
Dynamic ML-Powered Carbon Footprint Recommender - Fixed Version
Uses SHAP explainability for personalized, data-driven recommendations
"""
import pandas as pd
import numpy as np
import os
import sys
import joblib
import shap
import warnings
from typing import List, Dict, Any
import logging
from scipy.stats import percentileofscore

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import PROCESSED_DATA_DIR

class DynamicCarbonRecommender:
    """Dynamic ML-powered recommender using SHAP explainability"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.explainer = None
        self.feature_names = None
        self.baseline_footprint = None
        self.feature_stats = None
        self.X_train=None
        self.recommendation_rules = self._initialize_dynamic_rules()
        
    def _initialize_dynamic_rules(self):
         return {
            'transport': {
                'weekly_car_km': {
                    'thresholds': [30, 50, 100, 200, 400],
                    'reductions': [0.1, 0.15, 0.25, 0.35, 0.5],
                    'actions': [
                        'Walk or cycle for short trips under 2 km',
                        'Combine trips and work from home 1 day/week',
                        'Use public transport for 25% of journeys',
                        'Consider carpooling or switching to an EV hybrid',
                        'Transition fully to EV or reduce driving to essentials'
                    ]
                },
                'flights_per_year': {
                    'thresholds': [1, 2, 3, 6, 10],
                    'reductions': [0.15, 0.2, 0.3, 0.4, 0.55],
                    'actions': [
                        'Replace short-haul flights with train or bus',
                        'Choose closer destinations when possible',
                        'Combine business trips and use video conferencing',
                        'Offset flights and prioritize direct flights',
                        'Limit to essential long-haul flights only'
                    ]
                }
            },
            'diet': {
                'beef_meals_per_week': {
                    'thresholds': [1, 2, 3, 4, 7],
                    'reductions': [0.2, 0.3, 0.45, 0.55, 0.7],
                    'actions': [
                        'Replace 1 beef meal with chicken or fish',
                        'Try "Meatless Monday" and plant-based alternatives',
                        'Reduce to max 2 beef meals per week',
                        'Explore plant proteins and diversify proteins',
                        'Adopt mostly vegetarian diet with beef as rare treat'
                    ]
                },
                'chicken_meals_per_week': {
                    'thresholds': [2, 3, 4, 6, 8],
                    'reductions': [0.1, 0.15, 0.25, 0.35, 0.45],
                    'actions': [
                        'Add 1-2 plant-based meals per week',
                        'Replace 20% with beans, lentils, or tofu',
                        'Replace 30% with fish and vegetarian options',
                        'Diversify proteins: eggs, fish, legumes',
                        'Move toward flexitarian diet with fewer poultry meals'
                    ]
                }
            },
            'energy': {
                'monthly_electricity_kwh': {
                    'thresholds': [100, 150, 300, 450, 650],
                    'reductions': [0.1, 0.15, 0.25, 0.35, 0.45],
                    'actions': [
                        'Turn off idle devices and switch to LEDs',
                        'Unplug chargers, use power strips',
                        'Upgrade to efficient appliances and smart thermostat',
                        'Consider solar panels and energy-efficient AC',
                        'Shift to renewable energy plan if available'
                    ]
                },
                'monthly_gas_kwh': {
                    'thresholds': [100, 150, 300, 450, 580],
                    'reductions': [0.1, 0.15, 0.25, 0.35, 0.45],
                    'actions': [
                        'Lower thermostat 1–2°C and wear warmer clothes',
                        'Improve insulation and seal air leaks',
                        'Upgrade heating system to high-efficiency',
                        'Install smart heating controls',
                        'Consider a heat pump and renewable heating options'
                    ]
                },
                'total_monthly_energy_kwh': {
                    'thresholds': [250, 300, 450, 650, 900],
                    'reductions': [0.15, 0.2, 0.3, 0.4, 0.5],
                    'actions': [
                        'Monitor usage and switch off unused appliances',
                        'Focus on biggest energy users first',
                        'Comprehensive efficiency audit and upgrades',
                        'Major renovation with renewable systems',
                        'Shift towards net-zero energy home setup'
                    ]
                },
                'weekly_electricity_kwh': {
                    'thresholds': [20, 30, 45, 80, 100],
                    'reductions': [0.1, 0.15, 0.25, 0.35, 0.45],
                    'actions': [
                        'Turn off lights in empty rooms',
                        'Switch to LED bulbs and unplug devices',
                        'Use efficient appliances and reduce dryer use',
                        'Smart thermostat and solar adoption',
                        'Major overhaul to renewable-only electricity'
                    ]
                },
                'weekly_gas_kwh': {
                    'thresholds': [25, 35, 55, 85, 110],
                    'reductions': [0.1, 0.15, 0.25, 0.35, 0.45],
                    'actions': [
                        'Lower thermostat by 1°C',
                        'Improve insulation and seal leaks',
                        'Upgrade boiler or heater',
                        'Install smart heating system',
                        'Switch to renewable/low-carbon heating options'
                    ]
                }
            },
            'lifestyle': {
                'weekly_shopping_spend': {
                    'thresholds': [40, 60, 110, 150, 200],
                    'reductions': [0.1, 0.15, 0.25, 0.35, 0.45],
                    'actions': [
                        'Plan shopping to avoid waste',
                        'Buy local and seasonal products',
                        'Choose quality over quantity and repair items',
                        'Adopt minimalist approach and buy second-hand',
                        'Drastically cut non-essential shopping and fast fashion'
                    ]
                }
            }
        }

    
    def load_artifacts(self):
        """Load model, scaler, and create SHAP explainer"""
        try:
            models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'models')
            
            self.model = joblib.load(os.path.join(models_dir, 'xgboost_carbon_footprint_baseline.pkl'))
            self.scaler = joblib.load(os.path.join(PROCESSED_DATA_DIR, "scaler.pkl"))
            
            self.X_train = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "X_train.csv"))
            self.y_train = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "y_train.csv")).iloc[:, 0]
            
            self.feature_names = list(self.X_train.columns)
            self.baseline_footprint = self.y_train.median()
            self.feature_stats = {
                'percentiles': {p: self.X_train.quantile(p/100).to_dict() for p in [15, 25, 50, 70, 85,95]},
                'mean': self.X_train.mean().to_dict(),
                'std': self.X_train.std().to_dict()
            }
            
            background = self.X_train.sample(n=min(100, len(self.X_train)), random_state=42)
            self.explainer = shap.TreeExplainer(self.model, background)
            
            logger.info(f"Artifacts loaded. Features: {len(self.feature_names)}, Baseline: {self.baseline_footprint:.1f}")
            return True
            
        except Exception as e:
            logger.error(f"Loading error: {e}")
            return False
    
    def predict_co2_footprint(self, lifestyle_data):
        """Predict CO2 footprint with robust feature handling"""
        df = pd.DataFrame([lifestyle_data])
        for feature in self.feature_names:
            if feature not in df.columns:
                df[feature] = 0.0
        df = df[self.feature_names]
        df_scaled = self.scaler.transform(df)
        return max(self.model.predict(df_scaled)[0], 0)
    
    def get_shap_impact(self, lifestyle_data):
        """Get SHAP values and impact analysis"""
        df = pd.DataFrame([lifestyle_data])
        for feature in self.feature_names:
            if feature not in df.columns:
                df[feature] = 0.0
        df = df[self.feature_names]
        df_scaled = self.scaler.transform(df)
        
        shap_values = self.explainer.shap_values(df_scaled)[0]
        
        return pd.DataFrame({
            'feature': self.feature_names,
            'value': df.iloc[0].values,
            'shap_impact': shap_values,
            'abs_impact': np.abs(shap_values)
        }).sort_values('abs_impact', ascending=False)
    
    def _get_category_for_feature(self, feature):
        """Get category for any feature name"""
        feature_lower = feature.lower()
        if any(x in feature_lower for x in ['car', 'transport', 'flight']):
            return 'transport'
        elif any(x in feature_lower for x in ['beef', 'chicken', 'meat', 'meal']):
            return 'diet'
        elif any(x in feature_lower for x in ['electricity', 'gas', 'energy', 'kwh']):
            return 'energy'
        elif any(x in feature_lower for x in ['shopping', 'spend', 'lifestyle']):
            return 'lifestyle'
        return 'other'
    
    def _get_dynamic_recommendation(self, feature, value, shap_impact):
        """Generate dynamic recommendation with flexible feature matching"""
        if value <= 0:
            return None
        
        category = self._get_category_for_feature(feature)
        rules = None
        
        # Direct feature name match first
        if category in self.recommendation_rules and feature in self.recommendation_rules[category]:
            rules = self.recommendation_rules[category][feature]
        else:
            # Pattern matching for similar features
            for cat, features in self.recommendation_rules.items():
                for rule_feature, rule_data in features.items():
                    if (category == cat and 
                        (rule_feature.replace('_', '').replace('monthly', '').replace('weekly', '') in 
                         feature.replace('_', '').replace('monthly', '').replace('weekly', ''))):
                        rules = rule_data
                        break
                if rules:
                    break
        
        if not rules:
            return None
        
        # Find appropriate threshold and action
        thresholds = rules['thresholds']
        reductions = rules['reductions']
        actions = rules['actions']
        
        level = 0
        for i, threshold in enumerate(thresholds):
            if value > threshold:
                level = i + 1
        
        if level == 0:
            return None
        
        # Get reduction and action
        reduction_pct = reductions[min(level - 1, len(reductions) - 1)]
        action = actions[min(level - 1, len(actions) - 1)]
        
        # Calculate metrics
        user_percentile = self._get_user_percentile(feature, value)
        difficulty = self._calculate_difficulty(reduction_pct, user_percentile)
        name = self._generate_dynamic_name(feature, level, category)
        
        return {
            'feature': feature,
            'reduction_pct': reduction_pct,
            'action': action,
            'difficulty': difficulty,
            "shap_impact": shap_impact,
            'name': name,
            'category': category.title(),
            'level': level,
            'user_percentile': user_percentile
        }
    

    def _get_user_percentile(self, feature, value):
        percentiles = self.feature_stats['percentiles']
    
        if value <= percentiles[15][feature]:
            return 15
        elif value <= percentiles[25][feature]:
            return 25
        elif value <= percentiles[50][feature]:
            return 50
        elif value <= percentiles[70][feature]:
            return 70
        elif value <= percentiles[85][feature]:
            return 85
        else:
            return 95


    
    def _calculate_difficulty(self, reduction_pct, user_percentile):
        """Calculate difficulty based on reduction and user's current level"""
        
        if reduction_pct < 0.10 and user_percentile < 50:
            return "Easy Enough"
        elif reduction_pct < 0.15 and user_percentile < 70:
            return "You can do it"
        else:
            return "Hard"
    
    def _generate_dynamic_name(self, feature, level, category):
            feature_names = {
                'transport': {
                    'weekly_car_km': [
                        'Optimize Car Usage',
                        'Reduce Car Dependence',
                        'Transform Transportation',
                        'Adopt Car-Free Days',
                        'Go Electric or Hybrid'
                    ],
                    'flights_per_year': [
                        'Smart Flight Planning',
                        'Reduce Air Travel',
                        'Minimize Flying',
                        'Choose Train Alternatives',
                        'Go Low-Carbon Travel'
                    ]
                },
                'diet': {
                    'beef_meals_per_week': [
                        'Reduce Beef Intake',
                        'Cut Red Meat',
                        'Plant-Forward Diet',
                        'Adopt Flexitarian Eating',
                        'Explore Plant Proteins'
                    ],
                    'chicken_meals_per_week': [
                        'Diversify Proteins',
                        'Add Plant Meals',
                        'Reduce Meat Intake',
                        'Balance Diet with Legumes',
                        'Shift Towards Plant-Based'
                    ]
                },
                'energy': {
                    'monthly_electricity_kwh': [
                        'Save Electricity',
                        'Efficiency Upgrades',
                        'Major Energy Overhaul',
                        'Switch to Renewables',
                        'Electrify Smarter'
                    ],
                    'monthly_gas_kwh': [
                        'Optimize Heating',
                        'Heating Efficiency',
                        'Heating System Upgrade',
                        'Switch to Heat Pump',
                        'Renewable Heating'
                    ],
                    'total_monthly_energy_kwh': [
                        'Energy Efficiency',
                        'Comprehensive Savings',
                        'Energy Transformation',
                        'Whole-Home Retrofit',
                        'Net-Zero Transition'
                    ],
                    'weekly_electricity_kwh': [
                        'Save Electricity',
                        'Efficiency Upgrades',
                        'Major Energy Overhaul',
                        'Smart Energy Use',
                        'Green Power Shift'
                    ],
                    'weekly_gas_kwh': [
                        'Optimize Heating',
                        'Heating Efficiency',
                        'Heating System Upgrade',
                        'Smart Heat Use',
                        'Clean Heating Choices'
                    ]
                },
                'lifestyle': {
                    'weekly_shopping_spend': [
                        'Mindful Consumption',
                        'Sustainable Shopping',
                        'Minimize Consumption',
                        'Buy Local & Seasonal',
                        'Adopt Circular Lifestyle'
                    ]
                }
            }
        
            # Try to find specific feature names first
            if category in feature_names:
                for feat, names in feature_names[category].items():
                    if (feat.replace('_', '').replace('monthly', '').replace('weekly', '') in
                        feature.replace('_', '').replace('monthly', '').replace('weekly', '')):
                        return names[min(level - 1, len(names) - 1)]

            # Fallback to category-based names
            base_names = {
                'transport': [
                    'Optimize Travel',
                    'Reduce Transport',
                    'Transform Mobility',
                    'Adopt Low-Carbon Travel',
                    'Go Sustainable Transit'
                ],
                'diet': [
                    'Adjust Diet',
                    'Cut Meat Intake',
                    'Plant-Forward Eating',
                    'Flexitarian Shift',
                    'Sustainable Nutrition'
                ],
                'energy': [
                    'Save Energy',
                    'Efficiency Upgrades',
                    'Energy Transformation',
                    'Sustainable Power',
                    'Net-Zero Living'
                ],
                'lifestyle': [
                    'Mindful Living',
                    'Sustainable Choices',
                    'Minimize Impact',
                    'Eco-Friendly Lifestyle',
                    'Conscious Living'
                ],
                'other': [
                    'Optimize Usage',
                    'Reduce Impact',
                    'Transform Habits',
                    'Sustainable Habits',
                    'Eco-Transition'
                ]
            }
        
            names = base_names.get(category, base_names['other'])
            return names[min(level - 1, len(names) - 1)]

    
    def generate_recommendations(self, lifestyle_data, max_recommendations=5):
        """Generate dynamic recommendations based on SHAP analysis"""
        current_co2 = self.predict_co2_footprint(lifestyle_data)
        impact_df = self.get_shap_impact(lifestyle_data)
        
        recommendations = []
        
        # Process high-impact features with lower threshold
        high_impact = impact_df[
            (impact_df['shap_impact'] > 0.15) &  # Lower threshold
            (impact_df['value'] > 0)
        ].head(12)  # More candidates
        
        for _, row in high_impact.iterrows():
            feature = row['feature']
            value = row['value']
            impact = row['shap_impact']
            
            rec_data = self._get_dynamic_recommendation(feature, value, impact)
            
            if rec_data:
                result = self._calculate_savings(feature, value, rec_data['reduction_pct'], impact, lifestyle_data)
                savings = result["savings"]
                confidence = result["confidence"]

                
                if savings > 0.15 and confidence>0.8:  # Lower threshold for inclusion
                    recommendations.append({
                        'name': rec_data['name'],
                        'description': f"Current: {value:.1f}. {rec_data['action']}",
                        'category': rec_data['category'],
                        'difficulty': rec_data['difficulty'],
                        'weekly_savings': savings,
                        'annual_savings': savings * 52,
                        'impact':impact,
                        'percentage_reduction': (savings / current_co2) * 100,
                        'confidence': confidence,  # Higher confidence
                        'user_percentile': rec_data['user_percentile']
                    })
        
        # Sort by impact and return top recommendations
        recommendations.sort(key=lambda x: x['weekly_savings'], reverse=True)
        return recommendations[:max_recommendations]
    
    def _calculate_savings(self, feature, current_value, reduction_pct, shap_impact, lifestyle_data):
        try:
            modified_data = lifestyle_data.copy()
            modified_data[feature] = current_value * (1 - reduction_pct)
            modified_data = self._update_derived_features(modified_data)

            original_co2 = self.predict_co2_footprint(lifestyle_data)
            new_co2 = self.predict_co2_footprint(modified_data)
            savings = max(0, original_co2 - new_co2)

        # Confidence derived from shap_impact
            confidence = min(1.0, abs(shap_impact) / (abs(shap_impact) + 1))

        # Use SHAP as backup if prediction shows no difference
            if savings == 0:
                savings = abs(shap_impact) * reduction_pct * 0.8

            return {"savings": savings, "confidence": confidence}

        except Exception:
            savings = abs(shap_impact) * reduction_pct * 0.7
            confidence = 0.3
            return {"savings": savings, "confidence": confidence}

    
    def _update_derived_features(self, data):
        """Update calculated features after modifications"""
        # Energy calculations
        elec = data.get('monthly_electricity_kwh', 0)
        gas = data.get('monthly_gas_kwh', 0)
        data['total_monthly_energy_kwh'] = elec + gas
        data['weekly_electricity_kwh'] = elec / 4.3
        data['weekly_gas_kwh'] = gas / 4.3
        
        # Meal calculations
        beef = data.get('beef_meals_per_week', 0)
        chicken = data.get('chicken_meals_per_week', 0)
        veg = data.get('vegetarian_meals_per_week', 0)
        total_meals = beef + chicken + veg
        
        if total_meals > 0:
            data['total_meals_per_week'] = total_meals
            data['meat_ratio'] = (beef + chicken) / total_meals
        
        return data
    
    def get_quick_analysis(self, lifestyle_data):
        """Get comprehensive analysis with footprint and recommendations"""
        current_co2 = self.predict_co2_footprint(lifestyle_data)
        recommendations = self.generate_recommendations(lifestyle_data)
        
        total_weekly_savings = sum(rec['weekly_savings'] for rec in recommendations)
        
        return {
            'current_footprint_weekly': current_co2,
            'current_footprint_annual': current_co2 * 52,
            'vs_baseline': current_co2 / self.baseline_footprint if self.baseline_footprint > 0 else 1,
            'recommendations': recommendations,
            'total_potential_weekly_savings': total_weekly_savings,
            'total_potential_annual_savings': total_weekly_savings * 52,
            'potential_reduction_percent': (total_weekly_savings / current_co2) * 100 if current_co2 > 0 else 0,
            'user_impact_level': 'High' if current_co2 > self.baseline_footprint * 1.3 else 'Medium' if current_co2 > self.baseline_footprint * 0.8 else 'Low'
        }

# Test the recommender
if __name__ == "__main__":
    print("Testing Fixed Dynamic Carbon Recommender...")
    
    recommender = DynamicCarbonRecommender()
    
    if recommender.load_artifacts():
        test_user = {
            'weekly_car_km': 100.0,
            'beef_meals_per_week': 3.0,
            'chicken_meals_per_week': 4.0,
            'vegetarian_meals_per_week': 8.0,
            'monthly_electricity_kwh': 350.0,  # Higher value to trigger recommendations
            'monthly_gas_kwh': 400.0,          # Higher value to trigger recommendations
            'flights_per_year': 2.0,
            'weekly_shopping_spend': 75.0,
            'weekly_public_transport_hours': 3.0
        }
        
        analysis = recommender.get_quick_analysis(test_user)
        
        print(f"\n=== ANALYSIS RESULTS ===")
        print(f"Current Footprint: {analysis['current_footprint_weekly']:.1f} kg CO2/week")
        print(f"User Impact Level: {analysis['user_impact_level']}")
        print(f"vs Baseline: {analysis['vs_baseline']:.1f}x")
        
        print(f"\n=== RECOMMENDATIONS ===")
        for i, rec in enumerate(analysis['recommendations'], 1):
            print(f"\n{i}. {rec['name']} ({rec['category']}) - {rec['difficulty']}")
            print(f"   {rec['description']}")
            print(f"   💡 Impact: {rec['weekly_savings']:.1f} kg CO2/week ({rec['percentage_reduction']:.1f}%)")
            print(f"   📊 User Percentile: {rec['user_percentile']}th, Confidence: {rec['confidence']:.0%}")
        
        print(f"\n=== TOTAL IMPACT ===")
        print(f"Potential Weekly Savings: {analysis['total_potential_weekly_savings']:.1f} kg CO2")
        print(f"Potential Annual Savings: {analysis['total_potential_annual_savings']:.0f} kg CO2")
        print(f"Total Reduction Potential: {analysis['potential_reduction_percent']:.1f}%")
        
    else:
        print("❌ Failed to load artifacts.")