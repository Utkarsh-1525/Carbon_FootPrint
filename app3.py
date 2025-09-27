"""
Streamlit Dashboard for Carbon Footprint ML Project
Updated with SHAP-based breakdown instead of rule-based calculations
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import sys
import shap
import io
import contextlib



# Add project root safely
if "__file__" in locals():
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# Import custom modules
try:
    from src.models.recommendation import DynamicCarbonRecommender
    from src.models.explainability import CarbonFootprintExplainer
    from config import PROCESSED_DATA_DIR
except ImportError as e:
    st.error(f"Error importing modules: {e}")

st.set_page_config(
    page_title="🌱 Carbon Footprint AI Assistant",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_model_artifacts():
    """Load trained ML model, scaler, and feature names."""
    try:
        models_dir = os.path.join(os.path.dirname(__file__), 'models')
        model_path = os.path.join(models_dir, 'xgboost_carbon_footprint_baseline.pkl')
        model = joblib.load(model_path)

        scaler_path = os.path.join(PROCESSED_DATA_DIR, "scaler.pkl")
        scaler = joblib.load(scaler_path)

        X_test = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "X_test.csv"))
        feature_names = list(X_test.columns)

        # Load training data for SHAP explainer
        X_train = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "X_train.csv"))
        background_data = X_train.sample(n=min(8000, len(X_train)), random_state=42)
        explainer = shap.TreeExplainer(model, background_data)

        return model, scaler, feature_names, explainer
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None, None


def create_lifestyle_input_form():
    """Sidebar inputs for lifestyle data"""
    st.sidebar.header("🏠 Your Lifestyle Profile")

# 🚗 Transport
    st.sidebar.subheader("🚗 Transportation")
    primary_transport = st.sidebar.selectbox(
        "Primary transport mode",
        ["car", "public_transport", "bike", "walk"],
        help="Your main way of getting around"
    )
    weekly_car_km = st.sidebar.slider("Weekly car driving (km)", 0.0, 500.0, 100.0, step=0.1)
    weekly_pt_hours = st.sidebar.slider("Weekly public transport (hours)", 0.0, 20.0, 3.0, step=0.1)

    # 🍽️ Diet
    st.sidebar.subheader("🍽️ Diet")
    beef_meals = st.sidebar.slider("Beef meals per week", 0, 14, 3)
    chicken_meals = st.sidebar.slider("Chicken meals per week", 0, 14, 4)
    veg_meals = st.sidebar.slider("Vegetarian meals per week", 0, 21, 8)

    # ⚡ Energy
    st.sidebar.subheader("⚡ Home Energy")
    electricity = st.sidebar.slider("Monthly electricity (kWh)", 100.0, 800.0, 350.0, step=0.01)
    gas = st.sidebar.slider("Monthly gas (kWh)", 0.0, 1000.0, 400.0, step=0.01)

    # 🌍 Lifestyle
    st.sidebar.subheader("🌍 Lifestyle")
    flights = st.sidebar.slider("Flights per year", 0, 20, 2)
    shopping = st.sidebar.slider("Weekly shopping spend (£)", 20.0, 200.0, 75.0, step=0.01)

    # Base features
    lifestyle_data = {
        'weekly_car_km': float(weekly_car_km),
        'weekly_public_transport_hours': float(weekly_pt_hours),
        'beef_meals_per_week': float(beef_meals),
        'chicken_meals_per_week': float(chicken_meals),
        'vegetarian_meals_per_week': float(veg_meals),
        'monthly_electricity_kwh': float(electricity),
        'monthly_gas_kwh': float(gas),
        'weekly_shopping_spend': float(shopping),
        'flights_per_year': float(flights),
    }

    # Engineered features (must match training pipeline)
    total_meals = beef_meals + chicken_meals + veg_meals
    lifestyle_data.update({
        'total_meals_per_week': total_meals,
        'meat_ratio': (beef_meals + chicken_meals) / max(1, total_meals),
        'high_impact_meat_ratio': beef_meals / max(1, total_meals),
        'total_monthly_energy_kwh': electricity + gas,
        'weekly_electricity_kwh': electricity / 4.3,
        'weekly_gas_kwh': gas / 4.3,
        'weekly_total_energy_kwh': (electricity + gas) / 4.3,
        'transport_intensity': weekly_car_km + (weekly_pt_hours * 5),
        'lifestyle_impact': shopping + (flights * 10),
    })

    # One-hot transport
    transport_modes = ['bike', 'car', 'public_transport', 'walk']
    for mode in transport_modes:
        lifestyle_data[f'transport_{mode}'] = 1.0 if primary_transport == mode else 0.0

    return lifestyle_data


def predict_co2_footprint(lifestyle_data, model, feature_names, scaler=None):
    """Predict weekly CO2 footprint from lifestyle features."""
    df = pd.DataFrame([lifestyle_data])

    # Add missing features as 0
    for feature in feature_names:
        if feature not in df.columns:
            df[feature] = 0.0

    # Reorder columns
    df = df[feature_names]

    # Apply scaling if available
    if scaler is not None:
        try:
            df_scaled = scaler.transform(df)
        except Exception as e:
            st.warning(f"Scaler transform failed: {e}")
            df_scaled = df.values
    else:
        df_scaled = df.values


    prediction = model.predict(df_scaled)[0]
    return max(prediction, 0)


def display_recommendations_ui(lifestyle_data):
    """Streamlined ML-powered recommendations UI"""
    import streamlit as st
    import pandas as pd
    from datetime import datetime
    
    st.subheader("AI-Powered Carbon Reduction Plan")
    
    try:
        # Import your dynamic recommender
        recommender = DynamicCarbonRecommender()
        
        with st.spinner("Analyzing your lifestyle with ML..."):
            if recommender.load_artifacts():
                analysis = recommender.get_quick_analysis(lifestyle_data)
                
                # Current footprint overview
                col1, col2, col3 = st.columns(3)
                with col1:  
                    st.metric(
                        "Your Weekly Footprint",
                        f"{analysis['current_footprint_weekly']:.1f} kg CO2",
                        f"{analysis['vs_baseline']:.1f}x baseline"
                    )
                with col2:
                    annual_footprint = analysis['current_footprint_annual']
                    st.metric("Annual Footprint", f"{annual_footprint:.0f} kg CO2")
                with col3:
                    potential_reduction = analysis['potential_reduction_percent']
                    st.metric("Potential Reduction", f"{potential_reduction:.0f}%")
                
                # Impact-focused recommendations
                recommendations = analysis['recommendations']
                
                if recommendations:
                    st.markdown("---")
                    st.markdown("### Your Personalized Action Plan")
                    
                    # Show all recommendations with priority colors
                    for i, rec in enumerate(recommendations, 1):
                        difficulty_colors = {
                            'Hard': '#ffebee',
                            'Medium': '#fff3e0', 
                            'Easy': '#e8f5e8'
                        }
                        
                        color = difficulty_colors.get(rec.get('difficulty', 'Medium'), '#f5f5f5')
                        
                        with st.container():
                            st.markdown(
                                f'<div style="background-color: {color}; padding: 15px; border-radius: 8px; margin: 10px 0; border-left: 4px solid #2196F3;">'
                                f'<h4>{i}. {rec["name"]} ({rec["category"]})</h4>'
                                f'<p><strong>Current Usage:</strong> {rec["description"]}</p>'
                                f'<p><strong>Impact:</strong> Save {rec["weekly_savings"]:.1f} kg CO2/week '
                                f'({rec["percentage_reduction"]:.0f}% reduction)</p>'
                                f'<p><strong>Difficulty:</strong> {rec["difficulty"]} | '
                                f'<strong>User Percentile:</strong> {rec["user_percentile"]}th | '
                                f'<strong>Confidence:</strong> {rec["confidence"]:.0%}</p>'
                                f'</div>',
                                unsafe_allow_html=True
                            )
                    
                    # Quick wins highlight
                    easy_wins = [r for r in recommendations if r['difficulty'] == 'Easy']
                    if easy_wins:
                        st.markdown("### 🎯 Quick Wins (Start Here)")
                        for win in easy_wins:
                            st.success(f"✅ {win['name']}: {win['weekly_savings']:.1f} kg CO2/week savings - {win['difficulty']} to implement")
                    
                else:
                    st.success("🌟 Outstanding! Your carbon footprint is already very low.")
                    st.balloons()
                    
                    # Maintenance tips for low-footprint users
                    maintenance_tips = [
                        "Monitor your footprint quarterly",
                        "Share sustainable practices with others", 
                        "Support verified carbon offset projects",
                        "Advocate for environmental policies"
                    ]
                    
                    st.markdown("### Maintain Your Green Lifestyle")
                    for tip in maintenance_tips:
                        st.markdown(f"• {tip}")
            
            else:
                st.error("Could not load ML recommendation system. Please ensure the model is trained.")

    except Exception as e:
        st.error(f"Error loading enhanced recommendations: {str(e)}")
        
        

def display_streamlined_analysis_tab(lifestyle_data, model, feature_names, scaler):
    """Simplified Analysis Tab that works correctly with existing functions"""
    
    st.header("🔍 Analysis & Explainability")
    
    # Predict CO2 footprint using the same function as tab1
    co2_user = predict_co2_footprint(lifestyle_data, model, feature_names, scaler)
    
    st.subheader("Your CO2 Footprint")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Weekly CO2", f"{co2_user:.1f} kg")
    with col2:
        st.metric("Annual CO2", f"{co2_user * 52:.0f} kg")
    with col3:
        uk_avg_weekly = 192
        vs_avg = ((co2_user - uk_avg_weekly) / uk_avg_weekly) * 100
        st.metric("vs UK Average", f"{vs_avg:+.0f}%")
    
    if st.checkbox("Show AI Model Explanation"):
        with st.spinner("Generating AI model explanation..."):
            try:
                # Use the existing explainer from your code
                explainer = CarbonFootprintExplainer()
                
                if explainer.load_model_and_data():
                    if explainer.create_shap_explainer(sample_size=8000):
                        
                        # Prepare user data in the exact same way as predict_co2_footprint
                        user_df = pd.DataFrame([lifestyle_data])
                        
                        # Add missing features as zeros (same as predict function)
                        for feature in feature_names:
                            if feature not in user_df.columns:
                                user_df[feature] = 0.0
                        
                        # Reorder columns (same as predict function) 
                        user_df = user_df[feature_names]
                        
                        # Scale the data (same as predict function)
                        if scaler is not None:
                            user_df_scaled = pd.DataFrame(
                                scaler.transform(user_df), 
                                columns=feature_names
                            )
                        else:
                            user_df_scaled = user_df
                        
                        # Calculate SHAP values for this single user input
                        user_shap_values = explainer.explainer.shap_values(user_df_scaled.values)
                        
                        # Create a mock explanation using the existing function structure
                        # but with our actual user data
                        explanation = {
                            'predicted': co2_user,
                            'actual': co2_user,  # We don't have actual, so use predicted
                            'base_value': explainer.explainer.expected_value,
                            'sample_data': user_df
                        }
                        
                        # Create feature contributions dataframe
                        feature_contributions = pd.DataFrame({
                            'feature': feature_names,
                            'shap_value': user_shap_values[0],
                            'feature_value': user_df.iloc[0].values,
                            'category': [explainer._categorize_feature(f) for f in feature_names]
                        })
                        
                        feature_contributions['abs_shap'] = np.abs(feature_contributions['shap_value'])
                        top_contributors = feature_contributions.sort_values('abs_shap', ascending=False).head(8)
                        explanation['top_contributors'] = top_contributors
                        
                        # Category impact
                        category_impact = feature_contributions.groupby('category')['shap_value'].sum()
                        explanation['category_impact'] = category_impact
                        
                        # Display results
                        st.subheader("🎯 Key Factors Affecting Your Footprint")
                        
                        for _, row in top_contributors.iterrows():
                            feature_display = row['feature'].replace('_', ' ').title()
                            impact = row['shap_value'] 
                            value = row['feature_value']
                            
                            if impact > 2:
                                impact_color = "🔴"
                            elif impact > 0:
                                impact_color = "🟡"
                            else:
                                impact_color = "🟢"
                            
                            direction = "increases" if impact > 0 else "reduces"
                            st.write(f"{impact_color} **{feature_display}**: {value:.2f} → {direction} footprint by {abs(impact):.1f} kg/week")
                        
                        # Category impact analysis
                        st.subheader("🏷️ Impact by Category")
                        for category, impact in category_impact.items():
                            if abs(impact) > 1:
                                direction = "increases" if impact > 0 else "reduces"
                                if impact > 0:
                                    st.write(f"📺 **{category}**: {direction} footprint by {abs(impact):.1f} kg/week")
                                else:
                                    st.write(f"📻 **{category}**: {direction} footprint by {abs(impact):.1f} kg/week")
                        
                        # Show baseline info
                        st.info(f"Model baseline (population average): {explanation['base_value']:.1f} kg CO2/week")
                        st.info(f"Your total impact above/below average: {user_shap_values[0].sum():+.1f} kg CO2/week")
                        
                    else:
                        st.error("Failed to create SHAP explainer")
                else:
                    st.error("Failed to load explainer model/data")
                    
            except Exception as e:
                st.error(f"Error in analysis: {str(e)}")
                # Fallback to basic feature importance if SHAP fails
                st.subheader("Basic Feature Analysis")
                user_df = pd.DataFrame([lifestyle_data])
                for feature in feature_names:
                    if feature not in user_df.columns:
                        user_df[feature] = 0.0
                user_df = user_df[feature_names]
                
                # Show top non-zero features
                non_zero_features = user_df.iloc[0][user_df.iloc[0] != 0].sort_values(ascending=False)
                st.write("Your key lifestyle inputs:")
                for feature, value in non_zero_features.head(8).items():
                    clean_name = feature.replace('_', ' ').title()
                    st.write(f"• **{clean_name}**: {value:.2f}")





def main():
    st.markdown('<h1 class="main-header">🌱 Carbon Footprint AI Assistant</h1>', unsafe_allow_html=True)
    st.markdown("""
**Discover your carbon footprint, understand your impact, and get personalized recommendations to reduce your environmental impact using AI and machine learning.**
""")

    model, scaler, feature_names, explainer = load_model_artifacts()
    if model is None:
        st.error("⚠️ Could not load ML model. Please ensure model files are available.")
        st.info("💡 Run `python main.py` option 7 to train the model first.")
        return

    lifestyle_data = create_lifestyle_input_form()
    st.session_state['lifestyle_data'] = lifestyle_data

    tab1, tab2, tab3 = st.tabs(["📊 Your Footprint", "🔍 Analysis", "🌟 Recommendations"])

    with tab1:
        st.header("📊 Your Carbon Footprint")
        co2_footprint = predict_co2_footprint(lifestyle_data, model, feature_names, scaler)
        annual_footprint = co2_footprint * 52

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Weekly Footprint", f"{co2_footprint:.1f} kg CO2")
        col2.metric("Annual Footprint", f"{annual_footprint:.0f} kg CO2")
        uk_average = 10000  # ~10 tons/year UK average
        vs_average = ((annual_footprint - uk_average) / uk_average) * 100
        col3.metric("vs UK Average", f"{vs_average:+.0f}%")
        trees_needed = annual_footprint / 22
        col4.metric("Trees to Offset", f"{trees_needed:.0f} trees")


    with tab2:
        display_streamlined_analysis_tab(lifestyle_data, model, feature_names, scaler)     
                        

    with tab3:
        st.header("🌟 Recommendations")
        display_recommendations_ui(lifestyle_data)

    st.markdown("---")
    st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🌱 Built with Streamlit • ML Model: XGBoost • Explainability: SHAP</p>
    <p>Data sources: UK Government GHG Conversion Factors, Our World in Data</p>
</div>
""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()