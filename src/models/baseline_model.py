"""
Enhanced Baseline ML model for carbon footprint prediction using XGBoost
Updated to align with data collection and preprocessing pipeline
"""
import pandas as pd
import numpy as np
import os
import sys
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import PROCESSED_DATA_DIR, MODEL_CONFIG

def load_processed_data():
    """Load the preprocessed data"""
    print("📂 Loading processed data...")
    
    try:
        X_train = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "X_train.csv"))
        X_test = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "X_test.csv"))
        y_train = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "y_train.csv")).iloc[:, 0]
        y_test = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "y_test.csv")).iloc[:, 0]
        scaler = joblib.load(os.path.join(PROCESSED_DATA_DIR, "scaler.pkl"))
        
        print(f"✅ Data loaded successfully!")
        print(f"   Training set: {X_train.shape}")
        print(f"   Test set: {X_test.shape}")
        print(f"   Features: {list(X_train.columns)}")
        
        # Validate feature alignment with preprocessing
        expected_features = [
            'weekly_car_km', 'weekly_public_transport_hours',
            'beef_meals_per_week', 'chicken_meals_per_week', 'vegetarian_meals_per_week',
            'monthly_electricity_kwh', 'monthly_gas_kwh', 'weekly_shopping_spend', 'flights_per_year'
        ]
        transport_modes = ['transport_bike', 'transport_car', 'transport_public_transport', 'transport_walk']
        engineered_features = [
            'total_meals_per_week', 'meat_ratio', 'high_impact_meat_ratio',
            'total_monthly_energy_kwh', 'weekly_electricity_kwh', 'weekly_gas_kwh', 
            'weekly_total_energy_kwh', 'transport_intensity', 'lifestyle_impact'
        ]
        
        all_expected = expected_features + transport_modes + engineered_features
        missing_features = set(all_expected) - set(X_train.columns)
        
        if missing_features:
            print(f"⚠️  Missing expected features: {missing_features}")
        else:
            print("✓ All expected features present from preprocessing pipeline")
        
        return X_train, X_test, y_train, y_test, scaler
        
    except FileNotFoundError as e:
        print(f"❌ Error loading data: {e}")
        print("   Please run data_cleaning.py first!")
        return None, None, None, None, None

def train_xgboost_model(X_train, y_train):
    """
    Train XGBoost regression model with parameters tuned for carbon footprint prediction
    """
    print("🚀 Training XGBoost model...")
    
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train, 
        test_size=0.2, 
        random_state=MODEL_CONFIG['random_state'],
        stratify=None  # For regression, no stratification needed
    )
    
    print(f"   Split training data: {X_train_split.shape[0]} train, {X_val_split.shape[0]} validation")
    
    # Enhanced XGBoost hyperparameters for carbon footprint data
    # Parameters chosen considering the realistic CO2 ranges and feature types
    xgb_params = {
        'n_estimators': 200,           # Increased for better learning
        'max_depth': 8,                # Deeper trees for complex interactions
        'learning_rate': 0.08,         # Slightly lower for better generalization
        'subsample': 0.85,             # High subsample for stable predictions
        'colsample_bytree': 0.9,       # Use most features
        'min_child_weight': 3,         # Prevent overfitting
        'gamma': 0.1,                  # Regularization
        'reg_alpha': 0.1,              # L1 regularization
        'reg_lambda': 1.0,             # L2 regularization
        'random_state': MODEL_CONFIG['random_state'],
        'objective': 'reg:squarederror',
        'eval_metric': 'mae',          # Mean Absolute Error focus
        'verbosity': 0                 # Reduce output noise
    }
    
    print(f"   Key parameters: n_estimators={xgb_params['n_estimators']}, "
          f"max_depth={xgb_params['max_depth']}, lr={xgb_params['learning_rate']}")
    
    # Create and train model
    model = xgb.XGBRegressor(**xgb_params)
    
    # Fit with early stopping to prevent overfitting
    eval_set = [(X_val_split, y_val_split)]
    model.fit(
        X_train_split, y_train_split,
        eval_set=eval_set,
        early_stopping_rounds=20,
        verbose=False
    )
    
    print(f"✅ Model training complete! Used {model.best_iteration} iterations")
    
    # Return model AND the training split data for proper evaluation
    return model, X_train_split, y_train_split


# CHANGE 2: Update evaluate_model function signature
def evaluate_model(model, X_train_split, X_test, y_train_split, y_test, X_train_full, y_train_full):
    """
    Comprehensive model evaluation with carbon footprint specific metrics
    """
    print("📊 Evaluating model performance...")
    
    # Predictions on actual training split (what model was trained on)
    y_train_pred = model.predict(X_train_split)
    y_test_pred = model.predict(X_test)
    
    # Standard regression metrics
    train_mae = mean_absolute_error(y_train_split, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    train_rmse = np.sqrt(mean_squared_error(y_train_split, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    train_r2 = r2_score(y_train_split, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    # Cross-validation with FULL training data (for proper CV)
    cv_mae_scores = cross_val_score(model, X_train_full, y_train_full, 
                                   cv=MODEL_CONFIG['cv_folds'], 
                                   scoring='neg_mean_absolute_error')
    cv_r2_scores = cross_val_score(model, X_train_full, y_train_full,
                                  cv=MODEL_CONFIG['cv_folds'],
                                  scoring='r2')
    
    cv_mae = -cv_mae_scores.mean()
    cv_mae_std = cv_mae_scores.std()
    cv_r2 = cv_r2_scores.mean()
    cv_r2_std = cv_r2_scores.std()
    
    # Carbon footprint specific metrics
    # Mean Absolute Percentage Error (MAPE) for relative accuracy
    def mape(y_true, y_pred):
        return np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    train_mape = mape(y_train_split, y_train_pred)
    test_mape = mape(y_test, y_test_pred)
    
    # Within reasonable prediction bounds (±10 kg CO2/week)
    test_within_10kg = np.mean(np.abs(y_test - y_test_pred) <= 10) * 100
    test_within_5kg = np.mean(np.abs(y_test - y_test_pred) <= 5) * 100
    
    # Display results (same as before...)
    print(f"\n📈 Model Performance Metrics:")
    print(f"   Training MAE:     {train_mae:.2f} kg CO2/week")
    print(f"   Test MAE:         {test_mae:.2f} kg CO2/week")
    print(f"   Training RMSE:    {train_rmse:.2f} kg CO2/week")
    print(f"   Test RMSE:        {test_rmse:.2f} kg CO2/week")
    print(f"   Training R²:      {train_r2:.3f}")
    print(f"   Test R²:          {test_r2:.3f}")
    print(f"   Training MAPE:    {train_mape:.1f}%")
    print(f"   Test MAPE:        {test_mape:.1f}%")
    print(f"   CV MAE:           {cv_mae:.2f} ± {cv_mae_std:.2f} kg CO2/week")
    print(f"   CV R²:            {cv_r2:.3f} ± {cv_r2_std:.3f}")
    
    print(f"\n🎯 Carbon Footprint Prediction Accuracy:")
    print(f"   Within ±5 kg CO2/week:  {test_within_5kg:.1f}% of predictions")
    print(f"   Within ±10 kg CO2/week: {test_within_10kg:.1f}% of predictions")
    
    # Performance interpretation for carbon footprint context
    if test_mae < 8:
        print("🎯 Excellent! Very accurate for carbon footprint prediction")
        performance_level = "Excellent"
    elif test_mae < 15:
        print("👍 Good model performance for lifestyle carbon estimation")
        performance_level = "Good"
    elif test_mae < 25:
        print("👌 Decent model, useful for general footprint trends")
        performance_level = "Decent"
    else:
        print("⚠️ Model needs significant improvement for practical use")
        performance_level = "Needs Improvement"
    
    # Calculate prediction ranges
    y_test_range = y_test.max() - y_test.min()
    relative_mae = (test_mae / y_test.mean()) * 100
    
    print(f"\n📊 Additional Context:")
    print(f"   Average footprint:    {y_test.mean():.1f} kg CO2/week")
    print(f"   Footprint range:      {y_test.min():.1f} - {y_test.max():.1f} kg CO2/week")
    print(f"   Relative MAE:         {relative_mae:.1f}% of mean footprint")
    
    metrics = {
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_mape': train_mape,
        'test_mape': test_mape,
        'cv_mae': cv_mae,
        'cv_mae_std': cv_mae_std,
        'cv_r2': cv_r2,
        'cv_r2_std': cv_r2_std,
        'within_5kg_pct': test_within_5kg,
        'within_10kg_pct': test_within_10kg,
        'performance_level': performance_level,
        'relative_mae': relative_mae,
        'predictions': {
            'y_train_true': y_train_split,
            'y_train_pred': y_train_pred,
            'y_test_true': y_test,
            'y_test_pred': y_test_pred
        }
    }
    
    return metrics

def analyze_feature_importance(model, feature_names):
    """
    Analyze and display feature importance with carbon footprint context
    """
    print("🔍 Analyzing feature importance...")
    
    # Get feature importance
    importance = model.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    # Add percentage contribution
    total_importance = importance.sum()
    feature_importance['importance_pct'] = (feature_importance['importance'] / total_importance) * 100
    
    # Add cumulative importance
    feature_importance['cumulative_pct'] = feature_importance['importance_pct'].cumsum()
    
    print("\n🏆 Top 15 Most Important Features:")
    print("    Feature                      Importance  %Contribution  Cumulative%")
    print("    " + "-" * 70)
    
    for i, (_, row) in enumerate(feature_importance.head(15).iterrows(), 1):
        feature_name = row['feature'][:25]  # Truncate long names
        importance_val = row['importance']
        importance_pct = row['importance_pct']
        cumulative_pct = row['cumulative_pct']
        
        print(f"    {i:2d}. {feature_name:<25} {importance_val:.4f}      {importance_pct:5.1f}%      {cumulative_pct:5.1f}%")
    
    # Identify key feature categories based on preprocessing
    transport_features = [f for f in feature_names if f.startswith('transport_') or 'car_km' in f or 'public_transport' in f or 'transport_intensity' in f]
    diet_features = [f for f in feature_names if 'meals' in f or 'meat_ratio' in f]
    energy_features = [f for f in feature_names if 'electricity' in f or 'gas' in f or 'energy' in f]
    lifestyle_features = [f for f in feature_names if 'shopping' in f or 'flights' in f or 'lifestyle' in f]
    
    # Calculate category importance
    categories = {
        'Transport': transport_features,
        'Diet': diet_features,
        'Energy': energy_features,
        'Lifestyle': lifestyle_features
    }
    
    print(f"\n🏷️  Feature Category Analysis:")
    for category, features in categories.items():
        category_importance = feature_importance[feature_importance['feature'].isin(features)]['importance_pct'].sum()
        top_feature = feature_importance[feature_importance['feature'].isin(features)].iloc[0] if not feature_importance[feature_importance['feature'].isin(features)].empty else None
        
        if top_feature is not None:
            print(f"    {category:<12}: {category_importance:5.1f}% total (top: {top_feature['feature']})")
        else:
            print(f"    {category:<12}: {category_importance:5.1f}% total")
    
    return feature_importance

def save_model(model, scaler, feature_importance, metrics):
    """Save the trained model and related artifacts"""
    print("💾 Saving model and artifacts...")
    
    # Create models directory if it doesn't exist
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    # Save model with detailed name
    model_path = os.path.join(models_dir, 'xgboost_carbon_footprint_baseline.pkl')
    joblib.dump(model, model_path)
    
    # Save scaler (from preprocessing)
    scaler_path = os.path.join(models_dir, 'feature_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    
    # Save feature importance with detailed analysis
    importance_path = os.path.join(models_dir, 'feature_importance_analysis.csv')
    feature_importance.to_csv(importance_path, index=False)
    
    # Save comprehensive metrics
    metrics_path = os.path.join(models_dir, 'model_performance_metrics.pkl')
    joblib.dump(metrics, metrics_path)
    
    # Save model summary for easy reference
    summary_path = os.path.join(models_dir, 'model_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("Carbon Footprint Prediction Model Summary\n")
        f.write("=" * 45 + "\n\n")
        f.write(f"Model Type: XGBoost Regression\n")
        f.write(f"Test MAE: {metrics['test_mae']:.2f} kg CO2/week\n")
        f.write(f"Test R²: {metrics['test_r2']:.3f}\n")
        f.write(f"Test MAPE: {metrics['test_mape']:.1f}%\n")
        f.write(f"Performance Level: {metrics['performance_level']}\n")
        f.write(f"Predictions within ±10kg: {metrics['within_10kg_pct']:.1f}%\n")
        f.write(f"\nTop 5 Features:\n")
        for i, (_, row) in enumerate(feature_importance.head(5).iterrows(), 1):
            f.write(f"  {i}. {row['feature']} ({row['importance_pct']:.1f}%)\n")
    
    print(f"   Model saved to: {model_path}")
    print(f"   Scaler saved to: {scaler_path}")
    print(f"   Feature importance saved to: {importance_path}")
    print(f"   Metrics saved to: {metrics_path}")
    print(f"   Summary saved to: {summary_path}")

def make_sample_predictions(model, X_test, y_test, scaler):
    """Show example predictions with carbon footprint context"""
    print("\n🔮 Sample Carbon Footprint Predictions:")
    print("   " + "=" * 65)
    print("   Sample | Actual CO2 | Predicted | Error | Error % | Assessment")
    print("   " + "-" * 65)
    
    predictions = model.predict(X_test)
    
    # Show 8 diverse predictions
    indices = np.linspace(0, len(y_test)-1, 8, dtype=int)
    
    for i, idx in enumerate(indices, 1):
        actual = y_test.iloc[idx] if hasattr(y_test, 'iloc') else y_test[idx]
        predicted = predictions[idx]
        error = abs(actual - predicted)
        error_pct = (error / actual) * 100
        
        # Assessment based on error
        if error <= 5:
            assessment = "Excellent"
        elif error <= 10:
            assessment = "Good"
        elif error <= 20:
            assessment = "Fair"
        else:
            assessment = "Poor"
        
        print(f"   {i:6d} | {actual:8.1f} | {predicted:9.1f} | {error:5.1f} | {error_pct:6.1f}% | {assessment}")
    
    # Statistical summary of predictions
    print("   " + "-" * 65)
    
    all_errors = np.abs(y_test - predictions)
    print(f"\n📈 Prediction Error Statistics:")
    print(f"   Mean Error: {all_errors.mean():.2f} kg CO2/week")
    print(f"   Median Error: {np.median(all_errors):.2f} kg CO2/week")
    print(f"   95th Percentile Error: {np.percentile(all_errors, 95):.2f} kg CO2/week")
    print(f"   Max Error: {all_errors.max():.2f} kg CO2/week")

def create_validation_insights(model, X_test, y_test, feature_importance):
    """Generate insights for model validation and next steps"""
    print("\n🧠 Model Validation Insights:")
    
    predictions = model.predict(X_test)
    errors = np.abs(y_test - predictions)
    
    # Identify patterns in prediction errors
    high_error_idx = errors > np.percentile(errors, 90)  # Top 10% errors
    high_error_samples = X_test[high_error_idx]
    
    print(f"   📊 Error Analysis:")
    print(f"      High-error samples: {high_error_idx.sum()} ({high_error_idx.mean()*100:.1f}%)")
    
    # Check if high errors correlate with specific feature ranges
    top_features = feature_importance.head(5)['feature'].tolist()
    print(f"   🔍 Ready for explainability analysis on: {', '.join(top_features[:3])}")
    
    # Recommendations readiness
    avg_footprint = y_test.mean()
    print(f"   💡 Average footprint: {avg_footprint:.1f} kg CO2/week")
    print(f"   🎯 Model ready for generating personalized recommendations")

if __name__ == "__main__":
    print("🎯 Starting Enhanced ML Model Training Pipeline...\n")
    
    # Load processed data
    X_train, X_test, y_train, y_test, scaler = load_processed_data()
    
    if X_train is not None:
        # Train enhanced model
        model, X_train_split, y_train_split = train_xgboost_model(X_train, y_train)
        
        # Comprehensive evaluation
        metrics = evaluate_model(model, X_train_split, X_test, y_train_split, y_test, X_train, y_train)
        
        # Detailed feature importance analysis
        feature_importance = analyze_feature_importance(model, X_train.columns)
        
        # Save all artifacts
        save_model(model, scaler, feature_importance, metrics)
        
        # Show sample predictions with context
        make_sample_predictions(model, X_test, y_test, scaler)
        
        # Generate validation insights for next steps
        create_validation_insights(model, X_test, y_test, feature_importance)
        
        print(f"\n🎉 Enhanced Baseline ML Model Training Complete!")
        print(f"📊 Final Model Summary:")
        print(f"   Test MAE: {metrics['test_mae']:.2f} kg CO2/week ({metrics['performance_level'].lower()} performance)")
        print(f"   Test R²:  {metrics['test_r2']:.3f}")
        print(f"   Accuracy: {metrics['within_10kg_pct']:.1f}% of predictions within ±10 kg CO2/week")
        
        
    else:
        print("❌ Could not load data. Please run data_cleaning.py first.")