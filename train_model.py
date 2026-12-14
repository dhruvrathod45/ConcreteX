"""
Concrete Compressive Strength Prediction - Model Training Module
Train multiple ML models with K-fold CV and hyperparameter tuning
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, make_scorer
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

# Try to import XGBoost (optional)
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost")

# Try to import CatBoost (optional)
try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not available. Install with: pip install catboost")


class ConcreteStrengthModel:
    """Train and evaluate concrete strength prediction models with K-fold CV"""
    
    def __init__(self, dataset_folder='dataset', n_folds=5, use_tuning=True):
        self.dataset_folder = dataset_folder
        self.models = {}
        self.best_model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.results = {}
        self.n_folds = n_folds
        self.use_tuning = use_tuning
        self.cv_results = {}
        
    def load_and_prepare_data(self):
        """Load and preprocess ALL datasets from multiple files"""
        print("Loading all datasets...")
        
        # Load File 1: 1.csv (UCI dataset - 1030 samples)
        print("  Loading 1.csv...")
        df1 = pd.read_csv(f'{self.dataset_folder}/1.csv')
        df1.columns = df1.columns.str.strip()
        df1 = df1.rename(columns={'Concrete compressive strength': 'Strength'})
        df1['Age'] = df1['Age (day)']
        df1 = df1[['Cement', 'Blast Furnace Slag', 'Fly Ash', 'Water', 'Superplasticizer', 
                   'Coarse Aggregate', 'Fine Aggregate', 'Age', 'Strength']]
        
        # Load File 2: 2.xlsx (1670 samples)
        print("  Loading 2.xlsx...")
        df2 = pd.read_excel(f'{self.dataset_folder}/2.xlsx')
        df2 = df2.rename(columns={
            'Fine_Aggregates': 'Fine Aggregate',
            'Coarse_Aggregates': 'Coarse Aggregate',
            'Water_reducing_Admixture': 'Superplasticizer',
            'Time': 'Age'
        })
        # Add missing columns with 0 values
        df2['Blast Furnace Slag'] = df2.get('GGBFS', 0)
        # Combine Fly Ash and Silica Fume as supplementary materials
        df2['Fly Ash'] = df2['Fly_Ash'].fillna(0)
        df2['Silica Fume'] = df2.get('Silica_Fume', 0)
        df2 = df2[['Cement', 'Blast Furnace Slag', 'Fly Ash', 'Water', 'Superplasticizer',
                   'Coarse Aggregate', 'Fine Aggregate', 'Age', 'Strength', 'Silica Fume']]
        
        # Load File 3: 3.xlsx (1456 samples - comprehensive durability data)
        print("  Loading 3.xlsx...")
        df3 = pd.read_excel(f'{self.dataset_folder}/3.xlsx')
        df3 = df3.rename(columns={
            ' Cement(kg/m3)': 'Cement',
            ' Water(kg/m3)': 'Water',
            'Coarse aggregate(kg/m3)': 'Coarse Aggregate',
            'Fine aggregate(kg/m3)': 'Fine Aggregate',
            ' FA (kg/m3)': 'Fly Ash',
            'SF (kg/m3)': 'Silica Fume',
            'GGBFS (kg/m3)': 'Blast Furnace Slag',
            'SP (kg/m3)': 'Superplasticizer',
            'Cylinder compressive strength (MPa)': 'Strength'
        })
        # Assume 28 days for samples without age info
        df3['Age'] = 28
        df3 = df3[['Cement', 'Blast Furnace Slag', 'Fly Ash', 'Water', 'Superplasticizer',
                   'Coarse Aggregate', 'Fine Aggregate', 'Age', 'Strength', 'Silica Fume']]
        
        # Load File 4: 4.xlsx (1133 samples)
        print("  Loading 4.xlsx...")
        df4 = pd.read_excel(f'{self.dataset_folder}/4.xlsx')
        df4.columns = [col.strip().replace('\n', ' ').replace('  ', ' ') for col in df4.columns]
        df4 = df4.rename(columns={
            'Cement (kg/m3)': 'Cement',
            'Blast-furnace Slag (kg/m3)': 'Blast Furnace Slag',
            'Fly Ash (kg/m3)': 'Fly Ash',
            'Water (kg/m3)': 'Water',
            'Super-plasticizer (kg/m3)': 'Superplasticizer',
            'Coarse Aggregate (kg/m3)': 'Coarse Aggregate',
            'Fine Aggregate (kg/m3)': 'Fine Aggregate',
            'Age of testing (day)': 'Age',
            'Concrete compressive strength (MPa)': 'Strength'
        })
        df4['Silica Fume'] = 0
        df4 = df4[['Cement', 'Blast Furnace Slag', 'Fly Ash', 'Water', 'Superplasticizer',
                   'Coarse Aggregate', 'Fine Aggregate', 'Age', 'Strength', 'Silica Fume']]
        
        # Load File 5: 5.xlsx (625 samples - waste materials)
        print("  Loading 5.xlsx...")
        df5 = pd.read_excel(f'{self.dataset_folder}/5.xlsx')
        df5 = df5.rename(columns={
            'CEMENT': 'Cement',
            'Ceramic Waste Powder(CWP)': 'CWP',
            'Waste Glass Powder(WGP)': 'WGP',
            'Waste Granite dust (WGD)': 'WGD',
            'Waste marble powder(WMP)': 'WMP',
            'Waste brick powder(WBP)': 'WBP',
            'Fine aggregate(FA)': 'Fine Aggregate',
            'Coarse Aggregate (CA)': 'Coarse Aggregate',
            'Water': 'Water',
            'age': 'Age',
            'Compressive Strength (CS)': 'Strength'
        })
        # Combine all waste powders as SCM
        df5['Fly Ash'] = (df5['CWP'].fillna(0) + df5['WGP'].fillna(0) + df5['WGD'].fillna(0) + 
                          df5['WMP'].fillna(0) + df5['WBP'].fillna(0))
        df5['Blast Furnace Slag'] = 0
        df5['Superplasticizer'] = 0  # Not specified in dataset
        df5['Silica Fume'] = 0
        df5 = df5[['Cement', 'Blast Furnace Slag', 'Fly Ash', 'Water', 'Superplasticizer',
                   'Coarse Aggregate', 'Fine Aggregate', 'Age', 'Strength', 'Silica Fume']]
        
        # Combine all datasets
        print("\nCombining all datasets...")
        df = pd.concat([df1, df2, df3, df4, df5], ignore_index=True)
        
        # Remove rows with missing strength values
        df = df.dropna(subset=['Strength'])
        
        # Remove invalid strength values (negative or -1 placeholders)
        df = df[df['Strength'] > 0]
        
        # Remove outliers (extreme values)
        df = df[(df['Strength'] >= 2) & (df['Strength'] <= 150)]
        
        # Fill any remaining NaN values with 0 (for optional materials)
        df = df.fillna(0)
        
        print(f"\nDataset Summary:")
        print(f"  File 1 (1.csv):    {len(df1)} samples")
        print(f"  File 2 (2.xlsx):   {len(df2)} samples")
        print(f"  File 3 (3.xlsx):   {len(df3)} samples (cleaned from 1456)")
        print(f"  File 4 (4.xlsx):   {len(df4)} samples")
        print(f"  File 5 (5.xlsx):   {len(df5)} samples")
        print(f"  Combined Total:    {len(df)} samples (after cleaning)")
        
        # Remove trailing spaces from column names
        df.columns = df.columns.str.strip()
        
        # Define features and target
        self.feature_names = [
            'Cement', 'Blast Furnace Slag', 'Fly Ash', 'Water', 
            'Superplasticizer', 'Coarse Aggregate', 'Fine Aggregate', 'Age', 'Silica Fume'
        ]
        
        X = df[self.feature_names].copy()
        y = df['Strength']
        
        # Add engineered features
        X['Water_Cement_Ratio'] = X['Water'] / (X['Cement'] + 1e-6)
        X['Total_Binder'] = X['Cement'] + X['Blast Furnace Slag'] + X['Fly Ash'] + X['Silica Fume']
        X['SCM_Percentage'] = (X['Blast Furnace Slag'] + X['Fly Ash'] + X['Silica Fume']) / (X['Total_Binder'] + 1e-6)
        X['Total_Aggregate'] = X['Coarse Aggregate'] + X['Fine Aggregate']
        X['Fine_Aggregate_Ratio'] = X['Fine Aggregate'] / (X['Total_Aggregate'] + 1e-6)
        X['Binder_Water_Ratio'] = X['Total_Binder'] / (X['Water'] + 1e-6)
        X['Aggregate_Binder_Ratio'] = X['Total_Aggregate'] / (X['Total_Binder'] + 1e-6)
        
        # Update feature names
        self.feature_names = list(X.columns)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Store test data for later visualization
        self.X_test = X_test
        self.y_test = y_test
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"Dataset loaded: {len(df)} samples")
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        print(f"Features: {len(self.feature_names)}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, X_train, X_test
    
    def train_models(self, X_train, y_train):
        """Train multiple models with K-fold CV and hyperparameter tuning"""
        print("\n" + "="*60)
        print("Training Models with K-Fold Cross-Validation...")
        print(f"K-Folds: {self.n_folds}")
        print(f"Hyperparameter Tuning: {'Enabled' if self.use_tuning else 'Disabled'}")
        print("="*60)
        
        kfold = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)
        
        # Random Forest
        print("\n1. Training Random Forest...")
        if self.use_tuning:
            rf_params = {
                'n_estimators': [150, 200, 250],
                'max_depth': [15, 20, 25],
                'min_samples_split': [4, 5, 6],
                'min_samples_leaf': [2, 3]
            }
            rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)
            rf_search = RandomizedSearchCV(
                rf_base, rf_params, n_iter=20, cv=kfold,
                scoring='r2', n_jobs=-1, random_state=42, verbose=0
            )
            rf_search.fit(X_train, y_train)
            rf = rf_search.best_estimator_
            print(f"   Best params: {rf_search.best_params_}")
            print(f"   CV R² Score: {rf_search.best_score_:.4f}")
        else:
            rf = RandomForestRegressor(
                n_estimators=200, max_depth=20, min_samples_split=5,
                min_samples_leaf=2, random_state=42, n_jobs=-1
            )
            rf.fit(X_train, y_train)
            cv_scores = cross_val_score(rf, X_train, y_train, cv=kfold, scoring='r2', n_jobs=-1)
            print(f"   CV R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        self.models['Random Forest'] = rf
        self.cv_results['Random Forest'] = cross_val_score(rf, X_train, y_train, cv=kfold, scoring='r2', n_jobs=-1)
        print("   ✓ Random Forest trained")
        
        # Gradient Boosting
        print("\n2. Training Gradient Boosting...")
        if self.use_tuning:
            gb_params = {
                'n_estimators': [150, 200, 250],
                'learning_rate': [0.05, 0.1, 0.15],
                'max_depth': [4, 5, 6],
                'min_samples_split': [4, 5, 6]
            }
            gb_base = GradientBoostingRegressor(random_state=42)
            gb_search = RandomizedSearchCV(
                gb_base, gb_params, n_iter=20, cv=kfold,
                scoring='r2', n_jobs=-1, random_state=42, verbose=0
            )
            gb_search.fit(X_train, y_train)
            gb = gb_search.best_estimator_
            print(f"   Best params: {gb_search.best_params_}")
            print(f"   CV R² Score: {gb_search.best_score_:.4f}")
        else:
            gb = GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.1, max_depth=5,
                min_samples_split=5, min_samples_leaf=2, random_state=42
            )
            gb.fit(X_train, y_train)
            cv_scores = cross_val_score(gb, X_train, y_train, cv=kfold, scoring='r2', n_jobs=-1)
            print(f"   CV R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        self.models['Gradient Boosting'] = gb
        self.cv_results['Gradient Boosting'] = cross_val_score(gb, X_train, y_train, cv=kfold, scoring='r2', n_jobs=-1)
        print("   ✓ Gradient Boosting trained")
        
        # XGBoost (if available)
        if XGBOOST_AVAILABLE:
            print("\n3. Training XGBoost...")
            if self.use_tuning:
                xgb_params = {
                    'n_estimators': [150, 200, 250],
                    'learning_rate': [0.05, 0.1, 0.15],
                    'max_depth': [5, 6, 7],
                    'min_child_weight': [2, 3, 4],
                    'subsample': [0.8, 0.9],
                    'colsample_bytree': [0.8, 0.9]
                }
                xgb_base = XGBRegressor(random_state=42, n_jobs=-1)
                xgb_search = RandomizedSearchCV(
                    xgb_base, xgb_params, n_iter=25, cv=kfold,
                    scoring='r2', n_jobs=-1, random_state=42, verbose=0
                )
                xgb_search.fit(X_train, y_train)
                xgb = xgb_search.best_estimator_
                print(f"   Best params: {xgb_search.best_params_}")
                print(f"   CV R² Score: {xgb_search.best_score_:.4f}")
            else:
                xgb = XGBRegressor(
                    n_estimators=200, learning_rate=0.1, max_depth=6,
                    min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
                    random_state=42, n_jobs=-1
                )
                xgb.fit(X_train, y_train)
                cv_scores = cross_val_score(xgb, X_train, y_train, cv=kfold, scoring='r2', n_jobs=-1)
                print(f"   CV R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
            
            self.models['XGBoost'] = xgb
            self.cv_results['XGBoost'] = cross_val_score(xgb, X_train, y_train, cv=kfold, scoring='r2', n_jobs=-1)
            print("   ✓ XGBoost trained")
        
        # CatBoost (if available)
        if CATBOOST_AVAILABLE:
            print("\n4. Training CatBoost...")
            if self.use_tuning:
                cb_params = {
                    'iterations': [150, 200, 250],
                    'learning_rate': [0.05, 0.1, 0.15],
                    'depth': [5, 6, 7],
                    'l2_leaf_reg': [2, 3, 4]
                }
                cb_base = CatBoostRegressor(random_seed=42, verbose=False, thread_count=-1)
                cb_search = RandomizedSearchCV(
                    cb_base, cb_params, n_iter=20, cv=kfold,
                    scoring='r2', n_jobs=1, random_state=42, verbose=0
                )
                cb_search.fit(X_train, y_train)
                cb = cb_search.best_estimator_
                print(f"   Best params: {cb_search.best_params_}")
                print(f"   CV R² Score: {cb_search.best_score_:.4f}")
            else:
                cb = CatBoostRegressor(
                    iterations=200, learning_rate=0.1, depth=6,
                    l2_leaf_reg=3, random_seed=42, verbose=False, thread_count=-1
                )
                cb.fit(X_train, y_train)
                cv_scores = cross_val_score(cb, X_train, y_train, cv=kfold, scoring='r2', n_jobs=1)
                print(f"   CV R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
            
            self.models['CatBoost'] = cb
            self.cv_results['CatBoost'] = cross_val_score(cb, X_train, y_train, cv=kfold, scoring='r2', n_jobs=1)
            print("   ✓ CatBoost trained")
        
        # Neural Network
        print(f"\n{len(self.models) + 1}. Training Neural Network...")
        nn = MLPRegressor(
            hidden_layer_sizes=(100, 50, 25),
            activation='relu',
            solver='adam',
            learning_rate='adaptive',
            max_iter=1000,
            random_state=42,
            early_stopping=True
        )
        nn.fit(X_train, y_train)
        self.models['Neural Network'] = nn
        self.cv_results['Neural Network'] = cross_val_score(nn, X_train, y_train, cv=kfold, scoring='r2', n_jobs=-1)
        cv_mean = self.cv_results['Neural Network'].mean()
        cv_std = self.cv_results['Neural Network'].std()
        print(f"   CV R² Score: {cv_mean:.4f} (+/- {cv_std:.4f})")
        print("   ✓ Neural Network trained")
        
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models with test data"""
        print("\n" + "="*60)
        print("Model Evaluation Results (Test Set)")
        print("="*60)
        
        best_r2 = -np.inf
        best_model_name = None
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            
            # Ensure predictions are reasonable
            y_pred = np.clip(y_pred, 0, 200)  # Clip to realistic strength range
            
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Get CV results
            cv_scores = self.cv_results.get(name, [])
            cv_mean = cv_scores.mean() if len(cv_scores) > 0 else 0
            cv_std = cv_scores.std() if len(cv_scores) > 0 else 0
            
            self.results[name] = {
                'RMSE': float(rmse),
                'MAE': float(mae),
                'R2': float(r2),
                'MSE': float(mse),
                'CV_R2_Mean': float(cv_mean),
                'CV_R2_Std': float(cv_std)
            }
            
            print(f"\n{name}:")
            print(f"  Test RMSE:  {rmse:.4f} MPa")
            print(f"  Test MAE:   {mae:.4f} MPa")
            print(f"  Test R²:    {r2:.4f}")
            print(f"  CV R²:      {cv_mean:.4f} (+/- {cv_std:.4f})")
            
            if r2 > best_r2:
                best_r2 = r2
                best_model_name = name
                self.best_model = (name, model)
        
        if self.best_model is not None:
            print("\n" + "="*60)
            print(f"Best Model: {best_model_name} (Test R² = {best_r2:.4f})")
            print("="*60)
        else:
            print("\n" + "="*60)
            print("Warning: No best model selected!")
            print("="*60)
    
    def save_artifacts(self):
        """Save the best model and scaler"""
        if self.best_model is None:
            print("\nError: No model to save!")
            return
        
        print("\nSaving model artifacts...")
        
        # Save best model
        model_name, model = self.best_model
        joblib.dump(model, 'models/best_model.joblib')
        print(f"✓ Best model saved: {model_name}")
        
        # Save all individual models
        model_file_mapping = {
            'Random Forest': 'models/random_forest.joblib',
            'Gradient Boosting': 'models/gradient_boosting.joblib',
            'XGBoost': 'models/xgboost.joblib',
            'CatBoost': 'models/catboost.joblib',
            'Neural Network': 'models/neural_network.joblib'
        }
        
        for name, filepath in model_file_mapping.items():
            if name in self.models:
                joblib.dump(self.models[name], filepath)
                print(f"✓ {name} model saved")
        
        # Save scaler
        joblib.dump(self.scaler, 'models/scaler.joblib')
        print("✓ Scaler saved")
        
        # Save test data for visualizations
        # Scale the test data properly
        X_test_scaled = self.scaler.transform(self.X_test)
        y_pred = model.predict(X_test_scaled)
        
        test_data = {
            'X_test': self.X_test,
            'y_test': self.y_test,
            'y_pred': y_pred
        }
        joblib.dump(test_data, 'models/test_data.joblib')
        print("✓ Test data saved for visualizations")
        
        # Save feature names
        with open('models/feature_names.json', 'w') as f:
            json.dump(self.feature_names, f)
        print("✓ Feature names saved")
        
        # Save model metadata
        metadata = {
            'model_type': model_name,
            'feature_names': self.feature_names,
            'performance': self.results[model_name],
            'all_results': self.results,
            'training_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open('models/model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=4)
        print("✓ Model metadata saved")
        
    def get_feature_importance(self):
        """Get feature importance from the best model"""
        if self.best_model is None:
            print("\nNo model available for feature importance analysis")
            return None
            
        model_name, model = self.best_model
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_imp = pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            
            print("\n" + "="*60)
            print("Feature Importance (Top 10)")
            print("="*60)
            print(feature_imp.head(10).to_string(index=False))
            
            return feature_imp
        else:
            print("\nFeature importance not available for this model type")
            return None


def main():
    """Main training pipeline"""
    print("\n" + "="*60)
    print("CONCRETE COMPRESSIVE STRENGTH PREDICTION")
    print("Model Training Pipeline with K-Fold CV")
    print("="*60)
    
    # Create models directory
    import os
    os.makedirs('models', exist_ok=True)
    
    # Ask user about hyperparameter tuning
    print("\nHyperparameter Tuning Options:")
    print("1. Quick Training (no tuning, ~2-3 minutes)")
    print("2. Full Training with Hyperparameter Tuning (~10-15 minutes)")
    
    choice = input("\nSelect option (1 or 2, default=1): ").strip()
    use_tuning = (choice == '2')
    
    # Initialize trainer
    trainer = ConcreteStrengthModel(n_folds=5, use_tuning=use_tuning)
    
    # Load and prepare data
    X_train, X_test, y_train, y_test, X_train_orig, X_test_orig = trainer.load_and_prepare_data()
    
    # Train models
    trainer.train_models(X_train, y_train)
    
    # Evaluate models
    trainer.evaluate_models(X_test, y_test)
    
    # Feature importance
    trainer.get_feature_importance()
    
    # Save artifacts
    trainer.save_artifacts()
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print("\nModel artifacts saved in 'models/' directory:")
    print("  - best_model.joblib")
    print("  - scaler.joblib")
    print("  - feature_names.json")
    print("  - model_metadata.json")
    print("  - test_data.joblib")
    print("\nYou can now run the GUI application!")
    
    # Display summary
    if trainer.best_model:
        model_name, _ = trainer.best_model
        perf = trainer.results[model_name]
        print(f"\nBest Model Summary:")
        print(f"  Model:     {model_name}")
        print(f"  Test R²:   {perf['R2']:.4f}")
        print(f"  Test RMSE: {perf['RMSE']:.2f} MPa")
        print(f"  CV R²:     {perf['CV_R2_Mean']:.4f} (+/- {perf['CV_R2_Std']:.4f})")


if __name__ == "__main__":
    main()
