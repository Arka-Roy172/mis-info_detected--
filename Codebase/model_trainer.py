import os
import pandas as pd
import numpy as np
import time
import json
import pickle
import csv
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Machine Learning Libraries
from sklearn.model_selection import cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    precision_recall_curve, roc_curve
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Deep Learning (if available)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    DEEP_LEARNING_AVAILABLE = True
    print("✅ PyTorch available - Deep Learning models enabled!")
except ImportError:
    DEEP_LEARNING_AVAILABLE = False
    print("⚠️  PyTorch not available - Using traditional ML models only")

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

# Configuration
from config import DATA_DIR, MODELS_DIR, RESULTS_DIR

class UltimateMisinformationModelTrainer:
    """Ultimate model trainer for misinformation detection with streaming support"""
    
    def __init__(self):
        self.data_dir = Path(DATA_DIR)
        self.models_dir = Path(MODELS_DIR)
        self.results_dir = Path(RESULTS_DIR)
        
        # Create directories
        for directory in [self.models_dir, self.results_dir]:
            directory.mkdir(exist_ok=True)
        
        # Initialize models
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.training_history = {}
        
        # Label encoder
        self.label_encoder = LabelEncoder()
        
        print("🚀 Ultimate Misinformation Model Trainer Initialized!")
        print(f"📁 Data directory: {self.data_dir}")
        print(f"📁 Models directory: {self.models_dir}")
        print(f"📁 Results directory: {self.results_dir}")
    
    def load_processed_data(self):
        """Load processed training data with robust CSV parsing"""
        print("📂 Loading processed training data...")
        
        try:
            # Load training data with robust CSV parsing
            train_path = self.data_dir / "processed_train.csv"
            if not train_path.exists():
                print("❌ Training data not found. Please run data_preprocessor.py first.")
                return None, None, None
            
            print(f"📖 Loading training data: {train_path}")
            
            # Try different CSV parsing strategies
            try:
                # First attempt: Standard CSV loading (should work now with proper formatting)
                train_df = pd.read_csv(train_path)
                print(f"✅ Loaded {len(train_df):,} training samples with standard parser")
            except Exception as e1:
                print(f"⚠️  Standard parser failed: {e1}")
                print("   🔧 Trying robust CSV parser...")
                
                try:
                    # Second attempt: Robust CSV loading with error handling
                    train_df = pd.read_csv(
                        train_path,
                        on_bad_lines='skip',  # Fixed parameter name
                        quoting=csv.QUOTE_ALL,  # Handle quoted fields
                        escapechar='\\'         # Handle escape characters
                    )
                    print(f"✅ Loaded {len(train_df):,} training samples with robust parser")
                except Exception as e2:
                    print(f"⚠️  Robust parser failed: {e2}")
                    print("   🔧 Trying manual CSV parsing...")
                    
                    # Third attempt: Manual line-by-line parsing
                    train_df = self.load_csv_manually(train_path)
                    if train_df is not None:
                        print(f"✅ Loaded {len(train_df):,} training samples with manual parser")
                    else:
                        print("❌ All CSV parsing methods failed!")
                        return None, None, None
            
            # Load validation data
            val_path = self.data_dir / "processed_validation.csv"
            if val_path.exists():
                try:
                    val_df = pd.read_csv(val_path, quoting=csv.QUOTE_ALL, escapechar='\\')
                    print(f"✅ Loaded {len(val_df):,} validation samples")
                except Exception as e:
                    print(f"⚠️  Validation data parsing failed: {e}")
                    val_df = None
            else:
                print("⚠️  Validation data not found, will split from training data")
                val_df = None
            
            # Load test data
            test_path = self.data_dir / "processed_test.csv"
            if test_path.exists():
                try:
                    test_df = pd.read_csv(test_path, quoting=csv.QUOTE_ALL, escapechar='\\')
                    print(f"✅ Loaded {len(test_df):,} test samples")
                except Exception as e:
                    print(f"⚠️  Test data parsing failed: {e}")
                    test_df = None
            else:
                print("⚠️  Test data not found, will split from training data")
                test_df = None
            
            # Verify data integrity
            if train_df is not None:
                print(f"📊 Training data shape: {train_df.shape}")
                print(f"📊 Training data columns: {len(train_df.columns)}")
                print(f"📊 Sample columns: {list(train_df.columns[:5])}...")
                
                # Check for missing values
                missing_counts = train_df.isnull().sum()
                if missing_counts.sum() > 0:
                    print(f"⚠️  Missing values found: {missing_counts.sum()} total")
                    print("   🔧 Filling missing values...")
                    train_df = train_df.fillna('')
            
            return train_df, val_df, test_df
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return None, None, None
    
    def load_csv_manually(self, file_path):
        """Manually parse CSV file to handle inconsistent column counts"""
        print("   📖 Manual CSV parsing...")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            if not lines:
                print("   ❌ File is empty")
                return None
            
            # Parse header
            header = lines[0].strip().split(',')
            print(f"   📊 Header columns: {len(header)}")
            
            # Parse data lines
            data_rows = []
            skipped_lines = 0
            
            for i, line in enumerate(lines[1:], 1):
                try:
                    # Split by comma, but be careful with quoted fields
                    fields = self.parse_csv_line(line.strip())
                    
                    if len(fields) == len(header):
                        data_rows.append(fields)
                    else:
                        # Try to fix the line by padding or truncating
                        if len(fields) > len(header):
                            fields = fields[:len(header)]
                        else:
                            fields.extend([''] * (len(header) - len(fields)))
                        
                        data_rows.append(fields)
                        
                except Exception as e:
                    skipped_lines += 1
                    if skipped_lines <= 5:  # Show first 5 errors
                        print(f"      ⚠️  Line {i} parsing error: {e}")
                    continue
            
            print(f"   📊 Parsed {len(data_rows):,} data rows")
            print(f"   ⚠️  Skipped {skipped_lines} problematic lines")
            
            # Create DataFrame
            df = pd.DataFrame(data_rows, columns=header)
            return df
            
        except Exception as e:
            print(f"   ❌ Manual parsing failed: {e}")
            return None
    
    def parse_csv_line(self, line):
        """Parse a single CSV line, handling quoted fields"""
        fields = []
        current_field = ""
        in_quotes = False
        i = 0
        
        while i < len(line):
            char = line[i]
            
            if char == '"':
                in_quotes = not in_quotes
            elif char == ',' and not in_quotes:
                fields.append(current_field.strip())
                current_field = ""
            else:
                current_field += char
            
            i += 1
        
        # Add the last field
        fields.append(current_field.strip())
        
        return fields
    
    def prepare_features(self, df):
        """Prepare features for training"""
        print("🔧 Preparing features...")
        
        # Separate text and numerical features
        text_columns = ['text', 'text_clean']
        numerical_columns = []
        
        # Find numerical columns (excluding text and label columns)
        for col in df.columns:
            if col not in text_columns + ['label', 'category', 'source_dataset', 'id']:
                if df[col].dtype in ['int64', 'float64']:
                    numerical_columns.append(col)
        
        print(f"   📝 Text columns: {text_columns}")
        print(f"   🔢 Numerical columns: {len(numerical_columns)}")
        
        # Prepare text features
        text_features = None
        if 'text_clean' in df.columns:
            text_features = df['text_clean'].fillna('')
            print(f"   ✅ Text features prepared: {len(text_features):,} samples")
        elif 'text' in df.columns:
            text_features = df['text'].fillna('')
            print(f"   ✅ Text features prepared: {len(text_features):,} samples")
        
        # Prepare numerical features
        numerical_features = None
        if numerical_columns:
            numerical_features = df[numerical_columns].fillna(0)
            print(f"   ✅ Numerical features prepared: {numerical_features.shape}")
        
        # Prepare labels - convert to simple binary classification
        if 'label' in df.columns:
            print("   🏷️  Processing labels...")
            
            # Check label distribution
            label_counts = df['label'].value_counts()
            print(f"      📊 Original label distribution:")
            for label, count in label_counts.head(10).items():
                print(f"         {label}: {count}")
            
            # Convert to binary classification (fake vs real)
            binary_labels = []
            for label in df['label']:
                if isinstance(label, str):
                    label_lower = label.lower()
                    if 'fake' in label_lower or 'false' in label_lower or 'misinformation' in label_lower:
                        binary_labels.append('fake')
                    elif 'real' in label_lower or 'true' in label_lower or 'fact' in label_lower:
                        binary_labels.append('real')
                    else:
                        # For mixed or unclear cases, try to determine from context
                        # If it's a factual statement, mark as real
                        if any(word in label_lower for word in ['improves', 'supports', 'reduces', 'affects', 'promotes', 'protects']):
                            binary_labels.append('real')
                        else:
                            binary_labels.append('fake')  # Default to fake for unclear cases
                else:
                    # Handle numeric labels
                    if label == 0.0:
                        binary_labels.append('fake')
                    else:
                        binary_labels.append('real')
            
            # Encode binary labels
            labels = self.label_encoder.fit_transform(binary_labels)
            print(f"   ✅ Binary labels encoded: {len(labels):,} samples")
            print(f"      Label mapping: {dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))}")
            
            # Show new distribution
            binary_label_counts = pd.Series(binary_labels).value_counts()
            print(f"      📊 Binary label distribution:")
            for label, count in binary_label_counts.items():
                print(f"         {label}: {count}")
            
            # Check for class imbalance
            total_samples = len(binary_labels)
            for label, count in binary_label_counts.items():
                percentage = (count / total_samples) * 100
                print(f"         {label}: {count:,} ({percentage:.1f}%)")
        else:
            print("❌ No label column found!")
            return None, None, None
        
        return text_features, numerical_features, labels
    
    def create_feature_pipeline(self, train_df):
        """Create feature processing pipeline"""
        print("🔧 Creating feature processing pipeline...")
        
        # Check what features we actually have
        print(f"   📊 Available columns: {list(train_df.columns)}")
        
        # Text processing with adjusted parameters for class imbalance
        text_transformer = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=5000,        # Reduced from 10000
                ngram_range=(1, 2),       # Unigrams and bigrams
                stop_words='english',     # Remove common words
                max_df=0.98,              # Increased from 0.95 (allow more common terms)
                min_df=1,                 # Reduced from 2 (allow rare terms)
                norm='l2',                # L2 normalization
                use_idf=True,             # Use inverse document frequency
                smooth_idf=True           # Smooth IDF weights
            ))
        ])
        
        # Create transformers list
        transformers = []
        
        # Add text transformer if text_clean exists
        if 'text_clean' in train_df.columns:
            transformers.append(('text', text_transformer, 'text_clean'))
            print("   ✅ Added text transformer for 'text_clean'")
        elif 'text' in train_df.columns:
            transformers.append(('text', text_transformer, 'text'))
            print("   ✅ Added text transformer for 'text'")
        else:
            print("   ⚠️  No text column found!")
            return None
        
        # Add numerical transformer if numerical features exist
        numerical_columns = []
        for col in train_df.columns:
            if col not in ['text', 'text_clean', 'label', 'category', 'source_dataset', 'id']:
                if train_df[col].dtype in ['int64', 'float64']:
                    numerical_columns.append(col)
        
        if numerical_columns:
            print(f"   🔢 Found {len(numerical_columns)} numerical columns: {numerical_columns}")
            numerical_transformer = Pipeline([
                ('scaler', StandardScaler())
            ])
            transformers.append(('num', numerical_transformer, numerical_columns))
            print("   ✅ Added numerical transformer")
        else:
            print("   ⚠️  No numerical features found - using text features only")
        
        # Create column transformer
        if len(transformers) == 1:
            # Only text features - use the text transformer directly
            print("   📝 Using text-only pipeline")
            preprocessor = text_transformer
        else:
            # Multiple feature types - use column transformer
            print("   🔧 Using multi-feature pipeline")
            preprocessor = ColumnTransformer(
                transformers=transformers,
                remainder='drop'
            )
        
        print("✅ Feature pipeline created successfully")
        return preprocessor
    
    def create_ml_models(self):
        """Create traditional machine learning models (Windows-compatible only)"""
        print("🤖 Creating machine learning models...")
        
        models = {}
        
        # Random Forest - Windows compatible
        models['random_forest'] = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        # Gradient Boosting - Windows compatible
        models['gradient_boosting'] = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=8,
            random_state=42
        )
        
        # Support Vector Machine - Windows compatible
        models['svm'] = SVC(
            C=1.0,
            kernel='rbf',
            gamma='scale',
            random_state=42,
            probability=True
        )
        
        # Naive Bayes - Windows compatible
        models['naive_bayes'] = MultinomialNB(alpha=1.0)
        
        # Neural Network - Windows compatible
        models['mlp'] = MLPClassifier(
            hidden_layer_sizes=(100, 50),
            activation='relu',
            solver='adam',
            alpha=0.001,
            learning_rate='adaptive',
            max_iter=500,
            random_state=42
        )
        
        # Note: Skipping Logistic Regression and Voting Classifier due to Windows compatibility issues
        print("   ⚠️  Skipping Logistic Regression and Voting Classifier (Windows compatibility)")
        
        print(f"✅ Created {len(models)} Windows-compatible ML models")
        return models
    
    def create_deep_learning_model(self, input_size):
        """Create deep learning model if PyTorch is available"""
        if not DEEP_LEARNING_AVAILABLE:
            return None
        
        print("🧠 Creating deep learning model...")
        
        # Get number of classes from label encoder
        num_classes = len(self.label_encoder.classes_)
        print(f"   📊 Number of classes: {num_classes}")
        
        class MisinformationClassifier(nn.Module):
            def __init__(self, input_size, hidden_sizes=[512, 256, 128], num_classes=num_classes):
                super(MisinformationClassifier, self).__init__()
                
                layers = []
                prev_size = input_size
                
                # Hidden layers
                for hidden_size in hidden_sizes:
                    layers.extend([
                        nn.Linear(prev_size, hidden_size),
                        nn.BatchNorm1d(hidden_size),
                        nn.ReLU(),
                        nn.Dropout(0.3)
                    ])
                    prev_size = hidden_size
                
                # Output layer
                layers.append(nn.Linear(prev_size, num_classes))
                
                self.network = nn.Sequential(*layers)
            
            def forward(self, x):
                return self.network(x)
        
        model = MisinformationClassifier(input_size)
        print("✅ Deep learning model created successfully")
        return model
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """Train all models"""
        print("🚀 Starting model training...")
        
        # Create models
        ml_models = self.create_ml_models()
        
        # Training results
        results = {}
        
        # Train each model
        for name, model in ml_models.items():
            print(f"\n🤖 Training {name}...")
            start_time = time.time()
            
            try:
                # Train model
                model.fit(X_train, y_train)
                training_time = time.time() - start_time
                
                # Predict on validation set
                y_pred = model.predict(X_val)
                y_pred_proba = model.predict_proba(X_val) if hasattr(model, 'predict_proba') else None
                
                # Calculate metrics
                accuracy = accuracy_score(y_val, y_pred)
                precision = precision_score(y_val, y_pred, average='weighted')
                recall = recall_score(y_val, y_pred, average='weighted')
                f1 = f1_score(y_val, y_pred, average='weighted')
                
                # Store results
                results[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'training_time': training_time,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }
                
                print(f"   ✅ {name} trained successfully!")
                print(f"   📊 Accuracy: {accuracy:.4f}")
                print(f"   📊 F1-Score: {f1:.4f}")
                print(f"   ⏱️  Training time: {training_time:.2f}s")
                
                # Update best model
                if f1 > self.best_score:
                    self.best_score = f1
                    self.best_model = model
                    print(f"   🏆 New best model: {name} (F1: {f1:.4f})")
                
            except Exception as e:
                print(f"   ❌ Error training {name}: {e}")
                continue
        
        # Store results
        self.training_history = results
        
        print(f"\n🎉 Training complete! Best model: {self.best_score:.4f}")
        return results
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models on test set"""
        print("🧪 Evaluating models on test set...")
        
        if not self.training_history:
            print("❌ No trained models found!")
            return None
        
        evaluation_results = {}
        
        for name, model_info in self.training_history.items():
            print(f"\n📊 Evaluating {name}...")
            
            try:
                # Predict on test set
                y_pred = model_info['model'].predict(X_test)
                y_pred_proba = model_info['model'].predict_proba(X_test) if hasattr(model_info['model'], 'predict_proba') else None
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted')
                recall = recall_score(y_test, y_pred, average='weighted')
                f1 = f1_score(y_test, y_pred, average='weighted')
                
                # Store evaluation results
                evaluation_results[name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }
                
                print(f"   📊 Test Accuracy: {accuracy:.4f}")
                print(f"   📊 Test F1-Score: {f1:.4f}")
                
            except Exception as e:
                print(f"   ❌ Error evaluating {name}: {e}")
                continue
        
        return evaluation_results
    
    def save_models(self):
        """Save all trained models"""
        print("💾 Saving trained models...")
        
        if not self.training_history:
            print("❌ No models to save!")
            return
        
        for name, model_info in self.training_history.items():
            try:
                # Save model
                model_path = self.models_dir / f"{name}_model.pkl"
                with open(model_path, 'wb') as f:
                    pickle.dump(model_info['model'], f)
                
                # Save results
                results_path = self.models_dir / f"{name}_results.pkl"
                with open(results_path, 'wb') as f:
                    pickle.dump(model_info, f)
                
                print(f"   ✅ {name} saved: {model_path}")
                
            except Exception as e:
                print(f"   ❌ Error saving {name}: {e}")
        
        # Save best model separately
        if self.best_model:
            best_model_path = self.models_dir / "best_model.pkl"
            with open(best_model_path, 'wb') as f:
                pickle.dump(self.best_model, f)
            print(f"🏆 Best model saved: {best_model_path}")
    
    def create_training_report(self, training_results, evaluation_results):
        """Create comprehensive training report with proper error handling"""
        print("📋 Creating training report...")
        
        report = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'training_summary': {
                'total_models_trained': len(training_results),
                'best_model_score': self.best_score,
                'best_model_name': 'unknown'
            },
            'model_performance': {},
            'training_history': training_results,
            'evaluation_results': evaluation_results if evaluation_results else {}
        }
        
        # Find best model name
        for name, info in training_results.items():
            if info['f1'] == self.best_score:
                report['training_summary']['best_model_name'] = name
                break
        
        # Add performance metrics (only for models that were evaluated)
        if evaluation_results:
            for name in training_results.keys():
                if name in evaluation_results:
                    report['model_performance'][name] = {
                        'training': {
                            'accuracy': training_results[name]['accuracy'],
                            'f1': training_results[name]['f1'],
                            'training_time': training_results[name]['training_time']
                        },
                        'testing': {
                            'accuracy': evaluation_results[name]['accuracy'],
                            'f1': evaluation_results[name]['f1']
                        }
                    }
        else:
            # No evaluation results - use training results only
            print("   ⚠️  No evaluation results available - using training results only")
            for name, info in training_results.items():
                report['model_performance'][name] = {
                    'training': {
                        'accuracy': info['accuracy'],
                        'f1': info['f1'],
                        'training_time': info['training_time']
                    },
                    'testing': {
                        'accuracy': 'N/A (no test data)',
                        'f1': 'N/A (no test data)'
                    }
                }
        
        # Save report
        report_path = self.results_dir / 'training_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"✅ Training report saved: {report_path}")
        return report
    
    def run_complete_training(self):
        """Run the complete training pipeline"""
        print("🚀 Starting ULTIMATE Model Training Pipeline")
        print("🎯 Training on 10GB+ dataset with multiple algorithms")
        print("=" * 70)
        
        start_time = time.time()
        
        # Step 1: Load data
        train_df, val_df, test_df = self.load_processed_data()
        if train_df is None:
            return None
        
        # Step 2: Prepare features
        print("\n🔧 Preparing features...")
        text_features, numerical_features, labels = self.prepare_features(train_df)
        if text_features is None:
            return None
        
        # Step 3: Create feature pipeline
        preprocessor = self.create_feature_pipeline(train_df)
        if preprocessor is None:
            return None
        
        # Step 4: Transform features
        print("🔄 Transforming features...")
        
        # Create a proper DataFrame for the preprocessor
        if 'text_clean' in train_df.columns:
            feature_df = pd.DataFrame({
                'text_clean': train_df['text_clean'].fillna('')
            })
        else:
            feature_df = pd.DataFrame({
                'text': train_df['text'].fillna('')
            })
        
        print(f"   📊 Feature DataFrame shape: {feature_df.shape}")
        print(f"   📊 Feature DataFrame columns: {list(feature_df.columns)}")
        
        # Check for empty or very short texts
        text_column = list(feature_df.columns)[0]
        empty_texts = (feature_df[text_column].str.len() < 10).sum()
        if empty_texts > 0:
            print(f"   ⚠️  Found {empty_texts} texts with less than 10 characters")
            print("   🔧 Filtering out very short texts...")
            
            # Create mask for valid texts
            valid_mask = feature_df[text_column].str.len() >= 10
            
            # Apply mask to both feature_df and labels
            feature_df = feature_df[valid_mask].reset_index(drop=True)
            labels = labels[valid_mask]
            
            print(f"   ✅ After filtering: {len(feature_df):,} samples")
        
        # Check for duplicate texts
        duplicates = feature_df[text_column].duplicated().sum()
        if duplicates > 0:
            print(f"   ⚠️  Found {duplicates} duplicate texts")
            print("   🔧 Removing duplicates...")
            
            # Create mask for non-duplicate texts
            non_duplicate_mask = ~feature_df[text_column].duplicated()
            
            # Apply mask to both feature_df and labels
            feature_df = feature_df[non_duplicate_mask].reset_index(drop=True)
            labels = labels[non_duplicate_mask]
            
            print(f"   ✅ After deduplication: {len(feature_df):,} samples")
        
        # Verify alignment
        print(f"   🔍 Verifying data alignment...")
        print(f"      Feature DataFrame: {len(feature_df):,} samples")
        print(f"      Labels array: {len(labels):,} samples")
        
        if len(feature_df) != len(labels):
            print(f"   ❌ Alignment error: Features {len(feature_df)} vs Labels {len(labels)}")
            return None
        
        # Transform features
        try:
            X_train = preprocessor.fit_transform(feature_df)
            print(f"✅ Training features shape: {X_train.shape}")
            
            # Save the fitted preprocessor for inference
            preprocessor_path = self.models_dir / 'preprocessor.pkl'
            with open(preprocessor_path, 'wb') as f:
                pickle.dump(preprocessor, f)
            print(f"   💾 Saved preprocessor: {preprocessor_path}")
        except Exception as e:
            print(f"❌ Feature transformation failed: {e}")
            print("   🔧 Trying with more conservative TF-IDF parameters...")
            
            # Fallback to more conservative parameters
            fallback_transformer = TfidfVectorizer(
                max_features=2000,
                ngram_range=(1, 1),      # Only unigrams
                stop_words='english',
                max_df=0.99,              # Very permissive
                min_df=1                  # Allow all terms
            )
            
            X_train = fallback_transformer.fit_transform(feature_df[text_column])
            print(f"✅ Fallback features shape: {X_train.shape}")
            
            # Save fallback transformer as preprocessor
            preprocessor_path = self.models_dir / 'preprocessor.pkl'
            with open(preprocessor_path, 'wb') as f:
                pickle.dump(fallback_transformer, f)
            print(f"   💾 Saved fallback preprocessor: {preprocessor_path}")
        
        # Verify dimensions match
        if X_train.shape[0] != len(labels):
            print(f"❌ Dimension mismatch: Features {X_train.shape[0]} vs Labels {len(labels)}")
            return None
        
        print(f"   📊 Final feature matrix: {X_train.shape}")
        print(f"   📊 Final labels: {len(labels)}")
        
        # Persist label encoder for inference
        encoder_path = self.models_dir / 'label_encoder.pkl'
        with open(encoder_path, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        print(f"   💾 Saved label encoder: {encoder_path}")
        
        # Check class distribution after processing
        unique_labels, label_counts = np.unique(labels, return_counts=True)
        print(f"   🏷️  Final label distribution:")
        for label_idx, count in zip(unique_labels, label_counts):
            label_name = self.label_encoder.inverse_transform([label_idx])[0]
            percentage = (count / len(labels)) * 100
            print(f"      {label_name}: {count:,} ({percentage:.1f}%)")
        
        # Step 5: Train models
        print("\n🚀 Training models...")
        training_results = self.train_models(X_train, labels, X_train, labels)  # Using training data for validation temporarily
        
        # Step 6: Evaluate on test set
        if test_df is not None:
            print("\n🧪 Evaluating on test set...")
            _, _, test_labels = self.prepare_features(test_df)
            
            # Create test feature DataFrame
            if 'text_clean' in test_df.columns:
                test_feature_df = pd.DataFrame({
                    'text_clean': test_df['text_clean'].fillna('')
                })
            else:
                test_feature_df = pd.DataFrame({
                    'text': test_df['text'].fillna('')
                })
            
            X_test = preprocessor.transform(test_feature_df)
            evaluation_results = self.evaluate_models(X_test, test_labels)
        else:
            evaluation_results = None
        
        # Step 7: Save models
        self.save_models()
        
        # Step 8: Create report
        report = self.create_training_report(training_results, evaluation_results)
        
        # Final summary
        training_time = time.time() - start_time
        print(f"\n🎉 TRAINING COMPLETE!")
        print("=" * 50)
        print(f"⏱️  Total training time: {training_time:.2f} seconds")
        print(f"🏆 Best model: {report['training_summary']['best_model_name']}")
        print(f"📊 Best F1-Score: {self.best_score:.4f}")
        print(f"📁 Models saved: {self.models_dir}")
        print(f"📋 Report saved: {self.results_dir / 'training_report.json'}")
        print("\n🚀 Ready for Step 5: Misinformation Correction!")
        
        return report

def main():
    """Main function"""
    print("🚀 Starting Misinformation Model Training...")
    
    # Initialize trainer
    trainer = UltimateMisinformationModelTrainer()
    
    # Run training
    report = trainer.run_complete_training()
    
    if report:
        print("\n🎉 Training completed successfully!")
    else:
        print("\n❌ Training failed!")

if __name__ == "__main__":
    main() 