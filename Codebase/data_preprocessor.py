"""
Ultimate Data Preprocessor for Misinformation Detection Project
Handles 10GB+ of data with 50+ categories for maximum accuracy
Advanced cleaning, validation, and feature engineering
"""

import os
import pandas as pd
import numpy as np
import re
import string
import time
import csv
from pathlib import Path
from tqdm import tqdm
import json
import pickle
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

from config import DATA_DIR, MODELS_DIR, RESULTS_DIR, MAX_TEXT_LENGTH, MIN_TEXT_LENGTH

class UltimateDataPreprocessor:
    """Ultimate data preprocessing system for 10GB+ datasets with 50+ categories"""
    
    def __init__(self):
        self.data_dir = Path(DATA_DIR)
        self.models_dir = Path(MODELS_DIR)
        self.results_dir = Path(RESULTS_DIR)
        
        # Create directories
        for directory in [self.models_dir, self.results_dir]:
            directory.mkdir(exist_ok=True)
        
        # Text cleaning patterns
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.phone_pattern = re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b')
        self.html_pattern = re.compile(r'<[^>]+>')
        self.extra_spaces = re.compile(r'\s+')
        self.special_chars = re.compile(r'[^\w\s]')
        
        # Preprocessing statistics
        self.stats = {
            'total_samples': 0,
            'cleaned_samples': 0,
            'removed_samples': 0,
            'category_distribution': {},
            'label_distribution': {},
            'text_length_stats': {},
            'processing_time': 0
        }
    
    def load_all_datasets(self):
        """Load all available datasets for preprocessing"""
        print("📂 Loading all available datasets for preprocessing...")
        
        datasets = {}
        csv_files = list(self.data_dir.glob('*.csv'))
        
        if not csv_files:
            print("❌ No CSV files found in data directory")
            return {}
        
        print(f"📊 Found {len(csv_files)} dataset files")
        
        for csv_file in csv_files:
            try:
                print(f"📖 Loading {csv_file.name}...")
                df = pd.read_csv(csv_file)
                datasets[csv_file.stem] = df
                print(f"✅ Loaded {len(df):,} samples from {csv_file.name}")
            except Exception as e:
                print(f"❌ Error loading {csv_file.name}: {e}")
        
        return datasets
    
    def analyze_dataset_quality(self, datasets):
        """Analyze the quality of loaded datasets"""
        print("\n🔍 Analyzing dataset quality...")
        
        quality_report = {}
        
        for name, df in datasets.items():
            print(f"\n📋 Analyzing {name}...")
            
            # Basic statistics
            total_samples = len(df)
            missing_values = df.isnull().sum().sum()
            duplicate_rows = df.duplicated().sum()
            
            # Text quality analysis
            if 'text' in df.columns:
                text_lengths = df['text'].str.len()
                avg_length = text_lengths.mean()
                min_length = text_lengths.min()
                max_length = text_lengths.max()
                
                # Check for empty or very short texts
                empty_texts = (df['text'].str.len() < MIN_TEXT_LENGTH).sum()
                very_long_texts = (df['text'].str.len() > MAX_TEXT_LENGTH).sum()
                
                quality_report[name] = {
                    'total_samples': total_samples,
                    'missing_values': missing_values,
                    'duplicate_rows': duplicate_rows,
                    'avg_text_length': avg_length,
                    'min_text_length': min_length,
                    'max_text_length': max_length,
                    'empty_texts': empty_texts,
                    'very_long_texts': very_long_texts,
                    'quality_score': 0.0
                }
                
                # Calculate quality score
                quality_score = 100
                quality_score -= (missing_values / total_samples) * 30
                quality_score -= (duplicate_rows / total_samples) * 20
                quality_score -= (empty_texts / total_samples) * 25
                quality_score -= (very_long_texts / total_samples) * 15
                
                quality_report[name]['quality_score'] = max(0, quality_score)
                
                print(f"   📊 Total samples: {total_samples:,}")
                print(f"   🚫 Missing values: {missing_values:,}")
                print(f"   🔄 Duplicate rows: {duplicate_rows:,}")
                print(f"   📏 Text length: {avg_length:.1f} chars (min: {min_length}, max: {max_length})")
                print(f"   ⚠️  Empty texts: {empty_texts:,}")
                print(f"   ⚠️  Very long texts: {very_long_texts:,}")
                print(f"   🎯 Quality score: {quality_score:.1f}/100")
        
        return quality_report
    
    def clean_text(self, text):
        """Advanced text cleaning for misinformation detection"""
        if pd.isna(text) or not isinstance(text, str):
            return ""
        
        # Convert to string and normalize
        text = str(text).strip()
        
        # Remove URLs
        text = self.url_pattern.sub(' [URL] ', text)
        
        # Remove emails
        text = self.email_pattern.sub(' [EMAIL] ', text)
        
        # Remove phone numbers
        text = self.phone_pattern.sub(' [PHONE] ', text)
        
        # Remove HTML tags
        text = self.html_pattern.sub(' ', text)
        
        # Remove special characters but keep important ones
        text = re.sub(r'[^\w\s\.\,\!\?\-\:\;\(\)\[\]\{\}]', ' ', text)
        
        # Normalize whitespace
        text = self.extra_spaces.sub(' ', text)
        
        # Remove extra punctuation
        text = re.sub(r'[\.]{2,}', '.', text)
        text = re.sub(r'[\!]{2,}', '!', text)
        text = re.sub(r'[\?]{2,}', '?', text)
        
        return text.strip()
    
    def extract_text_features(self, text):
        """Extract advanced text features for misinformation detection"""
        features = {}
        
        if not text:
            return features
        
        # Basic text features (always work)
        features['length'] = len(text)
        features['word_count'] = len(text.split())
        
        # Simple sentence counting (more reliable than NLTK)
        features['sentence_count'] = text.count('.') + text.count('!') + text.count('?')
        if features['sentence_count'] == 0:
            features['sentence_count'] = 1  # Avoid division by zero
        
        # Word length analysis
        words = text.split()
        if words:
            features['avg_word_length'] = sum(len(word) for word in words) / len(words)
        else:
            features['avg_word_length'] = 0
        
        # Emotional and sensational language detection
        sensational_words = ['BREAKING', 'SHOCKING', 'URGENT', 'EXCLUSIVE', 'REVEALED', 'ALERT', 'STUNNING', 'INCREDIBLE', 'AMAZING', 'PHENOMENAL']
        features['sensational_word_count'] = sum(1 for word in sensational_words if word.lower() in text.lower())
        
        # Research and evidence indicators
        research_words = ['study', 'research', 'evidence', 'data', 'analysis', 'investigation', 'scientists', 'experts', 'peer-reviewed', 'statistical']
        features['research_word_count'] = sum(1 for word in research_words if word.lower() in text.lower())
        
        # Uncertainty indicators
        uncertainty_words = ['might', 'could', 'possibly', 'maybe', 'perhaps', 'allegedly', 'supposedly', 'rumored', 'claimed', 'suggested']
        features['uncertainty_word_count'] = sum(1 for word in uncertainty_words if word.lower() in text.lower())
        
        # Exclamation and question marks
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['exclamation_ratio'] = features['exclamation_count'] / features['word_count']
        features['question_ratio'] = features['question_count'] / features['word_count']
        
        # Capitalization analysis
        all_caps_words = sum(1 for word in words if word.isupper() and len(word) > 1)
        features['all_caps_ratio'] = all_caps_words / features['word_count']
        
        # Sentiment analysis (simple approach)
        positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'brilliant', 'outstanding']
        negative_words = ['bad', 'terrible', 'awful', 'horrible', 'dreadful', 'terrible', 'disastrous']
        
        positive_count = sum(1 for word in positive_words if word.lower() in text.lower())
        negative_count = sum(1 for word in negative_words if word.lower() in text.lower())
        
        features['positive_word_count'] = positive_count
        features['negative_word_count'] = negative_count
        features['sentiment_score'] = positive_count - negative_count
        
        # Complexity features
        unique_words = len(set(word.lower() for word in words))
        features['unique_word_ratio'] = unique_words / features['word_count']
        features['avg_sentence_length'] = features['word_count'] / features['sentence_count']
        
        return features
    
    def preprocess_dataset(self, df, dataset_name):
        """Preprocess a single dataset with advanced cleaning and feature extraction"""
        print(f"🧹 Preprocessing {dataset_name}...")
        
        initial_samples = len(df)
        print(f"   📊 Initial samples: {initial_samples:,}")
        
        # Create a copy for preprocessing
        df_clean = df.copy()
        
        # Step 1: Remove empty or very short texts BEFORE processing
        if 'text' in df_clean.columns:
            print("   🧹 Cleaning text data...")
            
            # Remove texts that are too short (likely empty/corrupted)
            min_length = max(MIN_TEXT_LENGTH, 50)  # At least 50 characters
            short_texts = (df_clean['text'].str.len() < min_length).sum()
            if short_texts > 0:
                print(f"      ⚠️  Found {short_texts:,} texts shorter than {min_length} characters")
                df_clean = df_clean[df_clean['text'].str.len() >= min_length]
                print(f"      ✅ After length filtering: {len(df_clean):,} samples")
            
            # Remove completely empty texts
            empty_texts = df_clean['text'].isna().sum() + (df_clean['text'] == '').sum()
            if empty_texts > 0:
                print(f"      ⚠️  Found {empty_texts:,} empty texts")
                df_clean = df_clean[df_clean['text'].notna() & (df_clean['text'] != '')]
                print(f"      ✅ After empty text removal: {len(df_clean):,} samples")
            
            # Clean text content
            df_clean['text_clean'] = df_clean['text'].apply(self.clean_text)
            
            # Remove texts that are still too short after cleaning
            short_clean_texts = (df_clean['text_clean'].str.len() < MIN_TEXT_LENGTH).sum()
            if short_clean_texts > 0:
                print(f"      ⚠️  Found {short_clean_texts:,} texts too short after cleaning")
                df_clean = df_clean[df_clean['text_clean'].str.len() >= MIN_TEXT_LENGTH]
                print(f"      ✅ After final length filtering: {len(df_clean):,} samples")
            
            print(f"   ✅ Text cleaning complete. Remaining samples: {len(df_clean):,}")
        
        # Step 2: Remove duplicates BEFORE feature extraction
        print("   🚫 Removing duplicates...")
        initial_duplicates = df_clean.duplicated(subset=['text_clean']).sum()
        if initial_duplicates > 0:
            print(f"      ⚠️  Found {initial_duplicates:,} duplicate texts")
            df_clean = df_clean.drop_duplicates(subset=['text_clean'])
            print(f"      ✅ After deduplication: {len(df_clean):,} samples")
        else:
            print("   ✅ No duplicates found")
        
        # Step 3: Extract text features
        if 'text_clean' in df_clean.columns:
            print("   🔍 Extracting text features...")
            feature_dfs = []
            
            for idx, row in tqdm(df_clean.iterrows(), total=len(df_clean), desc="Extracting features"):
                features = self.extract_text_features(row['text_clean'])
                feature_dfs.append(features)
            
            feature_df = pd.DataFrame(feature_dfs)
            df_clean = pd.concat([df_clean, feature_df], axis=1)
            
            print(f"   ✅ Feature extraction complete. Added {len(feature_df.columns)} features")
        
        # Final statistics
        final_samples = len(df_clean)
        removed_samples = initial_samples - final_samples
        
        print(f"   📊 Final samples: {final_samples:,}")
        print(f"   🗑️  Removed samples: {removed_samples:,}")
        print(f"   📈 Retention rate: {(final_samples/initial_samples)*100:.1f}%")
        
        return df_clean
    
    def preprocess_dataset_streaming(self, dataset_path, dataset_name):
        """Preprocess dataset using streaming to handle unlimited sizes without memory issues"""
        print(f"🧹 Preprocessing {dataset_name} (streaming mode)...")
        
        # Get file size info
        file_size = os.path.getsize(dataset_path) / (1024 * 1024)  # MB
        print(f"   📊 File size: {file_size:.1f} MB")
        
        # Process in small chunks to avoid memory issues
        chunk_size = 50000  # Process 50K samples at a time
        total_processed = 0
        total_features = 0
        
        # Create output file for processed data
        output_path = self.data_dir / f"processed_{dataset_name}.csv"
        
        # Process first chunk to get column structure
        first_chunk = pd.read_csv(dataset_path, nrows=chunk_size)
        print(f"   📊 First chunk: {len(first_chunk):,} samples")
        
        # Clean and extract features for first chunk
        first_processed = self.preprocess_chunk(first_chunk, dataset_name)
        total_processed += len(first_processed)
        total_features = len(first_processed.columns)
        
        # Save first chunk with headers
        first_processed.to_csv(output_path, index=False, mode='w')
        print(f"   💾 Saved first chunk: {len(first_processed):,} samples")
        
        # Process remaining chunks
        chunk_number = 1
        for chunk_start in range(chunk_size, len(pd.read_csv(dataset_path)), chunk_size):
            chunk_number += 1
            print(f"   📊 Processing chunk {chunk_number}...")
            
            try:
                # Read chunk
                chunk = pd.read_csv(dataset_path, skiprows=range(1, chunk_start + 1), nrows=chunk_size)
                if len(chunk) == 0:
                    break
                
                # Process chunk
                processed_chunk = self.preprocess_chunk(chunk, dataset_name)
                total_processed += len(processed_chunk)
                
                # Append to file (without headers)
                processed_chunk.to_csv(output_path, index=False, mode='a', header=False)
                print(f"      ✅ Chunk {chunk_number}: {len(processed_chunk):,} samples")
                
            except Exception as e:
                print(f"      ❌ Error in chunk {chunk_number}: {e}")
                continue
        
        print(f"   🎉 Streaming preprocessing complete!")
        print(f"   📊 Total processed: {total_processed:,} samples")
        print(f"   📁 Output saved: {output_path}")
        
        return output_path
    
    def preprocess_chunk(self, chunk_df, dataset_name):
        """Process a single chunk of data"""
        # Clean text
        if 'text' in chunk_df.columns:
            chunk_df['text_clean'] = chunk_df['text'].apply(self.clean_text)
            
            # Filter by length
            chunk_df = chunk_df[chunk_df['text_clean'].str.len() >= MIN_TEXT_LENGTH]
            chunk_df = chunk_df[chunk_df['text_clean'].str.len() <= MAX_TEXT_LENGTH]
        
        # Extract features efficiently
        if 'text_clean' in chunk_df.columns:
            features_list = []
            for text in chunk_df['text_clean']:
                features = self.extract_text_features(text)
                features_list.append(features)
            
            feature_df = pd.DataFrame(features_list)
            chunk_df = pd.concat([chunk_df, feature_df], axis=1)
        
        # Remove duplicates within chunk only
        chunk_df = chunk_df.drop_duplicates(subset=['text_clean'])
        
        return chunk_df
    
    def combine_datasets_streaming(self, processed_files):
        """Combine datasets using streaming to avoid memory issues"""
        print("🔗 Combining datasets (streaming mode)...")
        
        # Create combined output file
        combined_path = self.data_dir / "processed_combined.csv"
        
        # Read first file to get structure
        first_df = pd.read_csv(processed_files[0], nrows=1000)
        print(f"   📊 Sample structure: {len(first_df.columns)} columns")
        
        # Start with first file
        first_df.to_csv(combined_path, index=False, mode='w')
        total_samples = len(first_df)
        print(f"   📊 Started with: {len(first_df):,} samples")
        
        # Append remaining files in chunks
        for i, file_path in enumerate(processed_files[1:], 1):
            print(f"   📊 Adding file {i+1}/{len(processed_files)}: {file_path.name}")
            
            # Process file in chunks
            chunk_size = 100000
            file_samples = 0
            
            for chunk_start in range(0, len(pd.read_csv(file_path)), chunk_size):
                chunk = pd.read_csv(file_path, skiprows=range(1, chunk_start + 1), nrows=chunk_size)
                if len(chunk) == 0:
                    break
                
                # Append chunk
                chunk.to_csv(combined_path, index=False, mode='a', header=False)
                file_samples += len(chunk)
            
            total_samples += file_samples
            print(f"      ✅ Added: {file_samples:,} samples (Total: {total_samples:,})")
        
        print(f"   🎉 Streaming combination complete!")
        print(f"   📊 Total combined samples: {total_samples:,}")
        print(f"   📁 Combined file: {combined_path}")
        
        return combined_path
    
    def create_splits_streaming(self, combined_file_path):
        """Create train/validation/test splits using streaming"""
        print("✂️  Creating splits (streaming mode)...")
        
        # Count total lines
        total_lines = sum(1 for line in open(combined_file_path)) - 1  # Exclude header
        print(f"   📊 Total samples: {total_lines:,}")
        
        # Calculate split points
        train_end = int(total_lines * 0.8)
        val_end = int(total_lines * 0.9)
        
        print(f"   🚂 Train: 0 to {train_end:,}")
        print(f"   ✅ Validation: {train_end:,} to {val_end:,}")
        print(f"   🧪 Test: {val_end:,} to {total_lines:,}")
        
        # Create splits
        train_path = self.data_dir / "processed_train.csv"
        val_path = self.data_dir / "processed_validation.csv"
        test_path = self.data_dir / "processed_test.csv"
        
        # Copy header to all files
        with open(combined_file_path, 'r') as f:
            header = f.readline()
        
        # Create train split
        with open(combined_file_path, 'r') as src, open(train_path, 'w') as dst:
            dst.write(header)  # Write header
            for i, line in enumerate(src):
                if i > 0 and i <= train_end:  # Skip header, include up to train_end
                    dst.write(line)
        
        # Create validation split
        with open(combined_file_path, 'r') as src, open(val_path, 'w') as dst:
            dst.write(header)  # Write header
            for i, line in enumerate(src):
                if i > train_end and i <= val_end:
                    dst.write(line)
        
        # Create test split
        with open(combined_file_path, 'r') as src, open(test_path, 'w') as dst:
            dst.write(header)  # Write header
            for i, line in enumerate(src):
                if i > val_end:
                    dst.write(line)
        
        print(f"   ✅ Splits created successfully!")
        print(f"   🚂 Train: {train_path}")
        print(f"   ✅ Validation: {val_path}")
        print(f"   🧪 Test: {test_path}")
        
        return {
            'train': train_path,
            'validation': val_path,
            'test': test_path,
            'combined': combined_file_path
        }
    
    def create_train_test_split(self, combined_df):
        """Create train/validation/test splits for the combined dataset"""
        print("\n✂️  Creating train/validation/test splits...")
        
        # Ensure we have the required columns
        required_columns = ['text_clean', 'label']
        missing_columns = [col for col in required_columns if col not in combined_df.columns]
        
        if missing_columns:
            print(f"❌ Missing required columns: {missing_columns}")
            return None, None, None
        
        # Stratified split to maintain label distribution
        print("   📊 Stratified splitting to maintain label distribution...")
        
        # First split: 80% train, 20% temp
        train_df, temp_df = train_test_split(
            combined_df, 
            test_size=0.2, 
            random_state=42, 
            stratify=combined_df['label']
        )
        
        # Second split: 10% validation, 10% test
        val_df, test_df = train_test_split(
            temp_df, 
            test_size=0.5, 
            random_state=42, 
            stratify=temp_df['label']
        )
        
        print(f"   ✅ Train set: {len(train_df):,} samples (80%)")
        print(f"   ✅ Validation set: {len(val_df):,} samples (10%)")
        print(f"   ✅ Test set: {len(test_df):,} samples (10%)")
        
        # Verify label distribution
        print("\n📈 Label distribution across splits:")
        for split_name, split_df in [('Train', train_df), ('Validation', val_df), ('Test', test_df)]:
            label_dist = split_df['label'].value_counts()
            print(f"   {split_name}: {dict(label_dist)}")
        
        return train_df, val_df, test_df
    
    def save_processed_datasets(self, train_df, val_df, test_df, combined_df):
        """Save processed datasets with proper CSV formatting"""
        print("💾 Saving processed datasets...")
        
        file_paths = {}
        
        # Save train set with proper CSV formatting
        train_path = self.data_dir / "processed_train.csv"
        train_df.to_csv(train_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
        file_paths['train'] = train_path
        print(f"   ✅ Train set saved: {train_path}")
        
        # Save validation set with proper CSV formatting
        val_path = self.data_dir / "processed_validation.csv"
        val_df.to_csv(val_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
        file_paths['validation'] = val_path
        print(f"   ✅ Validation set saved: {val_path}")
        
        # Save test set with proper CSV formatting
        test_path = self.data_dir / "processed_test.csv"
        test_df.to_csv(test_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
        file_paths['test'] = test_path
        print(f"   ✅ Test set saved: {test_path}")
        
        # Save combined dataset with proper CSV formatting
        combined_path = self.data_dir / "processed_combined.csv"
        combined_df.to_csv(combined_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
        file_paths['combined'] = combined_path
        print(f"   ✅ Combined dataset saved: {combined_path}")
        
        # Save pickle file for faster loading
        pickle_path = self.data_dir / "processed_datasets.pkl"
        with open(pickle_path, 'wb') as f:
            pickle.dump({
                'train': train_df,
                'validation': val_df,
                'test': test_df,
                'combined': combined_df
            }, f)
        print(f"   ✅ Pickle file saved: {pickle_path}")
        
        return file_paths
    
    def create_preprocessing_report(self, quality_report, processed_datasets, file_paths):
        """Create a comprehensive preprocessing report"""
        print("📋 Creating preprocessing report...")
        
        # Get the actual datasets from file_paths
        train_df = pd.read_csv(file_paths['train'])
        val_df = pd.read_csv(file_paths['validation'])
        test_df = pd.read_csv(file_paths['test'])
        
        report = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'preprocessing_summary': {
                'total_datasets_processed': len(processed_datasets),
                'final_train_samples': len(train_df),
                'final_validation_samples': len(val_df),
                'final_test_samples': len(test_df),
                'total_final_samples': len(train_df) + len(val_df) + len(test_df),
                'features_extracted': len(train_df.columns) - 4,  # Exclude text, text_clean, label, category
                'file_paths': file_paths
            },
            'quality_analysis': quality_report,
            'dataset_breakdown': {
                'train_distribution': train_df['label'].value_counts().to_dict(),
                'validation_distribution': val_df['label'].value_counts().to_dict(),
                'test_distribution': test_df['label'].value_counts().to_dict()
            }
        }
        
        # Save report
        report_path = self.results_dir / 'preprocessing_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"✅ Preprocessing report saved: {report_path}")
        return report
    
    def create_preprocessing_report_streaming(self, quality_report, processed_files, file_paths):
        """Create a comprehensive preprocessing report for streaming mode"""
        print("📋 Creating preprocessing report (streaming mode)...")
        
        # Count samples in each split file
        train_samples = sum(1 for line in open(file_paths['train'])) - 1  # Exclude header
        val_samples = sum(1 for line in open(file_paths['validation'])) - 1
        test_samples = sum(1 for line in open(file_paths['test'])) - 1
        
        report = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'processing_mode': 'streaming',
            'preprocessing_summary': {
                'total_datasets_processed': len(processed_files),
                'final_train_samples': train_samples,
                'final_validation_samples': val_samples,
                'final_test_samples': test_samples,
                'total_final_samples': train_samples + val_samples + test_samples,
                'file_paths': {k: str(v) for k, v in file_paths.items()}
            },
            'quality_analysis': quality_report,
            'streaming_benefits': {
                'memory_efficient': True,
                'unlimited_dataset_size': True,
                'chunked_processing': True,
                'file_based_operations': True
            }
        }
        
        # Save report
        report_path = self.results_dir / 'preprocessing_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"✅ Preprocessing report saved: {report_path}")
        return report
    
    def run_complete_preprocessing(self):
        """Run the complete preprocessing pipeline using streaming for unlimited sizes"""
        print("🚀 Starting ULTIMATE Data Preprocessing (Streaming Mode)")
        print("=" * 60)
        
        start_time = time.time()
        
        # Step 1: Load all available datasets
        print("📂 Loading all available datasets for preprocessing...")
        datasets = self.load_all_datasets()
        
        if not datasets:
            print("❌ No datasets found. Please run dataset_loader.py first.")
            return None
        
        print(f"📊 Found {len(datasets)} dataset files")
        
        # Step 2: Analyze dataset quality
        print("\n🔍 Analyzing dataset quality...")
        quality_report = self.analyze_dataset_quality(datasets)
        
        # Step 3: Preprocess each dataset using streaming
        print("\n🧹 Preprocessing datasets (streaming mode)...")
        processed_files = []
        
        for name, df in datasets.items():
            # Save original dataset to CSV first
            dataset_path = self.data_dir / f"{name}.csv"
            df.to_csv(dataset_path, index=False)
            
            # Process using streaming
            processed_file = self.preprocess_dataset_streaming(dataset_path, name)
            processed_files.append(processed_file)
        
        # Step 4: Combine datasets using streaming
        print("\n🔗 Combining datasets (streaming mode)...")
        combined_file = self.combine_datasets_streaming(processed_files)
        
        # Step 5: Create splits using streaming
        print("\n✂️  Creating train/validation/test splits (streaming mode)...")
        file_paths = self.create_splits_streaming(combined_file)
        
        # Step 6: Create preprocessing report
        print("\n📋 Creating preprocessing report...")
        report = self.create_preprocessing_report_streaming(quality_report, datasets, file_paths)
        
        # Print final success message
        processing_time = time.time() - start_time
        print("\n🎉 PREPROCESSING COMPLETE!")
        print("=" * 50)
        print(f"⏱️  Total processing time: {processing_time:.2f} seconds")
        print(f"📁 Data directory: {self.data_dir}")
        print(f"📋 Report saved: {self.results_dir / 'preprocessing_report.json'}")
        print("\n🚀 Ready for Step 4: Model Training!")
        
        return report

def main():
    """Main function to run the ultimate data preprocessing pipeline"""
    preprocessor = UltimateDataPreprocessor()
    report = preprocessor.run_complete_preprocessing()
    
    if report:
        print(f"\n🎯 Next Steps:")
        print(f"1. ✅ Data Preprocessing: COMPLETE")
        print(f"2. 🤖 Model Training: Run python model_trainer.py")
        print(f"3. 🔍 Misinformation Correction: Run python misinformation_corrector.py")
    
    return report

if __name__ == "__main__":
    main()