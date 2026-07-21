#!/usr/bin/env python3
"""
Test script for ultimate data preprocessor functionality
"""

def test_imports():
    """Test if all required libraries can be imported"""
    try:
        import pandas as pd
        import numpy as np
        import re
        from pathlib import Path
        from tqdm import tqdm
        import json
        import pickle
        from collections import Counter
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder
        print("✅ All required libraries imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_config():
    """Test if config can be imported"""
    try:
        from config import DATA_DIR, MODELS_DIR, RESULTS_DIR, MAX_TEXT_LENGTH, MIN_TEXT_LENGTH
        print(f"✅ Config imported successfully")
        print(f"   DATA_DIR: {DATA_DIR}")
        print(f"   MODELS_DIR: {MODELS_DIR}")
        print(f"   RESULTS_DIR: {RESULTS_DIR}")
        print(f"   MAX_TEXT_LENGTH: {MAX_TEXT_LENGTH}")
        print(f"   MIN_TEXT_LENGTH: {MIN_TEXT_LENGTH}")
        return True
    except ImportError as e:
        print(f"❌ Config import error: {e}")
        return False

def test_data_preprocessor():
    """Test if data preprocessor can be imported"""
    try:
        from data_preprocessor import UltimateDataPreprocessor
        print("✅ Ultimate data preprocessor imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Data preprocessor import error: {e}")
        return False

def test_text_cleaning():
    """Test text cleaning functionality"""
    try:
        from data_preprocessor import UltimateDataPreprocessor
        
        preprocessor = UltimateDataPreprocessor()
        
        # Test text cleaning
        test_texts = [
            "BREAKING: This is a test with http://example.com and test@email.com",
            "SHOCKING discovery! Scientists can't explain this phenomenon!!!",
            "Research study finds: This is factual information based on evidence.",
            "URGENT: This needs your attention NOW!",
            "Study indicates: Statistical analysis shows significant results."
        ]
        
        print("🧪 Testing text cleaning functionality...")
        
        for i, text in enumerate(test_texts):
            cleaned = preprocessor.clean_text(text)
            print(f"   Test {i+1}: {text[:50]}... → {cleaned[:50]}...")
        
        print("✅ Text cleaning test completed")
        return True
        
    except Exception as e:
        print(f"❌ Text cleaning test failed: {e}")
        return False

def test_feature_extraction():
    """Test feature extraction functionality"""
    try:
        from data_preprocessor import UltimateDataPreprocessor
        
        preprocessor = UltimateDataPreprocessor()
        
        # Test feature extraction
        test_text = "BREAKING: SHOCKING discovery! Scientists can't explain this phenomenon!!!"
        
        print("🧪 Testing feature extraction functionality...")
        
        features = preprocessor.extract_text_features(test_text)
        
        print(f"   📊 Extracted {len(features)} features:")
        for feature, value in features.items():
            print(f"      {feature}: {value}")
        
        print("✅ Feature extraction test completed")
        return True
        
    except Exception as e:
        print(f"❌ Feature extraction test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Testing Ultimate Data Preprocessor Setup")
    print("🎯 Target: 10GB+ dataset preprocessing with 50+ categories")
    print("=" * 60)
    
    tests = [
        ("Library Imports", test_imports),
        ("Config Import", test_config),
        ("Data Preprocessor Import", test_data_preprocessor),
        ("Text Cleaning", test_text_cleaning),
        ("Feature Extraction", test_feature_extraction)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n📋 Testing: {test_name}")
        if test_func():
            passed += 1
            print(f"✅ {test_name} PASSED")
        else:
            print(f"❌ {test_name} FAILED")
    
    print(f"\n📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Ready to run data preprocessor.")
        print("\n🚀 Next step: Run python data_preprocessor.py")
        print("🧹 This will preprocess your 10GB+ dataset with 50+ categories!")
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")
        print("\n💡 Try running: python setup_environment.py")

if __name__ == "__main__":
    main() 