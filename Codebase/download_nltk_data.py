#!/usr/bin/env python3
"""
Simple script to download required NLTK data for the misinformation detection project
"""

import nltk
import sys

def download_nltk_data():
    """Download all required NLTK data"""
    print("📥 Downloading required NLTK data...")
    
    required_packages = [
        'punkt',
        'stopwords', 
        'wordnet',
        'averaged_perceptron_tagger',
        'punkt_tab'
    ]
    
    for package in required_packages:
        try:
            print(f"   📦 Downloading {package}...")
            nltk.download(package, quiet=True)
            print(f"   ✅ {package} downloaded successfully")
        except Exception as e:
            print(f"   ❌ Failed to download {package}: {e}")
    
    print("\n🎉 NLTK data download complete!")
    print("You can now run the data preprocessor tests.")

if __name__ == "__main__":
    download_nltk_data() 