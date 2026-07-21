"""
Environment Setup Script for Misinformation Detection Project
This script checks and installs all required dependencies
"""

import subprocess
import sys
import importlib
import os

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ is required. Current version:", sys.version)
        return False
    print(f"✅ Python version: {sys.version}")
    return True

def check_library(library_name, import_name=None):
    """Check if a library is installed"""
    if import_name is None:
        import_name = library_name
    
    try:
        importlib.import_module(import_name)
        print(f"✅ {library_name} is installed")
        return True
    except ImportError:
        print(f"❌ {library_name} is NOT installed")
        return False

def install_library(library_name):
    """Install a library using pip"""
    try:
        print(f"📦 Installing {library_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", library_name])
        print(f"✅ {library_name} installed successfully")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ Failed to install {library_name}")
        return False

def main():
    """Main setup function"""
    print("🚀 Setting up Misinformation Detection Project Environment")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        print("Please upgrade Python and try again.")
        return
    
    # List of required libraries with their import names
    required_libraries = {
        'numpy': 'numpy',
        'pandas': 'pandas',
        'scikit-learn': 'sklearn',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'torch': 'torch',
        'transformers': 'transformers',
        'nltk': 'nltk',
        'spacy': 'spacy',
        'textblob': 'textblob',
        'requests': 'requests',
        'beautifulsoup4': 'bs4',
        'python-dotenv': 'dotenv',
        'tqdm': 'tqdm'
    }
    
    print("\n📋 Checking required libraries...")
    missing_libraries = []
    
    for lib_name, import_name in required_libraries.items():
        if not check_library(lib_name, import_name):
            missing_libraries.append(lib_name)
    
    if missing_libraries:
        print(f"\n⚠️  Missing libraries: {', '.join(missing_libraries)}")
        print("Installing missing libraries...")
        
        for lib in missing_libraries:
            install_library(lib)
        
        print("\n🔄 Re-checking installations...")
        all_installed = True
        for lib_name, import_name in required_libraries.items():
            if not check_library(lib_name, import_name):
                all_installed = False
        
        if all_installed:
            print("\n✅ All required libraries are now installed!")
        else:
            print("\n❌ Some libraries failed to install. Please check manually.")
    else:
        print("\n✅ All required libraries are already installed!")
    
    # Create project directories
    print("\n📁 Creating project directories...")
    directories = ['data', 'models', 'logs', 'results']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    print("\n🎉 Environment setup complete!")
    print("\nNext steps:")
    print("1. Copy env_example.txt to .env and add your API keys (optional)")
    print("2. Run: python dataset_loader.py")
    print("3. Follow the testing guide at each step")

if __name__ == "__main__":
    main() 