"""
Configuration file for Misinformation Detection Project
Replace placeholder values with actual API keys and settings
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# API Keys and External Services (Replace with actual values)
# Note: All services below are free/open-source alternatives

# Hugging Face (Free tier available)
HUGGINGFACE_API_KEY = os.getenv('HUGGINGFACE_API_KEY', 'your_huggingface_token_here')

# OpenAI (Free tier available - 3 months)
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', 'your_openai_api_key_here')

# Google Colab (Free tier available)
GOOGLE_COLAB_TOKEN = os.getenv('GOOGLE_COLAB_TOKEN', 'your_google_colab_token_here')

# Web Scraping Settings
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3

# Model Training Settings
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
MAX_EPOCHS = 10
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

# Data Processing Settings
MAX_TEXT_LENGTH = 512
MIN_TEXT_LENGTH = 10
TRAIN_TEST_SPLIT = 0.8

# File Paths
DATA_DIR = "data"
MODELS_DIR = "models"
LOGS_DIR = "logs"
RESULTS_DIR = "results"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, RESULTS_DIR]:
    os.makedirs(directory, exist_ok=True) 