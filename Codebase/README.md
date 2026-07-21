# Misinformation Detection & Correction

End-to-end pipeline to detect and correct misinformation at scale.

### Features
- 10GB+ synthetic and quality datasets with diverse topics
- Streaming preprocessing (handles arbitrarily large datasets)
- Multi-model training (RF, GB, SVM, NB, MLP) and best-model selection
- Real-time correction system with:
  - Heuristic sanity checks for obvious facts
  - Trained model predictions
  - Online learning via user feedback (HashingVectorizer + SGD)
  - Persistent memory that survives restarts and deployments

### Project Structure
- `dataset_loader.py` / synthetic dataset generators
- `data_preprocessor.py` (streaming mode, robust CSV saving)
- `model_trainer.py` (saves best model, preprocessor, label encoder)
- `misinformation_corrector.py` (interactive correction with online learning)
- `config.py` (paths and parameters)
- `data/` (processed data and feedback memory)
- `models/` (saved models and preprocessors)

### Quick Start
1) Environment
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell
pip install -r requirements.txt
```

2) (Optional) Generate quality datasets
```bash
python quality_dataset_generator.py
```

3) Preprocess (streaming, safe for huge data)
```bash
python data_preprocessor.py
```

4) Train models and persist artifacts
```bash
python model_trainer.py
# Produces models/best_model.pkl, models/preprocessor.pkl, models/label_encoder.pkl
```

5) Run correction system (interactive)
```bash
python misinformation_corrector.py
```
- When prompted, provide feedback (y/n). If incorrect, supply the correct label (fake/real).
- The online model updates immediately and saves to disk.

### Persistence & Collaboration
Artifacts to commit if you want others to inherit learning:
- `data/feedback_memory.jsonl`
- `models/best_model.pkl`
- `models/preprocessor.pkl`
- `models/label_encoder.pkl`
- `models/online_model.pkl`
- `models/online_model_meta.json`

Consider Git LFS for large files in `models/`.

### Git Ignore
A `.gitignore` is provided to avoid committing large interim files by default. Add LFS for models if needed.

### Notes
- CSVs are saved with quoting and escaping for safe parsing.
- On Windows, we use Windows-compatible models by default.
- The system supports heuristic corrections and thresholding to reduce low-confidence "real" outputs. 

## Installation

- Requirements: Python 3.9–3.12 (Windows/macOS/Linux), 8GB+ RAM recommended
- Optional: Git LFS for large model/data artifacts

Steps:
```bash
# 1) Clone
git clone <your-repo-url>
cd misinfo

# 2) Create venv
python -m venv .venv
# Windows PowerShell
. .venv/Scripts/activate
# macOS/Linux
# source .venv/bin/activate

# 3) Install deps
pip install --upgrade pip
pip install -r requirements.txt

# 4) (Optional) Install Git LFS and track models/data
# https://git-lfs.com/
# git lfs install
```

Windows notes:
- If you see build errors (e.g., during `pip install`) install Microsoft C++ Build Tools and retry
- Use PowerShell as admin if permission issues occur

CUDA/GPU (optional):
- The current pipeline uses scikit-learn and CPU by default. If you later add PyTorch GPU models, install CUDA-compatible torch builds per PyTorch docs.

## Troubleshooting

- CSV parsing errors ("Error tokenizing data..."):
  - We save CSVs with quoting/escaping. If you bring external CSVs, ensure proper CSV formatting or re-save via pandas with `quoting=csv.QUOTE_ALL, escapechar='\\'`.

- Memory errors on large datasets:
  - Use the included streaming preprocessing (`data_preprocessor.py`), which never loads all data into RAM.

- Windows-specific error "No module named '_posixsubprocess'":
  - Some scikit-learn estimators can trigger this on Windows. The trainer uses Windows-compatible models (RF/GB/SVM/NB/MLP). Avoid `LogisticRegression`/`VotingClassifier` on Windows or run WSL/Linux.

- Git LFS pointers showing instead of files:
  - Run `git lfs install` and `git lfs pull` to fetch large artifacts.

- NLTK downloads / tokenizers:
  - The preprocessor avoids heavy NLTK dependencies; no manual NLTK download is required.

- Model mismatch between trainer and corrector:
  - Ensure `models/preprocessor.pkl` and `models/label_encoder.pkl` exist (saved by `model_trainer.py`). Re-run training if missing.

- Persisting learned corrections:
  - User feedback is saved to `data/feedback_memory.jsonl` and online model to `models/online_model*.{pkl,json}`. Commit these if you want others to inherit your updates. 