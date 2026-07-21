#!/usr/bin/env python3
"""
Misinformation Correction System
Uses trained models to detect and correct misinformation in real-time
"""

import os
import pandas as pd
import numpy as np
import pickle
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import SGDClassifier
from sklearn.feature_extraction.text import HashingVectorizer
import re

# Configuration
from config import DATA_DIR, MODELS_DIR, RESULTS_DIR

class MisinformationCorrector:
    """Real-time misinformation detection and correction system"""
    
    def __init__(self):
        self.data_dir = Path(DATA_DIR)
        self.models_dir = Path(MODELS_DIR)
        self.results_dir = Path(MODELS_DIR)
        
        # Initialize components
        self.models = {}
        self.preprocessor = None
        self.label_encoder = None
        self.correction_database = {}
        
        # Persistent feedback memory and online learner
        self.feedback_path = self.data_dir / "feedback_memory.jsonl"
        self.online_model_path = self.models_dir / "online_model.pkl"
        self.online_meta_path = self.models_dir / "online_model_meta.json"
        self.online_vectorizer = HashingVectorizer(
            n_features=2**18,
            alternate_sign=False,
            stop_words='english',
            ngram_range=(1, 2)
        )
        self.online_model = SGDClassifier(loss='log_loss', random_state=42)
        self.online_fitted = False
        self.online_classes = np.array([0, 1])  # 0=fake, 1=real
        
        # Simple knowledge checks for obvious facts (heuristics)
        self.knowledge_checks = [
            {
                'category': 'science',
                'topic': 'sun_rises_direction',
                'truth_regex': re.compile(r"\b(sun)\b.*\b(rises|rise)\b.*\b(east)\b", re.I),
                'false_regex': re.compile(r"\b(sun)\b.*\b(rises|rise)\b.*\b(west|north|south)\b", re.I),
                'correction': {
                    'claim': 'Incorrect sun rising direction',
                    'truth': 'On Earth, the Sun appears to rise in the east and set in the west due to Earth’s rotation.',
                    'sources': ['NASA', 'NOAA', 'Basic astronomy textbooks'],
                    'confidence': 0.999
                }
            },
            {
                'category': 'law',
                'topic': 'murder_illegal',
                'truth_regex': re.compile(r"\b(murder)\b.*\b(is|are)\b.*\b(illegal|crime)\b", re.I),
                'false_regex': re.compile(r"\b(murder)\b.*\b(is not|isn\'t|aren\'t|not)\b.*\b(crime|illegal)\b", re.I),
                'correction': {
                    'claim': 'Murder is not a crime',
                    'truth': 'In virtually all jurisdictions, murder is a serious criminal offense punishable by law.',
                    'sources': ['Criminal codes of most countries', 'UNODC'],
                    'confidence': 0.999
                }
            },
            {
                'category': 'health',
                'topic': 'covid_vaccines_available',
                'truth_regex': re.compile(r"\b(covid|covid-19|coronavirus)\b.*\b(vaccine|vaccines)\b.*\b(available|authorized|approved)\b", re.I),
                'false_regex': re.compile(r"\b(covid|covid-19|coronavirus)\b.*\b(vaccine|vaccines)\b.*\b(not available|unavailable|no longer available)\b", re.I),
                'correction': {
                    'claim': 'Covid vaccines are not available',
                    'truth': 'COVID-19 vaccines have been authorized and available in most countries since late 2020/early 2021 (availability can vary by location and time).',
                    'sources': ['WHO', 'CDC', 'EMA'],
                    'confidence': 0.98
                }
            }
        ]
        
        # Load trained components
        self.load_trained_components()
        
        # Initialize correction database
        self.initialize_correction_database()
        
        # Load online learner and memory
        self.load_online_components()
        self.train_online_from_memory()
        
        print("🚀 Misinformation Correction System Initialized!")
        print(f"📁 Models loaded: {len(self.models)}")
        print(f"📁 Correction database: {len(self.correction_database)} entries")
    
    def load_trained_components(self):
        """Load trained models and preprocessing components"""
        print("📂 Loading trained components...")
        
        try:
            # Load best model
            best_model_path = self.models_dir / "best_model.pkl"
            if best_model_path.exists():
                with open(best_model_path, 'rb') as f:
                    self.models['best'] = pickle.load(f)
                print("   ✅ Best model loaded successfully")
            else:
                print("   ⚠️  Best model not found, will use available models")
            
            # Load all available models
            model_files = list(self.models_dir.glob("*_model.pkl"))
            for model_file in model_files:
                model_name = model_file.stem.replace('_model', '')
                try:
                    with open(model_file, 'rb') as f:
                        self.models[model_name] = pickle.load(f)
                    print(f"   ✅ {model_name} model loaded")
                except Exception as e:
                    print(f"   ❌ Failed to load {model_name}: {e}")
            
            # Load preprocessor (if available)
            preprocessor_path = self.models_dir / "preprocessor.pkl"
            if preprocessor_path.exists():
                with open(preprocessor_path, 'rb') as f:
                    self.preprocessor = pickle.load(f)
                print("   ✅ Preprocessor loaded")
            else:
                print("   ⚠️  Preprocessor not found, will create new one")
                self.create_fallback_preprocessor()
            
            # Load label encoder
            encoder_path = self.models_dir / "label_encoder.pkl"
            if encoder_path.exists():
                with open(encoder_path, 'rb') as f:
                    self.label_encoder = pickle.load(f)
                print("   ✅ Label encoder loaded")
            else:
                print("   ⚠️  Label encoder not found, will create new one")
                self.create_fallback_encoder()
                
        except Exception as e:
            print(f"❌ Error loading components: {e}")
            print("   🔧 Creating fallback components...")
            self.create_fallback_components()
    
    def create_fallback_preprocessor(self):
        """Create fallback preprocessor if trained one not available"""
        print("   🔧 Creating fallback preprocessor...")
        self.preprocessor = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words='english',
            max_df=0.98,
            min_df=1
        )
    
    def create_fallback_encoder(self):
        """Create fallback label encoder"""
        print("   🔧 Creating fallback label encoder...")
        self.label_encoder = LabelEncoder()
        self.label_encoder.classes_ = np.array(['fake', 'real'])
    
    def create_fallback_components(self):
        """Create all fallback components"""
        self.create_fallback_preprocessor()
        self.create_fallback_encoder()
        
        # Create a simple fallback model
        from sklearn.ensemble import RandomForestClassifier
        self.models['fallback'] = RandomForestClassifier(n_estimators=100, random_state=42)
        print("   ✅ Fallback components created")
    
    def initialize_correction_database(self):
        """Initialize database of common misinformation corrections"""
        print("📚 Initializing correction database...")
        
        self.correction_database = {
            'health': {
                'vaccines_cause_autism': {
                    'claim': 'Vaccines cause autism',
                    'truth': 'Multiple large-scale studies have found no link between vaccines and autism. The original study suggesting this link has been retracted and debunked.',
                    'sources': ['CDC', 'WHO', 'The Lancet (retracted study)', 'Multiple peer-reviewed studies'],
                    'confidence': 0.99
                },
                'vitamin_c_cures_cancer': {
                    'claim': 'Vitamin C cures cancer',
                    'truth': 'While vitamin C is important for health, there is no scientific evidence that it cures cancer. Cancer treatment requires evidence-based medical interventions.',
                    'sources': ['National Cancer Institute', 'American Cancer Society', 'Peer-reviewed medical journals'],
                    'confidence': 0.95
                }
            },
            'politics': {
                'election_fraud_2020': {
                    'claim': 'Widespread election fraud in 2020 US election',
                    'truth': 'Multiple audits, court cases, and investigations found no evidence of widespread fraud that would have changed the election outcome.',
                    'sources': ['Department of Justice', 'Multiple state audits', 'Federal courts', 'Election security experts'],
                    'confidence': 0.98
                }
            },
            'science': {
                'climate_change_hoax': {
                    'claim': 'Climate change is a hoax',
                    'truth': 'Climate change is supported by overwhelming scientific evidence from thousands of studies and 97% of climate scientists agree it is real and human-caused.',
                    'sources': ['NASA', 'IPCC', 'National Academies of Science', 'Peer-reviewed climate research'],
                    'confidence': 0.99
                }
            },
            'business': {
                'cryptocurrency_get_rich_quick': {
                    'claim': 'Invest in this cryptocurrency to get rich quick',
                    'truth': 'Cryptocurrency investments are highly volatile and risky. There is no guaranteed way to get rich quick, and most people lose money.',
                    'sources': ['SEC', 'Financial regulators', 'Investment experts', 'Market analysis'],
                    'confidence': 0.90
                }
            }
        }
        
        print(f"   ✅ Correction database initialized with {len(self.correction_database)} categories")
    
    def load_online_components(self):
        try:
            if self.online_model_path.exists():
                with open(self.online_model_path, 'rb') as f:
                    self.online_model = pickle.load(f)
                self.online_fitted = True
            if self.online_meta_path.exists():
                with open(self.online_meta_path, 'r') as f:
                    meta = json.load(f)
                if meta.get('classes') == ['fake', 'real']:
                    self.online_classes = np.array([0, 1])
            print("   ✅ Online learning components loaded")
        except Exception as e:
            print(f"   ⚠️  Online components load warning: {e}")
    
    def save_online_components(self):
        try:
            with open(self.online_model_path, 'wb') as f:
                pickle.dump(self.online_model, f)
            with open(self.online_meta_path, 'w') as f:
                json.dump({'classes': ['fake', 'real'], 'updated_at': time.time()}, f)
            print("   💾 Online model saved")
        except Exception as e:
            print(f"   ⚠️  Failed to save online components: {e}")
    
    def append_feedback(self, text: str, correct_label: str):
        try:
            self.feedback_path.parent.mkdir(exist_ok=True)
            with open(self.feedback_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({
                    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'text': text,
                    'label': correct_label
                }) + "\n")
            print("   ✅ Feedback saved")
        except Exception as e:
            print(f"   ⚠️  Failed to persist feedback: {e}")
    
    def train_online_from_memory(self, max_lines: int = 50000):
        if not self.feedback_path.exists():
            return
        X_texts = []
        y = []
        try:
            with open(self.feedback_path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i >= max_lines:
                        break
                    try:
                        rec = json.loads(line)
                        lbl = rec.get('label', '').lower()
                        if lbl in ('fake', 'real') and rec.get('text'):
                            X_texts.append(self.preprocess_text(rec['text']))
                            y.append(0 if lbl == 'fake' else 1)
                    except Exception:
                        continue
            if X_texts:
                X = self.online_vectorizer.transform(X_texts)
                if not self.online_fitted:
                    self.online_model.partial_fit(X, np.array(y), classes=self.online_classes)
                    self.online_fitted = True
                else:
                    self.online_model.partial_fit(X, np.array(y))
                self.save_online_components()
                print(f"   ✅ Online model trained on {len(y)} feedback samples")
        except Exception as e:
            print(f"   ⚠️  Online training from memory failed: {e}")

    def preprocess_text(self, text: str) -> str:
        """Preprocess input text for analysis"""
        if not text or not isinstance(text, str):
            return ""
        
        # Basic text cleaning
        text = text.lower()
        text = re.sub(r'http[s]?://\S+', '', text)  # Remove URLs
        text = re.sub(r'[^\w\s]', '', text)  # Remove special characters
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        text = text.strip()
        
        return text
    
    def extract_features(self, text: str) -> np.ndarray:
        """Extract features from text using preprocessor"""
        try:
            if self.preprocessor:
                # Use trained preprocessor
                features = self.preprocessor.transform([text])
                return features
            else:
                # Fallback feature extraction
                return self.fallback_feature_extraction(text)
        except Exception as e:
            print(f"⚠️  Feature extraction failed: {e}")
            return self.fallback_feature_extraction(text)
    
    def fallback_feature_extraction(self, text: str) -> np.ndarray:
        """Simple fallback feature extraction"""
        # Create a simple feature vector based on text characteristics
        features = np.zeros((1, 100))  # 100-dimensional feature vector
        
        # Text length features
        features[0, 0] = len(text) / 1000  # Normalized length
        features[0, 1] = len(text.split()) / 100  # Word count
        
        # Content features
        features[0, 2] = text.count('!') / 10  # Exclamation marks
        features[0, 3] = text.count('?') / 10  # Question marks
        features[0, 4] = text.count('urgent') + text.count('breaking') + text.count('shocking')
        
        return features
    
    def apply_sanity_checks(self, text: str) -> Optional[Dict]:
        """Apply quick heuristic fact checks; return correction result if mismatch is detected."""
        processed_text = self.preprocess_text(text)
        for rule in self.knowledge_checks:
            if rule['false_regex'].search(processed_text):
                return {
                    'label': 'fake',
                    'confidence': float(rule['correction']['confidence']),
                    'corrections': [{
                        'category': rule['category'],
                        'topic': rule['topic'],
                        'correction': rule['correction'],
                        'relevance_score': 1.0
                    }]
                }
        return None

    def detect_misinformation(self, text: str, model_name: str = 'best') -> Dict:
        """Detect misinformation in text using specified model (with thresholding and online blend)."""
        print(f"🔍 Analyzing text with {model_name} model...")
        
        sanity = self.apply_sanity_checks(text)
        if sanity:
            return {
                'text': text[:100] + '...' if len(text) > 100 else text,
                'processed_text': self.preprocess_text(text)[:100] + '...' if len(self.preprocess_text(text)) > 100 else self.preprocess_text(text),
                'label': sanity['label'],
                'confidence': sanity['confidence'],
                'model_used': 'heuristic_sanity_checks',
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
        
        processed_text = self.preprocess_text(text)
        if not processed_text:
            return {'error': 'Text is empty or invalid', 'confidence': 0.0, 'label': 'unknown'}
        
        # Base model
        base_pred_label = 'uncertain'
        base_conf = 0.0
        model = self.models.get(model_name)
        features = self.extract_features(processed_text)
        if model:
            try:
                if hasattr(model, 'predict_proba'):
                    proba = model.predict_proba(features)[0]
                    base_idx = int(np.argmax(proba))
                    base_conf = float(np.max(proba))
                else:
                    base_idx = int(model.predict(features)[0])
                    base_conf = 0.6
                if self.label_encoder is not None and hasattr(self.label_encoder, 'inverse_transform'):
                    base_pred_label = self.label_encoder.inverse_transform([base_idx])[0]
                else:
                    base_pred_label = 'fake' if base_idx == 0 else 'real'
            except Exception as e:
                print(f"   ⚠️  Base model prediction failed: {e}")
        
        # Online model blend
        online_label = None
        online_conf = 0.0
        if self.online_fitted:
            try:
                X_online = self.online_vectorizer.transform([processed_text])
                if hasattr(self.online_model, 'predict_proba'):
                    op = self.online_model.predict_proba(X_online)[0]
                    oidx = int(np.argmax(op))
                    online_conf = float(np.max(op))
                else:
                    oidx = int(self.online_model.predict(X_online)[0])
                    online_conf = 0.6
                online_label = 'fake' if oidx == 0 else 'real'
            except Exception as e:
                print(f"   ⚠️  Online model prediction failed: {e}")
        
        # Decision logic: prefer confident online; else base with threshold
        decision_threshold = 0.65
        final_label = base_pred_label
        final_conf = base_conf
        source = model_name
        
        if online_label and online_conf >= max(base_conf, 0.7):
            final_label = online_label
            final_conf = online_conf
            source = 'online_sgd'
        if final_label == 'real' and final_conf < decision_threshold:
            final_label = 'uncertain'
        
        result = {
            'text': text[:100] + '...' if len(text) > 100 else text,
            'processed_text': processed_text[:100] + '...' if len(processed_text) > 100 else processed_text,
            'label': final_label,
            'confidence': final_conf,
            'model_used': source,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        print(f"   ✅ Analysis complete: {final_label} (confidence: {final_conf:.3f}) via {source}")
        return result
    
    def find_corrections(self, text: str, label: str) -> List[Dict]:
        """Find relevant corrections for detected misinformation"""
        if label != 'fake':
            return []
        
        corrections = []
        processed_text = self.preprocess_text(text).lower()
        
        # Search for relevant corrections
        for category, topics in self.correction_database.items():
            for topic, correction in topics.items():
                # Check if topic keywords are in the text
                topic_keywords = topic.replace('_', ' ').split()
                if any(keyword in processed_text for keyword in topic_keywords):
                    corrections.append({
                        'category': category,
                        'topic': topic,
                        'correction': correction,
                        'relevance_score': self.calculate_relevance(processed_text, topic_keywords)
                    })
        
        # Sort by relevance
        corrections.sort(key=lambda x: x['relevance_score'], reverse=True)
        return corrections[:3]  # Return top 3 corrections
    
    def calculate_relevance(self, text: str, keywords: List[str]) -> float:
        """Calculate relevance score between text and keywords"""
        if not keywords:
            return 0.0
        
        matches = sum(1 for keyword in keywords if keyword in text)
        return matches / len(keywords)
    
    def correct_misinformation(self, text: str, model_name: str = 'best') -> Dict:
        """Complete misinformation detection and correction with heuristics and model."""
        print(f"🚀 Starting misinformation correction for text...")
        print(f"   📝 Text length: {len(text)} characters")
        
        # Detect
        detection_result = self.detect_misinformation(text, model_name)
        if 'error' in detection_result:
            return detection_result
        
        # Corrections
        corrections = []
        if detection_result['label'] == 'fake':
            # Prefer heuristic corrections if present
            sanity = self.apply_sanity_checks(text)
            if sanity and sanity.get('corrections'):
                corrections = sanity['corrections']
            else:
                corrections = self.find_corrections(text, detection_result['label'])
        
        # Compile
        result = {
            'detection': detection_result,
            'corrections': corrections,
            'summary': self.generate_summary(detection_result, corrections),
            'recommendations': self.generate_recommendations(detection_result, corrections)
        }
        return result
    
    def generate_summary(self, detection: Dict, corrections: List[Dict]) -> str:
        """Generate summary of detection and correction results"""
        label = detection['label']
        confidence = detection['confidence']
        
        if label == 'fake':
            if corrections:
                return f"This text appears to contain misinformation (confidence: {confidence:.1%}). {len(corrections)} relevant corrections were found."
            else:
                return f"This text appears to contain misinformation (confidence: {confidence:.1%}). No specific corrections were found, but fact-checking is recommended."
        elif label == 'uncertain':
            return f"The system is uncertain about this claim (confidence: {confidence:.1%}). Manual fact-checking is recommended."
        else:
            return f"This text appears to be factual (confidence: {confidence:.1%})."
    
    def generate_recommendations(self, detection: Dict, corrections: List[Dict]) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        if detection['label'] == 'fake':
            recommendations.append("Verify information from multiple reliable sources")
            recommendations.append("Check if claims are supported by evidence")
            recommendations.append("Be skeptical of sensational or urgent language")
            
            if corrections:
                recommendations.append("Review the provided corrections and fact-checks")
                recommendations.append("Share corrected information with others")
        
        else:
            recommendations.append("Continue to verify information from reliable sources")
            recommendations.append("Maintain critical thinking when consuming information")
        
        return recommendations
    
    def batch_analysis(self, texts: List[str], model_name: str = 'best') -> List[Dict]:
        """Analyze multiple texts in batch"""
        print(f"📊 Starting batch analysis of {len(texts)} texts...")
        
        results = []
        for i, text in enumerate(texts):
            print(f"   📝 Processing text {i+1}/{len(texts)}...")
            result = self.correct_misinformation(text, model_name)
            results.append(result)
        
        print(f"✅ Batch analysis complete!")
        return results
    
    def save_analysis_results(self, results: List[Dict], filename: str = None):
        """Save analysis results to file"""
        if not filename:
            filename = f"misinformation_analysis_{time.strftime('%Y%m%d_%H%M%S')}.json"
        
        file_path = self.results_dir / filename
        
        try:
            with open(file_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"✅ Analysis results saved: {file_path}")
        except Exception as e:
            print(f"❌ Failed to save results: {e}")
    
    def interactive_mode(self):
        """Run interactive misinformation correction mode with feedback learning"""
        print("🎯 Interactive Misinformation Correction Mode")
        print("=" * 50)
        print("Enter text to analyze (or 'quit' to exit):")
        
        while True:
            try:
                user_input = input("\n📝 Enter text: ").strip()
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                if not user_input:
                    print("⚠️  Please enter some text to analyze.")
                    continue
                
                # Analyze
                result = self.correct_misinformation(user_input)
                self.display_results(result)
                
                # Feedback loop
                while True:
                    fb = input("\n❓ Is this correct? (y/n/skip): ").strip().lower()
                    if fb in ('y', 'yes', 'n', 'no', 'skip', 's'):
                        break
                if fb in ('skip', 's', 'y', 'yes'):
                    continue
                
                # Ask for correct label
                while True:
                    correct_label = input("🏷️  Provide correct label (fake/real): ").strip().lower()
                    if correct_label in ('fake', 'real'):
                        break
                    print("⚠️  Please enter 'fake' or 'real'.")
                
                # Persist feedback
                self.append_feedback(user_input, correct_label)
                
                # Online update immediately
                X = self.online_vectorizer.transform([self.preprocess_text(user_input)])
                y = np.array([0 if correct_label == 'fake' else 1])
                if not self.online_fitted:
                    self.online_model.partial_fit(X, y, classes=self.online_classes)
                    self.online_fitted = True
                else:
                    self.online_model.partial_fit(X, y)
                self.save_online_components()
                print("✅ Updated online model from your feedback. Thanks!")
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def display_results(self, result: Dict):
        """Display analysis results in a user-friendly format"""
        print("\n" + "="*60)
        print("🔍 MISINFORMATION ANALYSIS RESULTS")
        print("="*60)
        
        # Detection results
        detection = result.get('detection', {})
        if 'error' in detection:
            print(f"❌ ERROR: {detection['error']}")
            return
        
        print(f"📊 DETECTION:")
        print(f"   Label: {detection['label'].upper()}")
        print(f"   Confidence: {detection['confidence']:.1%}")
        print(f"   Model: {detection['model_used']}")
        
        # Summary
        summary = result.get('summary', '')
        if summary:
            print(f"\n📋 SUMMARY:")
            print(f"   {summary}")
        
        # Corrections
        corrections = result.get('corrections', [])
        if corrections:
            print(f"\n✅ CORRECTIONS FOUND:")
            for i, correction in enumerate(corrections, 1):
                print(f"   {i}. {correction['topic'].replace('_', ' ').title()}")
                print(f"      Truth: {correction['correction']['truth']}")
                print(f"      Sources: {', '.join(correction['correction']['sources'])}")
                print(f"      Confidence: {correction['correction']['confidence']:.1%}")
        
        # Recommendations
        recommendations = result.get('recommendations', [])
        if recommendations:
            print(f"\n💡 RECOMMENDATIONS:")
            for i, rec in enumerate(recommendations, 1):
                print(f"   {i}. {rec}")
        
        print("="*60)

def main():
    """Main function"""
    print("🚀 Misinformation Correction System")
    
    # Initialize corrector
    corrector = MisinformationCorrector()
    
    # Run interactive mode
    corrector.interactive_mode()

if __name__ == "__main__":
    main() 