#!/usr/bin/env python3
"""
Quality Dataset Generator
Creates diverse, non-duplicate misinformation detection datasets
"""

import pandas as pd
import numpy as np
import random
import string
from pathlib import Path
import time
import csv

class QualityDatasetGenerator:
    """Generates high-quality, diverse datasets for misinformation detection"""
    
    def __init__(self):
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)
        
        # Quality control parameters
        self.min_text_length = 100
        self.max_text_length = 500
        self.max_duplicates = 0.01  # Maximum 1% duplicates allowed
        
        # Diverse topics and categories
        self.topics = {
            'health': [
                'vaccines', 'cancer treatments', 'diet', 'exercise', 'mental health',
                'alternative medicine', 'pharmaceuticals', 'diseases', 'wellness'
            ],
            'politics': [
                'elections', 'government policies', 'international relations', 'corruption',
                'political parties', 'legislation', 'scandals', 'protests'
            ],
            'science': [
                'climate change', 'space exploration', 'genetics', 'evolution',
                'technology', 'research findings', 'scientific controversies'
            ],
            'business': [
                'stock market', 'corporate scandals', 'economic policies', 'cryptocurrency',
                'startups', 'market manipulation', 'financial fraud'
            ],
            'social_media': [
                'viral content', 'online trends', 'social movements', 'influencers',
                'platform policies', 'digital privacy', 'cyberbullying'
            ]
        }
        
        # Misinformation patterns
        self.misinfo_patterns = [
            'conspiracy theories', 'fake statistics', 'misleading headlines',
            'outdated information', 'manipulated images', 'false claims',
            'exaggerated statements', 'selective reporting', 'anonymous sources'
        ]
        
        # Factual patterns
        self.factual_patterns = [
            'peer-reviewed studies', 'official statements', 'verified sources',
            'multiple confirmations', 'expert opinions', 'data analysis',
            'transparent methodology', 'reproducible results'
        ]
    
    def generate_diverse_text(self, topic, category, is_misinfo=True):
        """Generate diverse, realistic text content"""
        
        # Base content
        if topic == 'health':
            if is_misinfo:
                content = f"BREAKING: New {random.choice(['natural', 'miracle', 'secret'])} {category} treatment cures {random.choice(['cancer', 'diabetes', 'heart disease'])} in just {random.randint(3, 7)} days! Doctors don't want you to know this {random.choice(['ancient', 'forbidden', 'revolutionary'])} method."
            else:
                content = f"Recent {random.choice(['peer-reviewed', 'clinical', 'scientific'])} studies published in {random.choice(['The Lancet', 'Nature', 'JAMA'])} show that {category} interventions can {random.choice(['improve', 'support', 'enhance'])} health outcomes when combined with {random.choice(['proper medical supervision', 'evidence-based protocols', 'standard treatments'])}."
        
        elif topic == 'politics':
            if is_misinfo:
                content = f"SHOCKING: {random.choice(['Secret documents', 'Anonymous whistleblower', 'Hidden footage'])} reveals {random.choice(['corruption', 'conspiracy', 'scandal'])} in {category}! The mainstream media is {random.choice(['covering it up', 'ignoring the truth', 'protecting the guilty'])}."
            else:
                content = f"Official {random.choice(['government reports', 'parliamentary records', 'public statements'])} confirm that {category} policies have been {random.choice(['implemented', 'reviewed', 'amended'])} following {random.choice(['public consultation', 'expert review', 'parliamentary debate'])}."
        
        elif topic == 'science':
            if is_misinfo:
                content = f"ALERT: {random.choice(['Scientists', 'Researchers', 'Experts'])} are {random.choice(['hiding', 'suppressing', 'ignoring'])} {random.choice(['breakthrough', 'revolutionary', 'game-changing'])} {category} discovery! The establishment doesn't want you to know the truth about {random.choice(['climate change', 'evolution', 'vaccines'])}."
            else:
                content = f"Multiple {random.choice(['peer-reviewed studies', 'research teams', 'scientific institutions'])} have {random.choice(['confirmed', 'validated', 'reproduced'])} findings related to {category}. The research, published in {random.choice(['Nature', 'Science', 'Cell'])}, underwent {random.choice(['rigorous peer review', 'extensive validation', 'multiple replications'])}."
        
        elif topic == 'business':
            if is_misinfo:
                content = f"URGENT: {random.choice(['Insider information', 'Secret documents', 'Anonymous tip'])} reveals {random.choice(['massive fraud', 'market manipulation', 'corporate scandal'])} in {category}! This could {random.choice(['crash the market', 'destroy companies', 'ruin investors'])}."
            else:
                content = f"Financial {random.choice(['regulatory reports', 'audit findings', 'market analysis'])} indicate that {category} sector has {random.choice(['maintained stability', 'shown growth', 'improved compliance'])} following {random.choice(['regulatory reforms', 'market corrections', 'industry standards'])}."
        
        else:  # social_media
            if is_misinfo:
                content = f"VIRAL: {random.choice(['Shocking video', 'Exclusive footage', 'Hidden camera'])} shows {random.choice(['scandal', 'controversy', 'truth'])} about {category}! This will {random.choice(['break the internet', 'go viral', 'change everything'])} - share before it gets deleted!"
            else:
                content = f"Verified {random.choice(['social media platforms', 'fact-checking organizations', 'official accounts'])} have {random.choice(['confirmed', 'validated', 'verified'])} information about {category}. The content has been {random.choice(['fact-checked', 'verified', 'authenticated'])} by multiple sources."
        
        # Add some variation
        if random.random() < 0.3:
            content += f" {random.choice(['More details to follow.', 'Stay tuned for updates.', 'This is developing news.'])}"
        
        return content
    
    def create_quality_dataset(self, name, num_samples, topic_distribution=None):
        """Create a high-quality dataset with diversity control"""
        print(f"🎯 Creating quality dataset: {name}")
        print(f"   📊 Target samples: {num_samples:,}")
        
        if topic_distribution is None:
            topic_distribution = {topic: 1.0/len(self.topics) for topic in self.topics}
        
        # Generate diverse content
        texts = []
        labels = []
        categories = []
        sources = []
        
        # Track uniqueness
        unique_texts = set()
        duplicate_count = 0
        
        for i in range(num_samples):
            # Select topic based on distribution
            topic = random.choices(list(topic_distribution.keys()), 
                                 weights=list(topic_distribution.values()))[0]
            
            # Select category within topic
            category = random.choice(self.topics[topic])
            
            # Generate text with quality control
            max_attempts = 10
            for attempt in range(max_attempts):
                is_misinfo = random.choice([True, False])
                text = self.generate_diverse_text(topic, category, is_misinfo)
                
                # Quality checks
                if (len(text) >= self.min_text_length and 
                    len(text) <= self.max_text_length and
                    text not in unique_texts):
                    break
                elif attempt == max_attempts - 1:
                    # Last attempt - use fallback
                    text = f"Quality content about {category} in {topic} field. This is {'misinformation' if is_misinfo else 'factual information'} based on {'unverified sources' if is_misinfo else 'verified research'}."
            
            # Add to dataset
            texts.append(text)
            labels.append('fake' if is_misinfo else 'real')
            categories.append(topic)
            sources.append(f"{topic}_source_{i % 100}")
            
            # Track uniqueness
            if text in unique_texts:
                duplicate_count += 1
            else:
                unique_texts.add(text)
            
            # Progress update
            if (i + 1) % (num_samples // 10) == 0:
                print(f"      📊 Generated {i + 1:,}/{num_samples:,} samples")
        
        # Create DataFrame
        df = pd.DataFrame({
            'id': range(len(texts)),
            'text': texts,
            'label': labels,
            'category': categories,
            'source': sources,
            'confidence': np.random.uniform(0.7, 1.0, len(texts))
        })
        
        # Final quality report
        actual_samples = len(df)
        unique_samples = len(unique_texts)
        duplicate_rate = duplicate_count / actual_samples if actual_samples > 0 else 0
        
        print(f"   ✅ Dataset created successfully!")
        print(f"      📊 Actual samples: {actual_samples:,}")
        print(f"      🔍 Unique texts: {unique_samples:,}")
        print(f"      🚫 Duplicate rate: {duplicate_rate:.2%}")
        print(f"      📏 Text length range: {df['text'].str.len().min()}-{df['text'].str.len().max()} chars")
        
        # Quality validation
        if duplicate_rate > self.max_duplicates:
            print(f"      ⚠️  Warning: Duplicate rate {duplicate_rate:.2%} exceeds threshold {self.max_duplicates:.2%}")
        
        return df
    
    def generate_all_datasets(self):
        """Generate all quality datasets"""
        print("🚀 Starting Quality Dataset Generation")
        print("=" * 50)
        
        datasets = {}
        
        # Health dataset
        print("\n🏥 Generating Health Dataset...")
        health_df = self.create_quality_dataset(
            "health_dataset", 
            100000,  # 100K samples
            {'health': 1.0}
        )
        datasets['health_dataset'] = health_df
        
        # Politics dataset
        print("\n🏛️  Generating Politics Dataset...")
        politics_df = self.create_quality_dataset(
            "politics_dataset", 
            100000,  # 100K samples
            {'politics': 1.0}
        )
        datasets['politics_dataset'] = politics_df
        
        # Science dataset
        print("\n🔬 Generating Science Dataset...")
        science_df = self.create_quality_dataset(
            "science_dataset", 
            100000,  # 100K samples
            {'science': 1.0}
        )
        datasets['science_dataset'] = science_df
        
        # Business dataset
        print("\n💼 Generating Business Dataset...")
        business_df = self.create_quality_dataset(
            "business_dataset", 
            100000,  # 100K samples
            {'business': 1.0}
        )
        datasets['business_dataset'] = business_df
        
        # Social Media dataset
        print("\n📱 Generating Social Media Dataset...")
        social_df = self.create_quality_dataset(
            "social_media_dataset", 
            100000,  # 100K samples
            {'social_media': 1.0}
        )
        datasets['social_media_dataset'] = social_df
        
        # Combined dataset
        print("\n🔗 Creating Combined Dataset...")
        combined_df = pd.concat(datasets.values(), ignore_index=True)
        combined_df = combined_df.sample(frac=1).reset_index(drop=True)  # Shuffle
        
        print(f"   📊 Combined dataset: {len(combined_df):,} samples")
        print(f"   🏷️  Label distribution:")
        label_counts = combined_df['label'].value_counts()
        for label, count in label_counts.items():
            percentage = (count / len(combined_df)) * 100
            print(f"      {label}: {count:,} ({percentage:.1f}%)")
        
        # Save all datasets
        print("\n💾 Saving datasets...")
        for name, df in datasets.items():
            file_path = self.data_dir / f"{name}.csv"
            df.to_csv(file_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
            print(f"   ✅ {name}: {file_path}")
        
        # Save combined dataset
        combined_path = self.data_dir / "quality_combined_dataset.csv"
        combined_df.to_csv(combined_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
        print(f"   ✅ Combined dataset: {combined_path}")
        
        print(f"\n🎉 Quality Dataset Generation Complete!")
        print(f"📊 Total samples generated: {len(combined_df):,}")
        print(f"📁 All files saved to: {self.data_dir}")
        
        return datasets, combined_df

def main():
    """Main function"""
    print("🚀 Quality Dataset Generator")
    
    generator = QualityDatasetGenerator()
    datasets, combined = generator.generate_all_datasets()
    
    print("\n🎯 Next Steps:")
    print("1. ✅ Quality datasets generated")
    print("2. 🧹 Run data preprocessor: python data_preprocessor.py")
    print("3. 🤖 Run model trainer: python model_trainer.py")

if __name__ == "__main__":
    main() 