#!/usr/bin/env python3
"""
Arabic R-Sound Disorder Classification with GMM-UBM
==================================================

Uses Gaussian Mixture Model - Universal Background Model approach
instead of traditional MFCC statistical features.

Requirements:
pip install numpy pandas scikit-learn librosa matplotlib seaborn scipy

Author: Modified for GMM-UBM approach
"""

import os
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef
from sklearn.neural_network import MLPClassifier
from sklearn.mixture import GaussianMixture
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class GMMUBMArabicRSoundClassifier:
    def __init__(self, train_path, test_path):
        self.train_path = train_path
        self.test_path = test_path
        self.class_names = {
            1: 'Normal',
            2: 'Distortion', 
            3: 'Deletion',
            4: 'Substitution_gh',
            5: 'Substitution_l'
        }
        self.features = []
        self.labels = []
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # GMM-UBM specific parameters
        self.ubm_components = 32  # Universal Background Model components
        self.class_gmm_components = 16  # Class-specific GMM components
        self.ubm_model = None
        self.class_gmms = {}
        self.target_mfcc_dim = None  # Will be determined from data
        
    def explore_data_structure(self):
        """Quick data structure exploration"""
        print("="*60)
        print("GMM-UBM DATA STRUCTURE EXPLORATION")
        print("="*60)
        
        for class_id in [1, 2, 3, 4, 5]:
            class_path = os.path.join(self.train_path, str(class_id))
            if os.path.exists(class_path):
                mfcc_path = os.path.join(class_path, 'MFCC')
                if os.path.exists(mfcc_path):
                    cep_files = [f for f in os.listdir(mfcc_path) if f.endswith('.cep')]
                    print(f"Class {class_id} ({self.class_names[class_id]}): {len(cep_files)} .cep files")

    def load_mfcc_features(self, folder_path, class_id):
        """Load raw MFCC features for GMM training - INCLUSIVE approach"""
        mfcc_folder = os.path.join(folder_path, str(class_id), 'MFCC')
        all_features = []
        files_processed = 0
        files_skipped = 0
        
        if os.path.exists(mfcc_folder):
            feature_files = [f for f in os.listdir(mfcc_folder) if f.endswith('.cep')]
            
            for file_name in feature_files:
                file_path = os.path.join(mfcc_folder, file_name)
                try:
                    features = np.fromfile(file_path, dtype=np.float32)
                    
                    # More lenient: accept any file with at least 6 coefficients
                    if len(features) < 6:
                        files_skipped += 1
                        continue
                    
                    # Try to determine MFCC structure - more flexible
                    possible_dims = [12, 13, 39]
                    best_dim = None
                    
                    for dim in possible_dims:
                        if len(features) % dim == 0:
                            num_frames = len(features) // dim
                            # Much more lenient frame count requirements
                            if 3 <= num_frames <= 5000:  # Accept 3-5000 frames
                                best_dim = dim
                                break
                    
                    # If no perfect division, try to find best approximation
                    if best_dim is None:
                        # Find closest dimension
                        for dim in possible_dims:
                            if len(features) >= dim:
                                # Truncate to nearest multiple
                                truncated_length = (len(features) // dim) * dim
                                if truncated_length >= dim * 3:  # At least 3 frames
                                    features = features[:truncated_length]
                                    best_dim = dim
                                    break
                    
                    # Final fallback: force 12-dimensional
                    if best_dim is None and len(features) >= 12:
                        best_dim = 12
                        truncated_length = (len(features) // 12) * 12
                        features = features[:truncated_length]
                    
                    if best_dim is not None and len(features) >= best_dim:
                        # Reshape to (frames, features) - this is what GMM needs
                        reshaped = features.reshape(-1, best_dim)
                        
                        # Handle edge case: single frame
                        if reshaped.shape[0] == 1:
                            # Duplicate the frame to have at least 2 frames
                            reshaped = np.vstack([reshaped, reshaped])
                        
                        # Clean features
                        reshaped = np.nan_to_num(reshaped, nan=0.0, posinf=0.0, neginf=0.0)
                        
                        # More robust outlier removal
                        for i in range(reshaped.shape[1]):
                            col = reshaped[:, i]
                            if len(col) > 1:
                                q1, q3 = np.percentile(col, [25, 75])
                                iqr = q3 - q1
                                if iqr > 0:
                                    lower = q1 - 2.0 * iqr  # More lenient
                                    upper = q3 + 2.0 * iqr
                                    reshaped[:, i] = np.clip(col, lower, upper)
                        
                        all_features.append(reshaped)
                        files_processed += 1
                    else:
                        files_skipped += 1
                        
                except Exception as e:
                    files_skipped += 1
                    continue
            
            print(f"    Files processed: {files_processed}, skipped: {files_skipped}")
        
        return all_features

    def train_universal_background_model(self):
        """Train Universal Background Model (UBM) using all training data"""
        print("\nTraining Universal Background Model (UBM)...")
        
        # Collect all MFCC frames from all classes
        all_frames = []
        feature_dimensions = []
        total_files_processed = 0
        total_files_skipped = 0
        
        for class_id in [1, 2, 3, 4, 5]:
            print(f"  Loading class {class_id} data for UBM...")
            class_features = self.load_mfcc_features(self.train_path, class_id)
            
            for features in class_features:
                all_frames.append(features)
                feature_dimensions.append(features.shape[1])
                total_files_processed += 1
        
        print(f"  Total files processed for UBM: {total_files_processed}")
        
        # Check feature dimensions and standardize
        if all_frames:
            # Find the most common dimension
            unique_dims, counts = np.unique(feature_dimensions, return_counts=True)
            target_dim = unique_dims[np.argmax(counts)]
            
            print(f"  Feature dimensions found: {unique_dims}")
            print(f"  Dimension counts: {counts}")
            print(f"  Using target dimension: {target_dim}")
            print(f"  Files with target dim: {np.sum(np.array(feature_dimensions) == target_dim)}/{len(feature_dimensions)}")
            
            # Standardize all features to target dimension
            standardized_frames = []
            for features in all_frames:
                if features.shape[1] == target_dim:
                    standardized_frames.append(features)
                elif features.shape[1] < target_dim:
                    # Pad with zeros
                    padded = np.zeros((features.shape[0], target_dim))
                    padded[:, :features.shape[1]] = features
                    standardized_frames.append(padded)
                else:
                    # Truncate to target dimension
                    truncated = features[:, :target_dim]
                    standardized_frames.append(truncated)
            
            # Stack all feature matrices
            ubm_data = np.vstack(standardized_frames)
            print(f"  UBM training data shape: {ubm_data.shape}")
            print(f"  Data utilization: {total_files_processed}/1100 files processed")
            
            # Store target dimension for later use
            self.target_mfcc_dim = target_dim
            
            # Train UBM with Gaussian Mixture Model
            print(f"  Training UBM with {self.ubm_components} components...")
            self.ubm_model = GaussianMixture(
                n_components=self.ubm_components,
                covariance_type='diag',  # Diagonal covariance for efficiency
                max_iter=100,
                random_state=42,
                init_params='kmeans'
            )
            
            self.ubm_model.fit(ubm_data)
            
            # Calculate UBM statistics
            ubm_score = self.ubm_model.score(ubm_data)
            print(f"  UBM log-likelihood: {ubm_score:.2f}")
            print(f"  UBM converged: {self.ubm_model.converged_}")
            
            if total_files_processed < 800:  # Warning if too much data lost
                print(f"    WARNING: Only {total_files_processed}/1100 files processed!")
                print(f"  Consider reviewing data loading criteria for better coverage.")
            
        else:
            raise ValueError("No features found for UBM training")

    def train_class_specific_gmms(self):
        """Train class-specific GMMs adapted from UBM"""
        print("\nTraining class-specific GMMs...")
        
        for class_id in [1, 2, 3, 4, 5]:
            print(f"  Training GMM for class {class_id} ({self.class_names[class_id]})...")
            
            # Load class-specific data
            class_features = self.load_mfcc_features(self.train_path, class_id)
            
            if class_features:
                # Standardize features to target dimension
                standardized_features = []
                for features in class_features:
                    if features.shape[1] == self.target_mfcc_dim:
                        standardized_features.append(features)
                    elif features.shape[1] < self.target_mfcc_dim:
                        # Pad with zeros
                        padded = np.zeros((features.shape[0], self.target_mfcc_dim))
                        padded[:, :features.shape[1]] = features
                        standardized_features.append(padded)
                    else:
                        # Truncate to target dimension
                        truncated = features[:, :self.target_mfcc_dim]
                        standardized_features.append(truncated)
                
                # Concatenate all frames for this class
                class_data = np.vstack(standardized_features)
                print(f"    Class data shape: {class_data.shape}")
                
                # Train class-specific GMM
                # In practice, this would be MAP adaptation of UBM, but for simplicity
                # we train a new GMM with fewer components
                class_gmm = GaussianMixture(
                    n_components=self.class_gmm_components,
                    covariance_type='diag',
                    max_iter=100,
                    random_state=42,
                    init_params='kmeans'
                )
                
                class_gmm.fit(class_data)
                
                self.class_gmms[class_id] = class_gmm
                
                # Calculate class GMM statistics
                class_score = class_gmm.score(class_data)
                print(f"    Class GMM log-likelihood: {class_score:.2f}")
                print(f"    Class GMM converged: {class_gmm.converged_}")
            else:
                print(f"    WARNING: No data for class {class_id}")

    def extract_gmm_ubm_features(self):
        """Extract GMM-UBM features for classification"""
        print("\nExtracting GMM-UBM features...")
        
        all_features = []
        all_labels = []
        
        for class_id in [1, 2, 3, 4, 5]:
            print(f"  Processing class {class_id} ({self.class_names[class_id]})...")
            
            class_mfcc_list = self.load_mfcc_features(self.train_path, class_id)
            class_features = []
            
            for mfcc_features in class_mfcc_list:
                # Standardize features to target dimension
                if mfcc_features.shape[1] == self.target_mfcc_dim:
                    standardized_mfcc = mfcc_features
                elif mfcc_features.shape[1] < self.target_mfcc_dim:
                    # Pad with zeros
                    standardized_mfcc = np.zeros((mfcc_features.shape[0], self.target_mfcc_dim))
                    standardized_mfcc[:, :mfcc_features.shape[1]] = mfcc_features
                else:
                    # Truncate to target dimension
                    standardized_mfcc = mfcc_features[:, :self.target_mfcc_dim]
                
                # Extract GMM-UBM features for this utterance
                utterance_features = self.compute_gmm_ubm_features(standardized_mfcc)
                class_features.append(utterance_features)
            
            if class_features:
                all_features.extend(class_features)
                all_labels.extend([class_id] * len(class_features))
                print(f"    Extracted features for {len(class_features)} samples")
                print(f"    Feature vector length: {len(class_features[0])}")
        
        self.features = np.array(all_features)
        self.labels = np.array(all_labels)
        
        print(f"\nGMM-UBM feature extraction completed:")
        print(f"  Total samples: {len(self.features)}")
        print(f"  Feature dimension: {self.features.shape[1]}")
        print(f"  Target MFCC dimension: {self.target_mfcc_dim}")
        
        unique, counts = np.unique(self.labels, return_counts=True)
        for class_id, count in zip(unique, counts):
            print(f"    {self.class_names[class_id]}: {count} samples")

    def compute_gmm_ubm_features(self, mfcc_features):
        """Compute GMM-UBM features for a single utterance"""
        features = []
        
        # 1. UBM log-likelihood
        ubm_loglik = self.ubm_model.score_samples(mfcc_features)
        features.extend([
            np.mean(ubm_loglik),
            np.std(ubm_loglik),
            np.min(ubm_loglik),
            np.max(ubm_loglik)
        ])
        
        # 2. UBM posterior probabilities statistics
        ubm_posteriors = self.ubm_model.predict_proba(mfcc_features)
        
        # Statistics of posterior probabilities
        features.extend([
            np.mean(ubm_posteriors),
            np.std(ubm_posteriors),
            np.max(ubm_posteriors, axis=1).mean(),  # Mean of max posteriors
            np.std(np.max(ubm_posteriors, axis=1))   # Std of max posteriors
        ])
        
        # Entropy of posterior distributions
        posterior_entropy = -np.sum(ubm_posteriors * np.log(ubm_posteriors + 1e-10), axis=1)
        features.extend([
            np.mean(posterior_entropy),
            np.std(posterior_entropy)
        ])
        
        # 3. Class-specific GMM log-likelihood ratios
        for class_id in sorted(self.class_gmms.keys()):
            class_loglik = self.class_gmms[class_id].score_samples(mfcc_features)
            
            # Log-likelihood ratio vs UBM
            llr = class_loglik - ubm_loglik
            features.extend([
                np.mean(llr),
                np.std(llr),
                np.max(llr),
                np.min(llr)
            ])
        
        # 4. Super-vector approach: mean supervector
        # Compute frame-level posterior probabilities and weighted means
        for class_id in sorted(self.class_gmms.keys()):
            class_posteriors = self.class_gmms[class_id].predict_proba(mfcc_features)
            
            # Weighted mean of MFCC features using posteriors
            weighted_mean = np.average(mfcc_features, axis=0, weights=np.sum(class_posteriors, axis=1))
            features.extend(weighted_mean)
        
        return np.array(features)

    def prepare_gmm_ubm_dataset(self):
        """Prepare complete GMM-UBM dataset"""
        print("Preparing GMM-UBM dataset...")
        
        # Step 1: Train Universal Background Model
        self.train_universal_background_model()
        
        # Step 2: Train class-specific GMMs
        self.train_class_specific_gmms()
        
        # Step 3: Extract GMM-UBM features
        self.extract_gmm_ubm_features()
        
        # Step 4: Feature normalization
        print("\nNormalizing features...")
        self.features = self.scaler.fit_transform(self.features)
        
        print(f"Final GMM-UBM dataset:")
        print(f"  Feature range: [{np.min(self.features):.3f}, {np.max(self.features):.3f}]")
        print(f"  Feature std: {np.std(self.features):.3f}")

    def train_models(self):
        """Train classification models on GMM-UBM features"""
        print("\nTraining models on GMM-UBM features...")
        
        y_encoded = self.label_encoder.fit_transform(self.labels)
        
        # Define models
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42),
            'SVM': SVC(kernel='rbf', C=10.0, gamma='scale', probability=True, random_state=42),
            'Neural Network': MLPClassifier(hidden_layer_sizes=(100, 50), alpha=0.001, random_state=42, max_iter=1500),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=6, random_state=42)
        }
        
        # Add ensemble
        ensemble = VotingClassifier(
            estimators=[(name.lower().replace(' ', '_'), model) for name, model in models.items()],
            voting='soft'
        )
        models['Ensemble'] = ensemble
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Cross-validation scores
            cv_scores = cross_val_score(model, self.features, y_encoded, cv=cv, scoring='accuracy')
            
            # Train/validation split
            X_train, X_val, y_train, y_val = train_test_split(
                self.features, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
            )
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            
            # Calculate metrics
            accuracy = accuracy_score(y_val, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_val, y_pred, average='weighted', zero_division=0)
            kappa = cohen_kappa_score(y_val, y_pred)
            mcc = matthews_corrcoef(y_val, y_pred)
            
            # Per-class metrics
            precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
                y_val, y_pred, average=None, zero_division=0
            )
            
            results[name] = {
                'model': model,
                'cv_scores': cv_scores,
                'cv_mean': np.mean(cv_scores),
                'cv_std': np.std(cv_scores),
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'kappa': kappa,
                'mcc': mcc,
                'precision_per_class': precision_per_class,
                'recall_per_class': recall_per_class,
                'f1_per_class': f1_per_class,
                'predictions': y_pred,
                'true_labels': y_val
            }
            
            print(f"  Cross-validation: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
            print(f"  Validation accuracy: {accuracy:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            print(f"  Cohen's Kappa: {kappa:.4f}")
        
        return results

    def generate_performance_analysis(self, results):
        """Generate performance analysis for GMM-UBM approach"""
        print("\n" + "="*60)
        print("GMM-UBM PERFORMANCE ANALYSIS")
        print("="*60)
        
        best_model_name = max(results.keys(), key=lambda x: results[x]['cv_mean'])
        best_result = results[best_model_name]
        
        print(f"\n BEST MODEL: {best_model_name}")
        print(f"Cross-validation accuracy: {best_result['cv_mean']:.4f} ± {best_result['cv_std']:.4f}")
        print(f"Validation accuracy: {best_result['accuracy']:.4f}")
        print(f"F1-Score: {best_result['f1_score']:.4f}")
        print(f"Cohen's Kappa: {best_result['kappa']:.4f}")
        
        print(f"\n MODEL COMPARISON:")
        print(f"{'Model':<18} {'CV Accuracy':<12} {'Val Accuracy':<12} {'F1-Score':<10}")
        print("-" * 60)
        
        for name, result in results.items():
            print(f"{name:<18} {result['cv_mean']:<12.4f} {result['accuracy']:<12.4f} {result['f1_score']:<10.4f}")
        
        # Per-class analysis
        print(f"\n PER-CLASS PERFORMANCE (Best Model):")
        print(f"{'Class':<15} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
        print("-" * 50)
        
        class_names = [self.class_names[i] for i in sorted(self.class_names.keys())]
        for i, class_name in enumerate(class_names):
            precision = best_result['precision_per_class'][i]
            recall = best_result['recall_per_class'][i]
            f1 = best_result['f1_per_class'][i]
            print(f"{class_name:<15} {precision:<10.3f} {recall:<10.3f} {f1:<10.3f}")
        
        # GMM-UBM specific information
        print(f"\n GMM-UBM CONFIGURATION:")
        print(f"UBM components: {self.ubm_components}")
        print(f"Class GMM components: {self.class_gmm_components}")
        print(f"Feature dimension: {self.features.shape[1]}")
        print(f"Total samples: {len(self.features)}")
        
        return results

    def create_gmm_ubm_visualization(self, results):
        """Create visualization dashboard for GMM-UBM results"""
        print("\nGenerating GMM-UBM visualization dashboard...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Model performance comparison
        ax = axes[0, 0]
        models = list(results.keys())
        cv_means = [results[model]['cv_mean'] for model in models]
        cv_stds = [results[model]['cv_std'] for model in models]
        
        bars = ax.bar(range(len(models)), cv_means, yerr=cv_stds, capsize=5,
                     color=['skyblue', 'lightcoral', 'lightgreen', 'gold', 'plum'])
        ax.set_title('GMM-UBM Cross-Validation Performance', fontweight='bold')
        ax.set_ylabel('Accuracy')
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m.split()[0] for m in models], rotation=45)
        ax.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, mean, std in zip(bars, cv_means, cv_stds):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.01,
                   f'{mean:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 2. Confusion matrix for best model
        best_model_name = max(results.keys(), key=lambda x: results[x]['cv_mean'])
        best_result = results[best_model_name]
        
        ax = axes[0, 1]
        y_true = self.label_encoder.inverse_transform(best_result['true_labels'])
        y_pred = self.label_encoder.inverse_transform(best_result['predictions'])
        cm = confusion_matrix(y_true, y_pred)
        
        class_names = [self.class_names[i] for i in sorted(self.class_names.keys())]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=[name[:6] for name in class_names],
                   yticklabels=[name[:6] for name in class_names], ax=ax)
        ax.set_title(f'Confusion Matrix - {best_model_name}', fontweight='bold')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        
        # 3. Per-class F1 scores
        ax = axes[0, 2]
        f1_scores = best_result['f1_per_class']
        bars = ax.bar(range(len(class_names)), f1_scores,
                     color=['lightblue', 'lightcoral', 'lightgreen', 'gold', 'plum'])
        ax.set_title('Per-Class F1 Scores (GMM-UBM)', fontweight='bold')
        ax.set_ylabel('F1 Score')
        ax.set_xticks(range(len(class_names)))
        ax.set_xticklabels([name[:6] for name in class_names], rotation=45)
        ax.grid(True, alpha=0.3)
        
        for bar, score in zip(bars, f1_scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{score:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 4. GMM component comparison
        ax = axes[1, 0]
        component_info = [
            ('UBM', self.ubm_components),
            ('Class GMMs', self.class_gmm_components)
        ]
        names, counts = zip(*component_info)
        ax.bar(names, counts, color=['orange', 'green'])
        ax.set_title('GMM Components Configuration', fontweight='bold')
        ax.set_ylabel('Number of Components')
        for i, count in enumerate(counts):
            ax.text(i, count + 1, str(count), ha='center', fontweight='bold')
        
        # 5. Performance metrics comparison
        ax = axes[1, 1]
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        x = np.arange(len(models))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            values = [results[model][metric] for model in models]
            ax.bar(x + i*width, values, width, label=metric.replace('_', ' ').title())
        
        ax.set_title('GMM-UBM Validation Metrics', fontweight='bold')
        ax.set_ylabel('Score')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels([m.split()[0] for m in models], rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 6. Class distribution
        ax = axes[1, 2]
        unique, counts = np.unique(self.labels, return_counts=True)
        class_names_dist = [self.class_names[class_id] for class_id in unique]
        
        wedges, texts, autotexts = ax.pie(counts, labels=[name[:6] for name in class_names_dist],
                                         autopct='%1.1f%%', startangle=90)
        ax.set_title('Class Distribution', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        return fig

def main():
    """Main execution function for GMM-UBM approach"""
    train_path = "Train"
    test_path = "Test"
    
    print("="*80)
    print(" ARABIC R-SOUND CLASSIFICATION WITH GMM-UBM")
    print("="*80)
    
    try:
        classifier = GMMUBMArabicRSoundClassifier(train_path, test_path)
        
        # Step 1: Data exploration
        print("\n Step 1: Data exploration...")
        classifier.explore_data_structure()
        
        # Step 2: GMM-UBM dataset preparation
        print("\n Step 2: GMM-UBM dataset preparation...")
        classifier.prepare_gmm_ubm_dataset()
        
        # Step 3: Train classification models
        print("\n Step 3: Training classification models...")
        results = classifier.train_models()
        
        if not results:
            print("❌ No models trained successfully.")
            return None, None
        
        # Step 4: Performance analysis
        print("\n Step 4: Performance analysis...")
        final_results = classifier.generate_performance_analysis(results)
        
        # Step 5: Create visualizations
        print("\n Step 5: Creating visualizations...")
        try:
            fig = classifier.create_gmm_ubm_visualization(results)
        except Exception as e:
            print(f"Visualization error: {str(e)}")
        
        # Final summary
        best_model_name = max(results.keys(), key=lambda x: results[x]['cv_mean'])
        best_result = results[best_model_name]
        
        print("\n" + "="*80)
        print(" GMM-UBM RESULTS")
        print("="*80)
        print(f" Best Model: {best_model_name}")
        print(f" Cross-validation: {best_result['cv_mean']:.4f} ± {best_result['cv_std']:.4f}")
        print(f" Validation accuracy: {best_result['accuracy']:.4f}")
        print(f" F1-Score: {best_result['f1_score']:.4f}")
        print(f" UBM components: {classifier.ubm_components}")
        print(f" Class GMM components: {classifier.class_gmm_components}")
        print(f" Features used: {classifier.features.shape[1]}")
        print(f" Total samples: {len(classifier.features)}")
        
        print(f"\n GMM-UBM approach ready for comparison!")
        
        return classifier, results
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == "__main__":
    classifier, results = main()
    
    # Additional analysis if successful
    if classifier is not None and results is not None:
        print("\n" + "="*60)
        print(" GMM-UBM vs MFCC COMPARISON")
        print("="*60)
        
        best_model = max(results.keys(), key=lambda x: results[x]['cv_mean'])
        best_acc = results[best_model]['cv_mean']
        
        print(f"\n GMM-UBM Highlights:")
        print(f"- Universal Background Model with {classifier.ubm_components} components")
        print(f"- Class-specific GMMs with {classifier.class_gmm_components} components each")
        print(f"- Log-likelihood ratios and posterior probabilities as features")
        print(f"- Super-vector approach for robust feature extraction")
        print(f"- {best_acc:.1%} accuracy with {len(classifier.features)} samples")
        
        print(f"\n Technical Advantages of GMM-UBM:")
        print(f"1. Models speech variability using probabilistic framework")
        print(f"2. Captures speaker-independent acoustic patterns")
        print(f"3. Robust to noise and channel variations")
        print(f"4. Widely used in speech recognition and speaker verification")
        print(f"5. Theoretically sound approach for speech disorder detection")
        
        print(f"\n Results Summary:")
        print(f"- Best accuracy: {best_acc:.3f}")
        print(f"- Feature dimension: {classifier.features.shape[1]}")
        print(f"- Improvement potential over MFCC statistical features")
        
        print(f"\n Next Steps:")
        print(f"1. Compare directly with MFCC statistical approach")
        print(f"2. Tune UBM and class GMM component numbers")
        print(f"3. Try MAP adaptation instead of independent training")
        print(f"4. Consider i-vector or x-vector extensions")
        
        print(f"\n✅ GMM-UBM system ready for evaluation!")