import os
import numpy as np
import librosa
from sklearn.mixture import GaussianMixture
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from scipy.linalg import eigh
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
from sklearn.datasets import make_classification

# Disable warnings
warnings.filterwarnings('ignore')

class IVectorSystem:
    def __init__(self, ubm, n_ivector_dim=100, lda_dim=None):
        self.ubm = ubm
        self.n_ivector_dim = n_ivector_dim
        self.lda_dim = lda_dim
        self.T = None
        self.lda = None
        self.class_means = {}
        self.classes = None

    def compute_sufficient_statistics(self, X):
        posteriors = self.ubm.predict_proba(X)
        N = np.sum(posteriors, axis=0)
        F = np.zeros((self.ubm.n_components, X.shape[1]))
        
        for c in range(self.ubm.n_components):
            F[c] = np.sum(posteriors[:, c:c+1] * X, axis=0)
            
        return N, F

    def train_total_variability_matrix(self, X_list, y, n_iter=5):
        n_components = self.ubm.n_components
        n_features = self.ubm.means_.shape[1]
        dim = n_components * n_features
        
        self.T = np.random.randn(dim, self.n_ivector_dim) * 0.001
        identity = np.eye(self.n_ivector_dim)
        
        for iteration in range(n_iter):
            print(f"Iteration {iteration + 1}/{n_iter}")
            
            A = np.zeros((self.n_ivector_dim, self.n_ivector_dim))
            B = np.zeros((dim, self.n_ivector_dim))
            
            for X in X_list:
                N, F = self.compute_sufficient_statistics(X)
                F_super = F.reshape(-1, 1)
                N_super = np.diag(np.repeat(N, n_features))
                
                try:
                    L = identity + self.T.T @ N_super @ self.T
                    L_inv = np.linalg.inv(L)
                    Ex = L_inv @ self.T.T @ F_super
                    Exx = L_inv + Ex @ Ex.T
                    
                    A += Exx
                    B += F_super @ Ex.T
                except np.linalg.LinAlgError:
                    continue
            
            try:
                self.T = B @ np.linalg.inv(A)
            except np.linalg.LinAlgError:
                print("Matrix inversion failed, keeping previous T")
                continue

    def extract_ivectors(self, X_list):
        n_components = self.ubm.n_components
        n_features = self.ubm.means_.shape[1]
        identity = np.eye(self.n_ivector_dim)
        
        ivectors = []
        
        for X in X_list:
            try:
                N, F = self.compute_sufficient_statistics(X)
                F_super = F.reshape(-1, 1)
                N_super = np.diag(np.repeat(N, n_features))
                
                L = identity + self.T.T @ N_super @ self.T
                L_inv = np.linalg.inv(L)
                ivector = L_inv @ self.T.T @ F_super
                
                ivectors.append(ivector.flatten())
            except:
                continue
                
        return np.array(ivectors)

    def train_lda(self, ivectors, y):
        if len(ivectors) == 0:
            raise ValueError("No I-vectors available for LDA training")
            
        n_classes = len(np.unique(y))
        max_lda_dim = min(ivectors.shape[1], n_classes - 1)
        
        if max_lda_dim <= 0:
            raise ValueError("Not enough classes for LDA")
        
        self.lda_dim = min(max_lda_dim, 50) if self.lda_dim is None else min(self.lda_dim, max_lda_dim)
        print(f"Using LDA dimension: {self.lda_dim}")
        
        self.lda = LinearDiscriminantAnalysis(n_components=self.lda_dim)
        lda_ivectors = self.lda.fit_transform(ivectors, y)
        
        self.classes = np.unique(y)
        for cls in self.classes:
            self.class_means[cls] = np.mean(lda_ivectors[y == cls], axis=0)

    def classify(self, ivectors):
        if len(ivectors) == 0:
            return np.array([])
            
        try:
            lda_ivectors = self.lda.transform(ivectors)
        except:
            return np.array([self.classes[0]] * len(ivectors))
            
        preds = []
        for ivector in lda_ivectors:
            try:
                distances = {cls: np.linalg.norm(ivector - mean) 
                            for cls, mean in self.class_means.items()}
                preds.append(min(distances, key=distances.get))
            except:
                preds.append(self.classes[0])
                
        return np.array(preds)

def prepare_utterances(X, y):
    X_list = []
    y_list = []
    
    for i in range(len(X)):
        X_list.append(np.array([X[i]]))
        y_list.append(f"utt_{i}_{y[i]}")
    
    return X_list, np.array(y_list)

def evaluate_ivector_system(X_train, y_train, X_test, y_test):
    print("\n=== I-Vector System Configuration ===")
    print("UBM Components: 16")
    print("I-vector Dimension: 100")
    
    print("\nPreparing utterance data...")
    X_train_list, y_train_list = prepare_utterances(X_train, y_train)
    X_test_list, y_test_list = prepare_utterances(X_test, y_test)
    
    print("\nTraining UBM...")
    ubm = GaussianMixture(
        n_components=16,
        covariance_type='diag',
        max_iter=100,
        n_init=1,
        random_state=42
    )
    ubm.fit(np.vstack(X_train_list))
    
    print("\nTraining I-Vector system...")
    ivector_system = IVectorSystem(ubm, n_ivector_dim=100)
    
    print("\nTraining total variability matrix (5 iterations)...")
    ivector_system.train_total_variability_matrix(X_train_list, y_train_list, n_iter=5)
    
    print("\nExtracting training I-vectors...")
    train_ivectors = ivector_system.extract_ivectors(X_train_list)
    
    print("\nTraining LDA...")
    ivector_system.train_lda(train_ivectors, y_train)
    
    print("\nExtracting test I-vectors...")
    test_ivectors = ivector_system.extract_ivectors(X_test_list)
    
    print("\nClassifying test data...")
    preds = ivector_system.classify(test_ivectors)
    
    print("\n=== Evaluation Results ===")
    print(f"Accuracy: {accuracy_score(y_test, preds)*100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, preds))
    
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, preds, labels=ivector_system.classes)
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=ivector_system.classes, yticklabels=ivector_system.classes)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

# Main execution with corrected dummy data generation
if __name__ == "__main__":
    # Generate proper dummy data with 4 classes
    X, y = make_classification(
        n_samples=1000,
        n_features=39,
        n_informative=10,  # Increased from default 2
        n_classes=4,
        n_clusters_per_class=1,  # Reduced from default 2
        random_state=42
    )
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # Normalize
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Evaluate
    evaluate_ivector_system(X_train, y_train, X_test, y_test)