"""
Advanced K-Means Clustering Implementation
==========================================

This module demonstrates advanced usage of K-means clustering with:
- Multiple datasets and real-world examples
- Comprehensive evaluation metrics
- Advanced visualization techniques
- Optimal k selection methods
- Different K-means variants
- Preprocessing and feature engineering
- Cluster analysis and interpretation

Author: AI Assistant
Date: 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score, normalized_mutual_info_score
)
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.model_selection import ParameterGrid
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
try:
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
except OSError:
    plt.style.use('default')

class AdvancedKMeans:
    """
    Advanced K-Means clustering implementation with comprehensive analysis tools.
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.evaluation_metrics = {}
        self.optimal_k = None
        
    def generate_datasets(self):
        """Generate various synthetic datasets for demonstration."""
        datasets = {}
        
        # 1. Well-separated blobs
        X_blobs, y_blobs = make_blobs(
            n_samples=300, centers=4, cluster_std=1.5, 
            random_state=self.random_state
        )
        datasets['blobs'] = (X_blobs, y_blobs, 'Well-separated Blobs')
        
        # 2. Overlapping clusters
        X_overlap, y_overlap = make_blobs(
            n_samples=300, centers=3, cluster_std=3.0, 
            random_state=self.random_state
        )
        datasets['overlap'] = (X_overlap, y_overlap, 'Overlapping Clusters')
        
        # 3. Anisotropic clusters
        X_aniso, y_aniso = make_blobs(
            n_samples=300, centers=3, cluster_std=1.5, 
            random_state=self.random_state
        )
        # Apply transformation to make clusters anisotropic
        transformation = [[0.6, -0.6], [-0.4, 0.8]]
        X_aniso = np.dot(X_aniso, transformation)
        datasets['aniso'] = (X_aniso, y_aniso, 'Anisotropic Clusters')
        
        # 4. Customer segmentation data (simulated)
        np.random.seed(self.random_state)
        n_customers = 500
        
        # High income, high spending
        high_income_high_spending = np.random.multivariate_normal(
            [80, 80], [[20, 5], [5, 20]], 100
        )
        
        # High income, low spending
        high_income_low_spending = np.random.multivariate_normal(
            [80, 20], [[20, -5], [-5, 20]], 100
        )
        
        # Low income, high spending
        low_income_high_spending = np.random.multivariate_normal(
            [20, 80], [[20, -5], [-5, 20]], 100
        )
        
        # Low income, low spending
        low_income_low_spending = np.random.multivariate_normal(
            [20, 20], [[20, 5], [5, 20]], 200
        )
        
        X_customers = np.vstack([
            high_income_high_spending, high_income_low_spending,
            low_income_high_spending, low_income_low_spending
        ])
        
        y_customers = np.hstack([
            np.zeros(100), np.ones(100), 
            np.full(100, 2), np.full(200, 3)
        ])
        
        datasets['customers'] = (X_customers, y_customers, 'Customer Segmentation')
        
        return datasets
    
    def preprocess_data(self, X, method='standard'):
        """
        Apply different preprocessing methods to the data.
        
        Parameters:
        -----------
        X : array-like
            Input data
        method : str
            Preprocessing method ('standard', 'minmax', 'robust', 'none')
        """
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        elif method == 'none':
            return X
        else:
            raise ValueError("Method must be 'standard', 'minmax', 'robust', or 'none'")
        
        return scaler.fit_transform(X)
    
    def evaluate_clustering(self, X, labels, true_labels=None):
        """
        Calculate comprehensive clustering evaluation metrics.
        
        Parameters:
        -----------
        X : array-like
            Input data
        labels : array-like
            Cluster labels
        true_labels : array-like, optional
            True cluster labels for external validation
        """
        metrics = {}
        
        # Internal metrics (don't require true labels)
        metrics['silhouette'] = silhouette_score(X, labels)
        metrics['calinski_harabasz'] = calinski_harabasz_score(X, labels)
        metrics['davies_bouldin'] = davies_bouldin_score(X, labels)
        
        # External metrics (require true labels)
        if true_labels is not None:
            metrics['adjusted_rand'] = adjusted_rand_score(true_labels, labels)
            metrics['normalized_mutual_info'] = normalized_mutual_info_score(true_labels, labels)
        
        return metrics
    
    def find_optimal_k(self, X, k_range=(2, 10), method='silhouette'):
        """
        Find optimal number of clusters using various methods.
        
        Parameters:
        -----------
        X : array-like
            Input data
        k_range : tuple
            Range of k values to test
        method : str
            Method for optimal k selection ('silhouette', 'elbow', 'gap')
        """
        k_values = range(k_range[0], k_range[1] + 1)
        scores = []
        
        for k in k_values:
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            labels = kmeans.fit_predict(X)
            
            if method == 'silhouette':
                score = silhouette_score(X, labels)
            elif method == 'elbow':
                score = kmeans.inertia_
            elif method == 'calinski_harabasz':
                score = calinski_harabasz_score(X, labels)
            else:
                raise ValueError("Method must be 'silhouette', 'elbow', or 'calinski_harabasz'")
            
            scores.append(score)
        
        if method == 'elbow':
            # For elbow method, find the "elbow" point
            # Calculate second derivative to find the elbow
            second_derivative = np.diff(scores, 2)
            optimal_k = k_values[np.argmax(second_derivative) + 2]
        else:
            # For other methods, find the maximum score
            optimal_k = k_values[np.argmax(scores)]
        
        self.optimal_k = optimal_k
        return k_values, scores, optimal_k
    
    def plot_optimal_k_analysis(self, k_values, scores, method='silhouette'):
        """Plot the optimal k analysis."""
        plt.figure(figsize=(10, 6))
        plt.plot(k_values, scores, 'bo-', linewidth=2, markersize=8)
        plt.axvline(x=self.optimal_k, color='red', linestyle='--', 
                   label=f'Optimal k = {self.optimal_k}')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel(f'{method.title()} Score')
        plt.title(f'Optimal k Selection using {method.title()} Method')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def compare_kmeans_variants(self, X, k=3):
        """
        Compare different K-means variants.
        
        Parameters:
        -----------
        X : array-like
            Input data
        k : int
            Number of clusters
        """
        variants = {
            'K-means': KMeans(n_clusters=k, random_state=self.random_state, n_init=10),
            'K-means++': KMeans(n_clusters=k, init='k-means++', 
                               random_state=self.random_state, n_init=10),
            'Mini-batch K-means': MiniBatchKMeans(n_clusters=k, 
                                                 random_state=self.random_state)
        }
        
        results = {}
        for name, model in variants.items():
            labels = model.fit_predict(X)
            metrics = self.evaluate_clustering(X, labels)
            results[name] = {
                'model': model,
                'labels': labels,
                'metrics': metrics,
                'inertia': model.inertia_
            }
        
        return results
    
    def plot_clusters_2d(self, X, labels, centroids=None, title="K-means Clustering"):
        """Plot 2D clustering results."""
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', 
                            alpha=0.7, s=50)
        
        if centroids is not None:
            plt.scatter(centroids[:, 0], centroids[:, 1], c='red', 
                       marker='x', s=200, linewidths=3, label='Centroids')
            plt.legend()
        
        plt.colorbar(scatter)
        plt.title(title)
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_clusters_3d(self, X, labels, centroids=None, title="3D K-means Clustering"):
        """Plot 3D clustering results."""
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=labels, 
                           cmap='viridis', alpha=0.7, s=50)
        
        if centroids is not None:
            ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2], 
                      c='red', marker='x', s=200, linewidths=3, label='Centroids')
            ax.legend()
        
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
        ax.set_zlabel('Feature 3')
        ax.set_title(title)
        plt.show()
    
    def plot_cluster_analysis(self, X, labels, feature_names=None):
        """Plot comprehensive cluster analysis."""
        n_clusters = len(np.unique(labels))
        n_features = X.shape[1]
        
        if feature_names is None:
            feature_names = [f'Feature {i+1}' for i in range(n_features)]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Cluster size distribution
        cluster_sizes = [np.sum(labels == i) for i in range(n_clusters)]
        axes[0, 0].bar(range(n_clusters), cluster_sizes, color='skyblue', alpha=0.7)
        axes[0, 0].set_title('Cluster Size Distribution')
        axes[0, 0].set_xlabel('Cluster')
        axes[0, 0].set_ylabel('Number of Points')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Feature distribution by cluster (first feature only)
        cluster_data = []
        for i in range(n_clusters):
            cluster_mask = labels == i
            cluster_data.append(X[cluster_mask, 0])  # Use only first feature
        
        axes[0, 1].boxplot(cluster_data, labels=[f'Cluster {i}' for i in range(n_clusters)])
        axes[0, 1].set_title('Feature Distribution by Cluster (First Feature)')
        axes[0, 1].set_ylabel('Feature Value')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Silhouette analysis
        from sklearn.metrics import silhouette_samples
        silhouette_vals = silhouette_samples(X, labels)
        
        y_lower = 10
        for i in range(n_clusters):
            cluster_silhouette_vals = silhouette_vals[labels == i]
            cluster_silhouette_vals.sort()
            
            size_cluster_i = cluster_silhouette_vals.shape[0]
            y_upper = y_lower + size_cluster_i
            
            color = plt.cm.nipy_spectral(float(i) / n_clusters)
            axes[1, 0].fill_betweenx(np.arange(y_lower, y_upper),
                                   0, cluster_silhouette_vals,
                                   facecolor=color, edgecolor=color, alpha=0.7)
            
            axes[1, 0].text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
            y_lower = y_upper + 10
        
        axes[1, 0].set_xlabel('Silhouette Coefficient Values')
        axes[1, 0].set_ylabel('Cluster Label')
        axes[1, 0].set_title('Silhouette Analysis')
        axes[1, 0].axvline(x=0, color="black", linestyle="--")
        
        # 4. Feature correlation heatmap
        if n_features > 1:
            df_clusters = pd.DataFrame(X, columns=feature_names)
            df_clusters['Cluster'] = labels
            correlation_matrix = df_clusters.corr()
            
            im = axes[1, 1].imshow(correlation_matrix, cmap='coolwarm', aspect='auto')
            axes[1, 1].set_xticks(range(len(correlation_matrix.columns)))
            axes[1, 1].set_yticks(range(len(correlation_matrix.columns)))
            axes[1, 1].set_xticklabels(correlation_matrix.columns, rotation=45)
            axes[1, 1].set_yticklabels(correlation_matrix.columns)
            axes[1, 1].set_title('Feature Correlation Matrix')
            
            # Add colorbar
            plt.colorbar(im, ax=axes[1, 1])
        
        plt.tight_layout()
        plt.show()
    
    def analyze_cluster_characteristics(self, X, labels, feature_names=None):
        """Analyze and print cluster characteristics."""
        n_clusters = len(np.unique(labels))
        
        if feature_names is None:
            feature_names = [f'Feature {i+1}' for i in range(X.shape[1])]
        
        print("=" * 60)
        print("CLUSTER ANALYSIS REPORT")
        print("=" * 60)
        
        for i in range(n_clusters):
            cluster_mask = labels == i
            cluster_data = X[cluster_mask]
            
            print(f"\nCluster {i}:")
            print(f"  Size: {len(cluster_data)} points ({len(cluster_data)/len(X)*100:.1f}%)")
            print(f"  Feature Statistics:")
            
            for j, feature_name in enumerate(feature_names):
                mean_val = np.mean(cluster_data[:, j])
                std_val = np.std(cluster_data[:, j])
                min_val = np.min(cluster_data[:, j])
                max_val = np.max(cluster_data[:, j])
                
                print(f"    {feature_name}:")
                print(f"      Mean: {mean_val:.3f}, Std: {std_val:.3f}")
                print(f"      Range: [{min_val:.3f}, {max_val:.3f}]")
    
    def comprehensive_analysis(self, dataset_name, X, y_true=None, k_range=(2, 8), show_plots=True):
        """
        Perform comprehensive K-means analysis on a dataset.
        
        Parameters:
        -----------
        dataset_name : str
            Name of the dataset
        X : array-like
            Input data
        y_true : array-like, optional
            True cluster labels
        k_range : tuple
            Range of k values to test
        show_plots : bool
            Whether to display visualizations
        """
        print(f"\n{'='*80}")
        print(f"COMPREHENSIVE K-MEANS ANALYSIS: {dataset_name.upper()}")
        print(f"{'='*80}")
        
        # 1. Data preprocessing
        print("\n1. DATA PREPROCESSING")
        print("-" * 30)
        
        # Try different preprocessing methods
        preprocessing_methods = ['none', 'standard', 'minmax', 'robust']
        best_method = 'standard'
        best_silhouette = -1
        
        for method in preprocessing_methods:
            X_processed = self.preprocess_data(X, method)
            kmeans = KMeans(n_clusters=3, random_state=self.random_state, n_init=10)
            labels = kmeans.fit_predict(X_processed)
            silhouette = silhouette_score(X_processed, labels)
            
            print(f"  {method.title()} scaling - Silhouette: {silhouette:.3f}")
            
            if silhouette > best_silhouette:
                best_silhouette = silhouette
                best_method = method
        
        print(f"\n  Best preprocessing method: {best_method.title()}")
        X_processed = self.preprocess_data(X, best_method)
        
        # 2. Optimal k selection
        print("\n2. OPTIMAL K SELECTION")
        print("-" * 30)
        
        # Silhouette method
        k_values, silhouette_scores, optimal_k_sil = self.find_optimal_k(
            X_processed, k_range, 'silhouette'
        )
        print(f"  Silhouette method - Optimal k: {optimal_k_sil}")
        
        # Elbow method
        k_values, elbow_scores, optimal_k_elbow = self.find_optimal_k(
            X_processed, k_range, 'elbow'
        )
        print(f"  Elbow method - Optimal k: {optimal_k_elbow}")
        
        # Use silhouette method as primary
        optimal_k = optimal_k_sil
        
        # 3. Model comparison
        print("\n3. K-MEANS VARIANTS COMPARISON")
        print("-" * 30)
        
        results = self.compare_kmeans_variants(X_processed, optimal_k)
        
        for name, result in results.items():
            metrics = result['metrics']
            print(f"  {name}:")
            print(f"    Silhouette: {metrics['silhouette']:.3f}")
            print(f"    Calinski-Harabasz: {metrics['calinski_harabasz']:.3f}")
            print(f"    Davies-Bouldin: {metrics['davies_bouldin']:.3f}")
            print(f"    Inertia: {result['inertia']:.3f}")
        
        # Select best model
        best_model_name = max(results.keys(), 
                            key=lambda x: results[x]['metrics']['silhouette'])
        best_model = results[best_model_name]['model']
        best_labels = results[best_model_name]['labels']
        
        print(f"\n  Best model: {best_model_name}")
        
        # 4. External validation (if true labels available)
        if y_true is not None:
            print("\n4. EXTERNAL VALIDATION")
            print("-" * 30)
            
            external_metrics = self.evaluate_clustering(X_processed, best_labels, y_true)
            print(f"  Adjusted Rand Index: {external_metrics['adjusted_rand']:.3f}")
            print(f"  Normalized Mutual Info: {external_metrics['normalized_mutual_info']:.3f}")
        
        # Prepare feature names for analysis
        feature_names = [f'Feature {i+1}' for i in range(X.shape[1])]
        
        # 5. Visualizations
        if show_plots:
            print("\n5. VISUALIZATIONS")
            print("-" * 30)
            
            # Optimal k analysis
            self.plot_optimal_k_analysis(k_values, silhouette_scores, 'silhouette')
            
            # 2D clustering plot
            if X.shape[1] >= 2:
                self.plot_clusters_2d(X_processed, best_labels, 
                                    best_model.cluster_centers_, 
                                    f"{dataset_name} - K-means Clustering")
            
            # 3D clustering plot (if applicable)
            if X.shape[1] >= 3:
                self.plot_clusters_3d(X_processed, best_labels, 
                                    best_model.cluster_centers_, 
                                    f"{dataset_name} - 3D K-means Clustering")
            
            # Comprehensive cluster analysis
            self.plot_cluster_analysis(X_processed, best_labels, feature_names)
        else:
            print("\n5. VISUALIZATIONS")
            print("-" * 30)
            print("  Visualizations skipped for this dataset")
        
        # 6. Cluster characteristics
        print("\n6. CLUSTER CHARACTERISTICS")
        print("-" * 30)
        self.analyze_cluster_characteristics(X_processed, best_labels, feature_names)
        
        return {
            'best_model': best_model,
            'best_labels': best_labels,
            'optimal_k': optimal_k,
            'preprocessing_method': best_method,
            'evaluation_metrics': results[best_model_name]['metrics']
        }


def main():
    """
    Main function demonstrating advanced K-means usage.
    """
    print("Advanced K-Means Clustering Demonstration")
    print("=" * 50)
    
    # Initialize the advanced K-means class
    akmeans = AdvancedKMeans(random_state=42)
    
    # Generate datasets
    print("Generating synthetic datasets...")
    datasets = akmeans.generate_datasets()
    
    # Analyze each dataset (without plots for most)
    results = {}
    for dataset_name, (X, y_true, description) in datasets.items():
        print(f"\nAnalyzing dataset: {description}")
        result = akmeans.comprehensive_analysis(dataset_name, X, y_true, show_plots=False)
        results[dataset_name] = result
    
    # Summary comparison
    print("\n" + "="*80)
    print("SUMMARY COMPARISON")
    print("="*80)
    
    summary_df = pd.DataFrame({
        dataset: {
            'Optimal k': result['optimal_k'],
            'Silhouette': result['evaluation_metrics']['silhouette'],
            'Calinski-Harabasz': result['evaluation_metrics']['calinski_harabasz'],
            'Davies-Bouldin': result['evaluation_metrics']['davies_bouldin']
        }
        for dataset, result in results.items()
    }).T
    
    print(summary_df.round(3))
    
    # Best performing dataset
    best_dataset = summary_df['Silhouette'].idxmax()
    print(f"\nBest performing dataset: {best_dataset}")
    print(f"Silhouette score: {summary_df.loc[best_dataset, 'Silhouette']:.3f}")
    
    # Show visualizations only for the best performing dataset
    print(f"\n{'='*80}")
    print(f"VISUALIZATIONS FOR BEST PERFORMING DATASET: {best_dataset.upper()}")
    print(f"{'='*80}")
    
    best_X, best_y_true, best_description = datasets[best_dataset]
    akmeans.comprehensive_analysis(best_dataset, best_X, best_y_true, show_plots=True)
    
    print("\nAdvanced K-means analysis completed!")


if __name__ == "__main__":
    main()
