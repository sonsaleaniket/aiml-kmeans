# K-Means Clustering Project

A comprehensive Python project demonstrating both basic and advanced K-means clustering implementations with detailed analysis, visualization, and evaluation metrics.

## 📁 Project Structure

```
aiml_kmeans/
├── basic_kmeans.py          # Basic K-means implementation
├── advanced_kmeans.py       # Advanced K-means with comprehensive analysis
├── requirements.txt         # Project dependencies
├── .venv/                   # Virtual environment
└── README.md               # This file
```

## 🚀 Features

### Basic Implementation (`basic_kmeans.py`)
- Simple K-means clustering on customer data
- Data preprocessing with StandardScaler
- Elbow method for optimal k selection
- Basic 2D visualization
- WCSS (Within-Cluster Sum of Squares) analysis

### Advanced Implementation (`advanced_kmeans.py`)
- **Multiple Datasets**: Well-separated blobs, overlapping clusters, anisotropic clusters, customer segmentation
- **Comprehensive Evaluation**: Silhouette score, Calinski-Harabasz index, Davies-Bouldin index
- **Advanced Visualization**: 2D/3D plots, silhouette analysis, cluster characteristics
- **Optimal K Selection**: Silhouette method, elbow method, Calinski-Harabasz method
- **Preprocessing Options**: Standard, MinMax, Robust scaling with automatic selection
- **K-means Variants**: Standard K-means, K-means++, Mini-batch K-means
- **Cluster Analysis**: Detailed statistics, feature distribution, correlation analysis

## 🛠 Installation

1. **Clone or download the project**
2. **Create and activate virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   # or
   source .venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 📋 Dependencies

- `pandas` - Data manipulation and analysis
- `matplotlib` - Plotting and visualization
- `scikit-learn` - Machine learning algorithms
- `seaborn` - Statistical data visualization
- `numpy` - Numerical computing

## 🎯 Usage

### Basic K-means
```bash
python basic_kmeans.py
```

### Advanced K-means
```bash
python advanced_kmeans.py
```

## 📊 Sample Output

The advanced implementation provides comprehensive analysis including:

### 1. Data Preprocessing Analysis
```
1. DATA PREPROCESSING
------------------------------
  None scaling - Silhouette: 0.702
  Standard scaling - Silhouette: 0.691
  Minmax scaling - Silhouette: 0.696
  Robust scaling - Silhouette: 0.685

  Best preprocessing method: None
```

### 2. Optimal K Selection
```
2. OPTIMAL K SELECTION
------------------------------
  Silhouette method - Optimal k: 3
  Elbow method - Optimal k: 4
```

### 3. Model Comparison
```
3. K-MEANS VARIANTS COMPARISON
------------------------------
  K-means:
    Silhouette: 0.702
    Calinski-Harabasz: 948.559
    Davies-Bouldin: 0.417
    Inertia: 2786.743
```

### 4. External Validation
```
4. EXTERNAL VALIDATION
------------------------------
  Adjusted Rand Index: 0.712
  Normalized Mutual Info: 0.857
```

### 5. Cluster Characteristics
```
CLUSTER ANALYSIS REPORT
============================================================

Cluster 0:
  Size: 150 points (50.0%)
  Feature Statistics:
    Feature 1:
      Mean: -5.789, Std: 3.343
      Range: [-12.546, 0.320]
```

## 📈 Visualizations

The advanced implementation generates several types of visualizations:

1. **Optimal K Analysis** - Elbow and silhouette plots
2. **2D Cluster Plots** - Scatter plots with cluster assignments and centroids
3. **3D Cluster Plots** - 3D visualization for multi-dimensional data
4. **Cluster Analysis Dashboard** - 4-panel analysis including:
   - Cluster size distribution
   - Feature distribution by cluster
   - Silhouette analysis
   - Feature correlation heatmap

## 🔬 Advanced Features

### Multiple Evaluation Metrics
- **Silhouette Score**: Measures how similar an object is to its own cluster vs other clusters
- **Calinski-Harabasz Index**: Ratio of between-cluster to within-cluster dispersion
- **Davies-Bouldin Index**: Average similarity ratio of clusters
- **Adjusted Rand Index**: External validation metric
- **Normalized Mutual Information**: Information-theoretic external validation

### Preprocessing Methods
- **Standard Scaling**: Mean=0, Std=1
- **MinMax Scaling**: Scale to [0,1] range
- **Robust Scaling**: Uses median and IQR (robust to outliers)
- **No Scaling**: Original data

### K-means Variants
- **Standard K-means**: Basic implementation
- **K-means++**: Improved initialization
- **Mini-batch K-means**: Efficient for large datasets

## 📚 Educational Value

This project demonstrates:

1. **Clustering Fundamentals**: Understanding K-means algorithm
2. **Data Preprocessing**: Importance of scaling and normalization
3. **Model Evaluation**: Multiple metrics for clustering assessment
4. **Visualization**: Effective ways to present clustering results
5. **Best Practices**: Comprehensive analysis pipeline

## 🎓 Learning Outcomes

After working with this project, you'll understand:

- How K-means clustering works
- Why data preprocessing matters
- How to evaluate clustering quality
- Different methods for selecting optimal k
- How to interpret clustering results
- Advanced visualization techniques

## 🔧 Customization

The code is designed to be easily customizable:

- **Add new datasets**: Modify the `generate_datasets()` method
- **Add new metrics**: Extend the `evaluate_clustering()` method
- **Add new visualizations**: Create new plotting methods
- **Modify preprocessing**: Add new scaling methods

## 📝 Notes

- The project uses synthetic datasets for demonstration
- All random states are fixed for reproducibility
- The advanced implementation is computationally intensive
- Visualizations may take time to generate depending on data size

## 🤝 Contributing

Feel free to:
- Add new clustering algorithms
- Implement additional evaluation metrics
- Create new visualization methods
- Improve documentation
- Add real-world datasets

## 📄 License

This project is for educational purposes. Feel free to use and modify as needed.

---

**Happy Clustering! 🎯**
