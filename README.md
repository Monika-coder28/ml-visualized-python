# ml-visualized-python
Interactive and animated visualizations of core machine learning algorithms built from scratch in Python using NumPy, Matplotlib, Seaborn, and Plotly.


# ML Visualized from Scratch 🧠📊

A collection of visual and animated implementations of core machine learning algorithms built from scratch in Python. Instead of treating models as black boxes, this repository illustrates how algorithms update parameters, partition space, and converge step-by-step.

## Featured Visualizations

### 1. K-Means Clustering Animator (`Matplotlib` + `NumPy`)
Implements Lloyd's K-Means algorithm from scratch without relying on `sklearn.cluster.KMeans`, recording every expectation (point assignment) and maximization (centroid update) step into an animated GIF.

![K-Means Animation](assets/kmeans_animation.gif)

**Key Concepts Visualized:**
* Random centroid initialization
* Euclidean distance-based cluster assignment
* Iterative centroid recalculation and convergence

## Tech Stack
* **Math & Data:** `NumPy`, `Scikit-Learn`
* **Static & Animated Plots:** `Matplotlib`, `Seaborn`
* **Interactive 3D Charts:** `Plotly`

## How to Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com
   cd ml-visualized-python
   ```

2. Install dependencies:
   ```bash
   pip install numpy scikit-learn matplotlib seaborn plotly pillow
   ```

3. Run the K-Means visualizer:
   ```bash
   python 20_kmeans_animation_matplotlib.py
   ```
