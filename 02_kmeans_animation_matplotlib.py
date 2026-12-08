import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from sklearn.datasets import make_blobs

# 1. Generate synthetic clustered data
np.random.seed(42)
X, _ = make_blobs(n_samples=300, centers=4, cluster_std=1.1, random_state=42)

# 2. K-Means algorithm from scratch (recording every step)
def run_kmeans_history(X, k=4, max_iters=12):
    # Randomly pick k points as initial centroids
    random_indices = np.random.choice(len(X), size=k, replace=False)
    centroids = X[random_indices].copy()
    history = []

    for step in range(max_iters):
        # Compute Euclidean distance from each point to each centroid
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)

        # Save snapshot before moving centroids
        history.append((centroids.copy(), labels.copy(), f"Iteration {step + 1}: Assign Points"))

        # Compute new centroids as the mean of assigned points
        new_centroids = np.array([
            X[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i]
            for i in range(k)
        ])

        # Save snapshot after moving centroids
        history.append((new_centroids.copy(), labels.copy(), f"Iteration {step + 1}: Update Centroids"))

        # Stop early if centroids stop moving
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids

    return history

history = run_kmeans_history(X, k=4)

# 3. Set up the Matplotlib figure
fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A"]

def update(frame):
    ax.clear()
    centroids, labels, title = history[frame]

    # Plot each cluster's data points
    for i in range(len(centroids)):
        cluster_points = X[labels == i]
        ax.scatter(
            cluster_points[:, 0],
            cluster_points[:, 1],
            c=colors[i],
            s=40,
            alpha=0.75,
            edgecolors="white",
            linewidth=0.5,
            label=f"Cluster {i + 1}"
        )

    # Plot centroids as large X markers
    ax.scatter(
        centroids[:, 0],
        centroids[:, 1],
        c="black",
        marker="X",
        s=220,
        edgecolors="white",
        linewidth=1.5,
        zorder=5,
        label="Centroids"
    )

    ax.set_title(f"K-Means Clustering from Scratch\n{title}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", frameon=True)

# 4. Create and save the animation as a GIF
os.makedirs("assets", exist_ok=True)
anim = FuncAnimation(fig, update, frames=len(history), interval=700, repeat=True)
output_path = "assets/kmeans_animation.gif"
anim.save(output_path, writer="pillow")
print(f"Animation saved to {output_path}")
