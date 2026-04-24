"""
Milestone-2 Experiment: Does Data Matter More Than Algorithms?
Team S3 T22 | CSET485 AI & Society
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ─── Load Dataset ─────────────────────────────────────────────────────────────
data = load_breast_cancer()
X, y = data.data, data.target
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ─── EXPERIMENT 1: Same Algorithm, Varying Data Size ──────────────────────────
data_sizes = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
data_acc = []
for size in data_sizes:
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, train_size=size, test_size=0.2, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    data_acc.append(round(acc * 100, 2))
    print(f"Data size {int(size*100)}%  ->  Accuracy: {acc*100:.2f}%")

# ─── EXPERIMENT 2: Same Data, Different Algorithms ────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
algorithms = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "SVM": SVC(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
algo_names, algo_acc = [], []
for name, clf in algorithms.items():
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    algo_names.append(name)
    algo_acc.append(round(acc * 100, 2))
    print(f"{name:25s}  ->  Accuracy: {acc*100:.2f}%")

# ─── EXPERIMENT 3: Data Quality (noise injection) ─────────────────────────────
noise_levels = [0, 5, 10, 15, 20, 25, 30]
noise_acc = []
for noise_pct in noise_levels:
    X_noisy = X_scaled.copy()
    n_noisy = int(len(X_noisy) * noise_pct / 100)
    idx = np.random.choice(len(X_noisy), n_noisy, replace=False)
    X_noisy[idx] += np.random.normal(0, 2, X_noisy[idx].shape)
    X_tr, X_te, y_tr, y_te = train_test_split(X_noisy, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    noise_acc.append(round(acc * 100, 2))
    print(f"Noise {noise_pct}%  ->  Accuracy: {acc*100:.2f}%")

# ─── PLOTS ────────────────────────────────────────────────────────────────────
colors = {"primary": "#1E3A5F", "accent": "#2196F3", "light": "#E3F2FD", "green": "#4CAF50", "red": "#F44336"}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor('white')

ax1 = axes[0]
ax1.plot([s*100 for s in data_sizes], data_acc, 'o-',
         color=colors["primary"], linewidth=2.5, markersize=8, markerfacecolor=colors["accent"])
ax1.fill_between([s*100 for s in data_sizes], data_acc, alpha=0.15, color=colors["accent"])
ax1.set_xlabel("Training Data Size (%)", fontsize=12)
ax1.set_ylabel("Accuracy (%)", fontsize=12)
ax1.set_title("Experiment 1\nData Quantity vs Accuracy", fontsize=13, fontweight='bold', color=colors["primary"])
ax1.set_ylim([85, 100])
ax1.grid(True, alpha=0.3)
ax1.set_facecolor("#FAFAFA")
for x, y_val in zip([s*100 for s in data_sizes], data_acc):
    ax1.annotate(f'{y_val}%', (x, y_val), textcoords="offset points",
                 xytext=(0, 8), ha='center', fontsize=8, color=colors["primary"])

ax2 = axes[1]
bar_colors = [colors["red"] if a == min(algo_acc) else colors["green"] if a == max(algo_acc)
              else colors["accent"] for a in algo_acc]
bars = ax2.bar(range(len(algo_names)), algo_acc, color=bar_colors, width=0.6, edgecolor='white', linewidth=1.5)
ax2.set_xticks(range(len(algo_names)))
ax2.set_xticklabels([n.replace(' ', '\n') for n in algo_names], fontsize=9)
ax2.set_ylabel("Accuracy (%)", fontsize=12)
ax2.set_title("Experiment 2\nAlgorithm Comparison (Same Data)", fontsize=13, fontweight='bold', color=colors["primary"])
ax2.set_ylim([85, 100])
ax2.grid(True, axis='y', alpha=0.3)
ax2.set_facecolor("#FAFAFA")
for bar, acc in zip(bars, algo_acc):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
             f'{acc}%', ha='center', va='bottom', fontsize=9, fontweight='bold', color=colors["primary"])
ax2.text(0.97, 0.05, f'Spread: {max(algo_acc)-min(algo_acc):.1f}%', transform=ax2.transAxes,
         ha='right', fontsize=10, color='gray', style='italic')

ax3 = axes[2]
ax3.plot(noise_levels, noise_acc, 's-',
         color=colors["red"], linewidth=2.5, markersize=8, markerfacecolor='#FF7043')
ax3.fill_between(noise_levels, noise_acc, alpha=0.15, color=colors["red"])
ax3.set_xlabel("Data Noise Level (%)", fontsize=12)
ax3.set_ylabel("Accuracy (%)", fontsize=12)
ax3.set_title("Experiment 3\nData Quality (Noise) vs Accuracy", fontsize=13, fontweight='bold', color=colors["primary"])
ax3.set_ylim([85, 100])
ax3.grid(True, alpha=0.3)
ax3.set_facecolor("#FAFAFA")
for x, y_val in zip(noise_levels, noise_acc):
    ax3.annotate(f'{y_val}%', (x, y_val), textcoords="offset points",
                 xytext=(0, 8), ha='center', fontsize=8, color=colors["red"])

plt.suptitle("Does Data Matter More Than Algorithms in AI Systems?\nBreast Cancer Classification Experiments - Team S3 T22",
             fontsize=14, fontweight='bold', y=1.02, color=colors["primary"])
plt.tight_layout()

# Save chart in the same folder as this script - works on any machine
save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_chart.png')
plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"\nChart saved to: {save_path}")

print("\n=== Summary ===")
print(f"Data quantity effect: {max(data_acc) - min(data_acc):.1f}% accuracy gain (5% to 80% training data)")
print(f"Algorithm switching effect: {max(algo_acc) - min(algo_acc):.1f}% spread (same data)")
print(f"Data quality effect: {noise_acc[0] - min(noise_acc):.1f}% accuracy drop (0% to 30% noise)")