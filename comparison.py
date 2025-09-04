import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon


model1 = pd.read_csv("knn_scores.csv")
model2 = pd.read_csv("tree_scores.csv")

metrics = ["accuracy", "macro_recall", "macro_precision", "macro_f1"]

results = []


for metric in metrics:
    stat, p = wilcoxon(model1[metric], model2[metric])
    mean1, std1 = model1[metric].mean(), model1[metric].std()
    mean2, std2 = model2[metric].mean(), model2[metric].std()
    diff = (model1[metric] - model2[metric]).mean()
    
    results.append({
        "metric": metric,
        "kNN_mean": mean1,
        "kNN_std": std1,
        "Tree_mean": mean2,
        "Tree_std": std2,
        "mean_diff": diff,
        "wilcoxon_stat": stat,
        "p_value": p
    })

results_df = pd.DataFrame(results)
print("=== Statistical Comparison Results ===")
print(results_df)

results_df.to_csv('stat_compare.csv', index = False) 


sns.set(style="whitegrid", font_scale=1.2)

melted = pd.concat([
    model1.assign(model="kNN"),
    model2.assign(model="Tree")
])

melted = melted.melt(id_vars=["model"], value_vars=metrics, var_name="metric", value_name="score")

for metric in metrics:
    plt.figure(figsize=(12,5))
    
    # Distribution (left)
    plt.subplot(1,2,1)
    sns.kdeplot(data=melted[melted["metric"]==metric], x="score", hue="model", fill=True)
    plt.title(f"Density Plot: {metric}")
    
    # Boxplot (right)
    plt.subplot(1,2,2)
    sns.boxplot(x="model", y="score", data=melted[melted["metric"]==metric])
    plt.title(f"Boxplot: {metric}")
    
    plt.tight_layout()
    plt.show()
