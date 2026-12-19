"""
Titanic Exploratory Data Analysis (EDA) Script
Task 5 - Data Analyst Internship
Generates statistical summaries and saves all visualizations to images/.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "titanic.csv")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
os.makedirs(IMAGES_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)
    print("=" * 60)
    print("DATASET SHAPE:", df.shape)
    print("=" * 60)
    print("\n--- .info() ---")
    df.info()

    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    print(missing[missing > 0])

    print("\n--- .describe() (Numerical) ---")
    print(df.describe().round(2))

    print("\n--- .describe(include='object') (Categorical) ---")
    print(df.describe(include="object"))

    print("\n--- Value Counts ---")
    for col in ["Survived", "Pclass", "Sex", "Embarked"]:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False))

    # 1. Missing Values Bar Chart
    fig, ax = plt.subplots(figsize=(8, 4))
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0]
    sns.barplot(x=missing_pct.index, y=missing_pct.values, hue=missing_pct.index, palette="Reds_r", legend=False, ax=ax)
    ax.set_title("Percentage of Missing Values by Feature", fontsize=13, fontweight="bold")
    ax.set_ylabel("Missing (%)")
    ax.set_xlabel("Feature")
    for i, v in enumerate(missing_pct.values):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(missing_pct.values) + 10)
    plt.savefig(os.path.join(IMAGES_DIR, "01_missing_values.png"))
    plt.close()

    # 2. Univariate Categorical Distributions
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    cat_cols = [
        ("Survived", "Survival Distribution (0 = No, 1 = Yes)", "Set2"),
        ("Pclass", "Passenger Class Distribution", "viridis"),
        ("Sex", "Gender Distribution", "pastel"),
        ("Embarked", "Port of Embarkation Distribution", "Set3"),
    ]
    for ax, (col, title, pal) in zip(axes.flat, cat_cols):
        order = df[col].value_counts().index
        sns.countplot(data=df, x=col, hue=col, order=order, palette=pal, legend=False, ax=ax)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        for p in ax.patches:
            h = p.get_height()
            ax.annotate(f"{int(h)}\n({h/len(df)*100:.1f}%)",
                        (p.get_x() + p.get_width() / 2., h),
                        ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    plt.suptitle("Univariate Analysis: Categorical Features", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "02_univariate_categorical.png"))
    plt.close()

    # 3. Univariate Numerical Histograms
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    num_cols = [
        ("Age", "Age Distribution", "steelblue", 30),
        ("Fare", "Fare Distribution", "teal", 35),
        ("SibSp", "Siblings / Spouses Aboard (SibSp)", "coral", 8),
        ("Parch", "Parents / Children Aboard (Parch)", "purple", 7),
    ]
    for ax, (col, title, color, bins) in zip(axes.flat, num_cols):
        sns.histplot(df[col].dropna(), bins=bins, kde=True, color=color, ax=ax)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
    plt.suptitle("Univariate Analysis: Numerical Distributions", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "03_univariate_numerical_histograms.png"))
    plt.close()

    # 4. Boxplots for Outlier Detection
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    sns.boxplot(y=df["Age"], color="skyblue", ax=axes[0])
    axes[0].set_title("Age Boxplot (Overall)", fontsize=12, fontweight="bold")

    sns.boxplot(y=df["Fare"], color="lightcoral", ax=axes[1])
    axes[1].set_title("Fare Boxplot (Overall)", fontsize=12, fontweight="bold")

    sns.boxplot(data=df, x="Pclass", y="Age", hue="Pclass", palette="viridis", legend=False, ax=axes[2])
    axes[2].set_title("Age Distribution by Passenger Class", fontsize=12, fontweight="bold")

    plt.suptitle("Boxplot Analysis & Outlier Detection", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "04_boxplots_outliers.png"))
    plt.close()

    # 5. Bivariate Survival Analysis
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    sns.barplot(data=df, x="Sex", y="Survived", hue="Sex", palette="Set2", legend=False, ax=axes[0, 0])
    axes[0, 0].set_title("Survival Rate by Gender", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Survival Rate")

    sns.barplot(data=df, x="Pclass", y="Survived", hue="Pclass", palette="viridis", legend=False, ax=axes[0, 1])
    axes[0, 1].set_title("Survival Rate by Passenger Class", fontsize=12, fontweight="bold")
    axes[0, 1].set_ylabel("Survival Rate")

    sns.barplot(data=df, x="Embarked", y="Survived", hue="Embarked", palette="Set3", legend=False, ax=axes[1, 0])
    axes[1, 0].set_title("Survival Rate by Embarkation Port", fontsize=12, fontweight="bold")
    axes[1, 0].set_ylabel("Survival Rate")

    sns.histplot(data=df, x="Age", hue="Survived", bins=30, kde=True, element="step", palette={0: "salmon", 1: "seagreen"}, ax=axes[1, 1])
    axes[1, 1].set_title("Age Distribution by Survival Status", fontsize=12, fontweight="bold")

    plt.suptitle("Bivariate Analysis: Factors Influencing Survival", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "05_survival_bivariate.png"))
    plt.close()

    # 6. Scatterplot: Age vs Fare by Survived & Pclass
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=df, x="Age", y="Fare", hue="Survived", style="Pclass",
        palette={0: "#d9534f", 1: "#5cb85c"}, alpha=0.75, s=70, ax=ax
    )
    ax.set_title("Scatterplot: Age vs Fare Colored by Survival & Styled by Pclass", fontsize=13, fontweight="bold")
    ax.set_xlabel("Age (Years)")
    ax.set_ylabel("Fare (£)")
    plt.savefig(os.path.join(IMAGES_DIR, "06_scatterplot_age_fare_survival.png"))
    plt.close()

    # 7. Correlation Heatmap
    numeric_df = df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]]
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, square=True, ax=ax)
    ax.set_title("Correlation Heatmap of Numerical Features", fontsize=13, fontweight="bold")
    plt.savefig(os.path.join(IMAGES_DIR, "07_correlation_heatmap.png"))
    plt.close()

    # 8. Pairplot
    pair_df = df[["Survived", "Pclass", "Age", "Fare", "SibSp"]].dropna()
    g = sns.pairplot(pair_df, hue="Survived", palette={0: "#d9534f", 1: "#5cb85c"}, diag_kind="kde", plot_kws={"alpha": 0.6})
    g.fig.suptitle("Pairplot of Key Numerical Features by Survival", y=1.02, fontsize=14, fontweight="bold")
    g.savefig(os.path.join(IMAGES_DIR, "08_pairplot.png"))
    plt.close()

    print("\n--- Survival Rates Summary ---")
    print("Overall Survival Rate:", round(df["Survived"].mean() * 100, 2), "%")
    print("\nBy Sex:\n", (df.groupby("Sex")["Survived"].mean() * 100).round(2))
    print("\nBy Pclass:\n", (df.groupby("Pclass")["Survived"].mean() * 100).round(2))
    print("\nBy Embarked:\n", (df.groupby("Embarked")["Survived"].mean() * 100).round(2))
    print("\nCorrelation Matrix:\n", corr.round(3))
    print("\nAll 8 visualizations saved successfully to:", IMAGES_DIR)


if __name__ == "__main__":
    main()
