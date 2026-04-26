import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

DATA_PATH = "data/raw/Telco-Customer-Churn.csv"
FIG_PATH = "reports/figures"

sns.set(style="whitegrid")


def load_data(path):
    return pd.read_csv(path)


def create_dir():
    os.makedirs(FIG_PATH, exist_ok=True)


def fix_types(df):
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def plot_target(df):
    plt.figure()
    sns.countplot(x="Churn", data=df)
    plt.title("Churn Distribution")
    plt.savefig(f"{FIG_PATH}/churn_distribution.png")
    plt.close()


def plot_numerical(df):
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns

    for col in num_cols:
        plt.figure()
        sns.histplot(df[col], kde=True)
        plt.title(f"{col} Distribution")
        plt.savefig(f"{FIG_PATH}/{col}.png")
        plt.close()


def plot_categorical(df):
    cat_cols = df.select_dtypes(include=["object"]).columns

    for col in cat_cols:
        plt.figure(figsize=(8, 4))
        sns.countplot(x=col, hue="Churn", data=df)
        plt.xticks(rotation=45)
        plt.title(f"{col} vs Churn")
        plt.savefig(f"{FIG_PATH}/{col}_vs_churn.png")
        plt.close()


def plot_corr(df):
    plt.figure(figsize=(12, 8))
    corr = df.select_dtypes(include=["int64", "float64"]).corr()
    sns.heatmap(corr, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.savefig(f"{FIG_PATH}/correlation.png")
    plt.close()


def main():
    create_dir()
    df = load_data(DATA_PATH)
    df = fix_types(df)

    plot_target(df)
    plot_numerical(df)
    plot_categorical(df)
    plot_corr(df)

    print("✅ EDA completed. Plots saved.")


if __name__ == "__main__":
    main()
