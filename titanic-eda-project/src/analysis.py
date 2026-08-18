import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "data/train.csv"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


def load_and_clean_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Remove duplicate rows.
    df = df.drop_duplicates().copy()

    # Fill numerical missing values using the median.
    df["Age"] = df["Age"].fillna(df["Age"].median())

    # Fill categorical missing values using the mode.
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Create a useful feature from existing family columns.
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    # Keep information about whether a cabin was recorded.
    df["CabinKnown"] = df["Cabin"].notna().astype(int)

    return df


def save_plot(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.show()
    plt.close()


def main() -> None:
    df = load_and_clean_data(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    print("\nDescriptive statistics:")
    print(df.describe())

    print("\nOverall survival rate:")
    print(f"{df['Survived'].mean() * 100:.2f}%")

    print("\nSurvival rate by gender:")
    print((df.groupby("Sex")["Survived"].mean() * 100).round(2))

    print("\nSurvival rate by passenger class:")
    print((df.groupby("Pclass")["Survived"].mean() * 100).round(2))

    # 1. Survival distribution
    sns.countplot(data=df, x="Survived")
    plt.title("Passenger Survival Distribution")
    plt.xlabel("Survived (0 = No, 1 = Yes)")
    plt.ylabel("Number of Passengers")
    save_plot("survival_distribution.png")

    # 2. Survival by gender
    sns.countplot(data=df, x="Sex", hue="Survived")
    plt.title("Survival by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Number of Passengers")
    save_plot("survival_by_gender.png")

    # 3. Survival by passenger class
    sns.countplot(data=df, x="Pclass", hue="Survived")
    plt.title("Survival by Passenger Class")
    plt.xlabel("Passenger Class")
    plt.ylabel("Number of Passengers")
    save_plot("survival_by_class.png")

    # 4. Gender + class
    sns.barplot(data=df, x="Pclass", y="Survived", hue="Sex")
    plt.title("Survival Rate by Passenger Class and Gender")
    plt.xlabel("Passenger Class")
    plt.ylabel("Survival Rate")
    save_plot("survival_by_gender_class.png")

    # 5. Age distribution
    sns.histplot(data=df, x="Age", bins=30, kde=True)
    plt.title("Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Number of Passengers")
    save_plot("age_distribution.png")

    # 6. Fare by survival
    sns.boxplot(data=df, x="Survived", y="Fare")
    plt.title("Fare Distribution by Survival")
    plt.xlabel("Survived (0 = No, 1 = Yes)")
    plt.ylabel("Fare")
    save_plot("fare_vs_survival.png")

    # 7. Family size
    sns.barplot(data=df, x="FamilySize", y="Survived")
    plt.title("Survival Rate by Family Size")
    plt.xlabel("Family Size")
    plt.ylabel("Survival Rate")
    save_plot("family_size_survival.png")

    # 8. Correlation matrix
    numeric_cols = [
        "Survived", "Pclass", "Age", "SibSp",
        "Parch", "Fare", "FamilySize"
    ]

    correlation = df[numeric_cols].corr()

    plt.figure(figsize=(10, 7))
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Matrix")
    save_plot("correlation_matrix.png")

    print("\nAnalysis complete. Charts were saved to the outputs/ directory.")


if __name__ == "__main__":
    main()
