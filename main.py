
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# File paths
RAW_FILE = BASE_DIR / "data" / "raw" / "netflix_titles.csv"
CLEANED_FILE = BASE_DIR / "data" / "cleaned" / "netflix_cleaned.csv"
IMAGE_DIR = BASE_DIR / "images"

# Create required folders
CLEANED_FILE.parent.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load Dataset
def load_data():
    df = pd.read_csv(RAW_FILE)
    print("Netflix dataset loaded successfully!")
    print("Dataset shape:", df.shape)
    return df


# 2. Explore Dataset
def explore_data(df):
    print("\nFirst five records:")
    print(df.head())

    print("\nDataset information:")
    df.info()

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate records:", df.duplicated().sum())


# 3. Clean Dataset
def clean_data(df):
    df = df.drop_duplicates().copy()

    missing_values = {
        "director": "Unknown",
        "cast": "Unknown",
        "country": "Unknown",
        "rating": "Not Rated",
        "duration": "Unknown"
    }

    df = df.fillna(missing_values)

    df["date_added"] = pd.to_datetime(
        df["date_added"].str.strip(),
        errors="coerce",
        format="mixed"
    )

    df["year_added"] = df["date_added"].dt.year

    print("\nData cleaning completed!")
    return df


# 4. Analyze Content Type
def analyze_content(df):
    content_counts = df["type"].value_counts()

    print("\nMovies vs TV Shows:")
    print(content_counts)

    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="type")
    plt.title("Movies vs TV Shows on Netflix")
    plt.xlabel("Content Type")
    plt.ylabel("Number of Titles")
    plt.tight_layout()

    plt.savefig(IMAGE_DIR / "content_type.png")
    plt.close()


# 5. Analyze Countries
def analyze_countries(df):
    countries = df["country"].str.split(", ").explode()
    countries = countries[countries != "Unknown"]

    top_countries = countries.value_counts().head(10)

    print("\nTop 10 Countries:")
    print(top_countries)

    plt.figure(figsize=(12, 6))
    sns.barplot(x=top_countries.values,
                y=top_countries.index)

    plt.title("Top 10 Countries on Netflix")
    plt.xlabel("Number of Titles")
    plt.ylabel("Country")
    plt.tight_layout()

    plt.savefig(IMAGE_DIR / "top_countries.png")
    plt.close()


# 6. Analyze Genres
def analyze_genres(df):
    genres = df["listed_in"].dropna().str.split(", ").explode()
    top_genres = genres.value_counts().head(10)

    print("\nTop 10 Genres:")
    print(top_genres)

    plt.figure(figsize=(12, 6))
    sns.barplot(x=top_genres.values,
                y=top_genres.index)

    plt.title("Top 10 Netflix Genres")
    plt.xlabel("Number of Titles")
    plt.ylabel("Genre")
    plt.tight_layout()

    plt.savefig(IMAGE_DIR / "top_genres.png")
    plt.close()


# 7. Save Cleaned Dataset
def save_data(df):
    df.to_csv(CLEANED_FILE, index=False)
    print("\nCleaned dataset saved successfully!")


# Main Function
def main():
    df = load_data()

    explore_data(df)

    df = clean_data(df)

    analyze_content(df)
    analyze_countries(df)
    analyze_genres(df)

    save_data(df)

    print("\nNetflix Data Analysis completed successfully!")
    print("Check the images folder for saved charts.")


if __name__ == "__main__":
    main()