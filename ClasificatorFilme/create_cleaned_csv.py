import pandas as pd

INPUT_CSV = "IMDB TMDB Movie Metadata Big Dataset (1M).csv"
OUTPUT_CSV = "cleaned_movies.csv"

COLUMNS_TO_KEEP = [
    "title",
    "Director",
    "IMDB_Rating",
    "Star1",
    "Star2",
    "Star3",
    "Star4",
]

def clean_csv():
    df = pd.read_csv(INPUT_CSV, encoding='utf-8')
    columns_available = [col for col in COLUMNS_TO_KEEP if col in df.columns]

    df_cleaned = df[columns_available].copy()

    if "IMDB_Rating" in df_cleaned.columns:
        df_cleaned["IMDB_Rating"] = pd.to_numeric(df_cleaned["IMDB_Rating"], errors='coerce')
        df_cleaned = df_cleaned[df_cleaned["IMDB_Rating"].notna()].copy()

    df_cleaned.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
    print(f"Saved {len(df_cleaned)} rows to {OUTPUT_CSV}")

if __name__ == "__main__":
    clean_csv()
