import kagglehub
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import warnings
import traceback

# Suppress warnings
warnings.simplefilter(action='ignore', category=UserWarning)
warnings.simplefilter(action='ignore', category=FutureWarning)

print("--- Starting Data Processing (ORIGINAL DATASET) ---")

try:
    # --- 1. Download Original Dataset ---
    print("Downloading original dataset (arashnic/book-recommendation-dataset)...")
    # Set force_download=True if you need to re-download the files
    path = kagglehub.dataset_download("arashnic/book-recommendation-dataset", force_download=False)
    print(f"Dataset downloaded to: {path}")

    # --- 2. Load CSV Files ---
    print("Loading CSV files...")
    # Use 'ISO-8859-1' encoding for this specific dataset
    books_df = pd.read_csv(f"{path}/Books.csv", encoding='ISO-8859-1', low_memory=False)
    ratings_df = pd.read_csv(f"{path}/Ratings.csv", encoding='ISO-8859-1', low_memory=False)

    print("--- 3. Preprocessing & Column Renaming ---")

    # --- Books Data Cleaning ---
    # Rename columns to be consistent
    books_df.rename(columns={
        'Book-Title': 'Book-Title',
        'Book-Author': 'Book-Author',
        'Year-Of-Publication': 'Year-Of-Publication',
        'Image-URL-M': 'Image-URL-M'
    }, inplace=True)

    # CRITICAL: Clean the 'Year-Of-Publication' column
    # This was a major issue with this dataset
    print("Cleaning 'Year-Of-Publication' column...")
    # Convert to numeric, forcing errors (like 'DK Publishing Inc') to NaN
    books_df['Year-Of-Publication'] = pd.to_numeric(books_df['Year-Of-Publication'], errors='coerce')

    # Drop rows where year is now NaN
    books_df = books_df.dropna(subset=['Year-Of-Publication'])

    # Convert to integer
    books_df['Year-Of-Publication'] = books_df['Year-Of-Publication'].astype(int)

    # Filter out illogical years
    books_df = books_df[(books_df['Year-Of-Publication'] > 1900) & (books_df['Year-Of-Publication'] <= 2024)]

    # Select final columns
    books_df = books_df[['ISBN', 'Book-Title', 'Book-Author', 'Year-Of-Publication', 'Image-URL-M']]

    # --- Ratings Data Cleaning ---
    ratings_df.rename(columns={
        'User-ID': 'User-ID',
        'Book-Rating': 'Book-Rating'
    }, inplace=True)

    ratings_df = ratings_df[['User-ID', 'ISBN', 'Book-Rating']]

    print("Data cleaning and renaming complete.")

    # --- 4. Popularity Based Recommender ---
    print("Building popularity-based model...")

    # Merge ratings with books on 'ISBN'
    ratings_with_name = ratings_df.merge(books_df, on='ISBN')

    num_rating_df = ratings_with_name.groupby('Book-Title')['Book-Rating'].agg('count').reset_index()
    num_rating_df.rename(columns={'Book-Rating': 'num_ratings'}, inplace=True)

    avg_rating_df = ratings_with_name.groupby('Book-Title')['Book-Rating'].agg('mean').reset_index()
    avg_rating_df.rename(columns={'Book-Rating': 'avg_rating'}, inplace=True)

    popular_df = num_rating_df.merge(avg_rating_df, on='Book-Title')
    popular_df = popular_df[popular_df['num_ratings'] >= 200]  # Threshold for this dataset

    popular_df = popular_df.merge(books_df, on='Book-Title')
    popular_df = popular_df.drop_duplicates('Book-Title')

    # We don't have 'Genre' in this dataset
    popular_df = popular_df[
        ['Book-Title', 'Book-Author', 'Image-URL-M', 'Year-Of-Publication', 'num_ratings', 'avg_rating']]

    print(f"Popular books (>=200 ratings) found: {popular_df.shape[0]}")

    # --- 5. Collaborative Filtering Recommender (SVD) ---
    print("Building SVD collaborative filtering model...")

    x = ratings_df['User-ID'].value_counts() > 200
    active_users = x[x].index
    filtered_ratings = ratings_df[ratings_df['User-ID'].isin(active_users)]

    y = filtered_ratings['ISBN'].value_counts() >= 50
    famous_isbns = y[y].index

    final_ratings = filtered_ratings[filtered_ratings['ISBN'].isin(famous_isbns)]

    # Merge with books_df to get 'Book-Title' for the pivot table
    final_ratings_with_title = final_ratings.merge(books_df[['ISBN', 'Book-Title']], on='ISBN')

    # CRITICAL: This dataset has many duplicates (e.g., same user, same book title).
    # We drop them before pivoting.
    final_ratings_with_title = final_ratings_with_title.drop_duplicates(['User-ID', 'Book-Title'])

    print("Creating pivot table...")
    pt = final_ratings_with_title.pivot_table(index='Book-Title', columns='User-ID', values='Book-Rating')
    pt.fillna(0, inplace=True)

    if pt.empty:
        print("ERROR: Pivot table is empty. Check filtering thresholds.")
    else:
        print(f"Pivot table shape: {pt.shape} (books, users)")

        print("Fitting SVD model...")
        svd = TruncatedSVD(n_components=50, random_state=42)  # 50 factors is good for this size
        book_latent_matrix = svd.fit_transform(pt)

        print("Calculating similarity scores...")
        similarity_scores = cosine_similarity(book_latent_matrix)

        print(f"Similarity matrix shape: {similarity_scores.shape}")

        # --- 6. Save Files ---
        print("Saving .pkl files...")

        # Get all book info for the books in our pivot table
        books_in_pivot = pt.index
        books_for_recommend = books_df[books_df['Book-Title'].isin(books_in_pivot)]
        books_for_recommend = books_for_recommend.drop_duplicates('Book-Title')

        pickle.dump(popular_df, open('popular.pkl', 'wb'))
        pickle.dump(pt, open('pt.pkl', 'wb'))
        pickle.dump(books_for_recommend, open('books.pkl', 'wb'))
        pickle.dump(similarity_scores, open('similarity_scores.pkl', 'wb'))

        print("--- All files processed and saved successfully! ---")

except FileNotFoundError as e:
    print(f"ERROR: File not found: {e}")
    print("This usually means the dataset download failed or the CSV files are not named as expected.")
except KeyError as e:
    print(f"ERROR: A required column was not found (KeyError): {e}")
    print("This might be due to an old, cached dataset file being used.")
    print("Please try clearing your runtime ('Runtime' -> 'Disconnect and delete runtime') and re-running.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")
    traceback.print_exc()

