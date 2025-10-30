from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

# Initialize the Flask app
app = Flask(__name__)

# --- Load Data Files ---
try:
    popular_df = pd.read_pickle('popular.pkl')
    pt = pd.read_pickle('pt.pkl')
    books = pd.read_pickle('books.pkl')
    similarity_scores = pd.read_pickle('similarity_scores.pkl')
except FileNotFoundError:
    print("ERROR: Model files (.pkl) not found.")
    print("Please run 'python data_processing_and_model.py' first.")
    exit()
except Exception as e:
    print(f"Error loading files: {e}")
    exit()


# --- Recommendation Function ---
def recommend(book_title, books_df, pt_df, scores_array):
    """
    Recommends books similar to the one provided.
    """
    try:
        # Find the index of the book in the pivot table
        index = np.where(pt_df.index == book_title)[0][0]

        # Get similarity scores, sort, and get top 5 (index 0 is the book itself)
        similar_items = sorted(list(enumerate(scores_array[index])), key=lambda x: x[1], reverse=True)[1:6]

        data = []
        for i in similar_items:
            item = []
            temp_df = books_df[books_df['Book-Title'] == pt_df.index[i[0]]]

            # Append title, author, and image URL
            item.extend(list(temp_df.drop_duplicates('Book-Title')['Book-Title'].values))
            item.extend(list(temp_df.drop_duplicates('Book-Title')['Book-Author'].values))
            item.extend(list(temp_df.drop_duplicates('Book-Title')['Image-URL-M'].values))

            data.append(item)

        return data

    except (IndexError, FileNotFoundError):
        # This happens if the book is not in the SVD model (e.g., < 50 ratings)
        return None
    except Exception as e:
        print(f"Error in recommend function: {e}")
        return None


# --- App Routes ---

@app.route('/')
def index():
    """Main page, displays popular books with filtering."""

    # --- Get filter values from URL (e.g., /?author=...&min_year=...) ---
    selected_author = request.args.get('author', 'All Authors')

    # Get min/max years for the filter inputs, default to the full range
    min_year_val = int(popular_df['Year-Of-Publication'].min())
    max_year_val = int(popular_df['Year-Of-Publication'].max())

    selected_min_year = request.args.get('min_year', min_year_val, type=int)
    selected_max_year = request.args.get('max_year', max_year_val, type=int)

    # --- Filter the DataFrame based on selections ---
    filtered_df = popular_df.copy()  # Start with the full dataframe

    # 1. Filter by Author
    if selected_author != 'All Authors':
        filtered_df = filtered_df[filtered_df['Book-Author'] == selected_author]

    # 2. Filter by Year Range
    filtered_df = filtered_df[
        (filtered_df['Year-Of-Publication'] >= selected_min_year) &
        (filtered_df['Year-Of-Publication'] <= selected_max_year)
        ]

    # Convert the *filtered* df to a list of dictionaries
    popular_books = filtered_df.sort_values('avg_rating', ascending=False).head(50).to_dict('records')

    # Get book list for the recommendation dropdown
    book_list = sorted(list(pt.index))

    # Get author list for the filter dropdown
    all_authors = sorted(list(popular_df['Book-Author'].unique()))

    return render_template('index.html',
                           books=popular_books,
                           book_list=book_list,
                           authors=all_authors,
                           min_year=min_year_val,
                           max_year=max_year_val,
                           # Pass current selections back to the template
                           selected_author=selected_author,
                           selected_min_year=selected_min_year,
                           selected_max_year=selected_max_year
                           )


@app.route('/recommend', methods=['POST'])
def get_recommendations():
    """Recommendation page, displays results from the form."""

    # Get the book title from the form
    selected_book = request.form.get('book_title')

    recommendations = None
    if selected_book:
        recommendations = recommend(selected_book, books, pt, similarity_scores)

    # Get book list for the dropdown again
    book_list = sorted(list(pt.index))

    return render_template('recommend.html',
                           selected_book=selected_book,
                           recommendations=recommendations,
                           book_list=book_list)


# Run the app
if __name__ == '__main__':
    app.run(debug=True)

