Book Recommendation System

This is a book recommendation web application built with Flask and Python, implementing a "Master's level" collaborative filtering model using SVD (Singular Value Decomposition).

The app provides two main features:

Popularity-Based Filtering: Browse the top-rated popular books with filters for author and publication year.

Collaborative Filtering: Get personalized book recommendations based on a machine learning model trained on user ratings.

Features

Flask Backend: A lightweight and robust web server.

SVD Model-Based Filtering: A powerful machine learning technique that handles sparse rating data.

Interactive UI: A clean, modern, and responsive interface with a light/dark mode toggle.

Dynamic Filtering: Filter popular books by author and a range of publication years.

How to Run This Project Locally

This project is separated into two parts: a one-time model training script and the Flask web app.

1. Prerequisites

Python 3.8+

A Kaggle account and API key (kaggle.json)

2. Setup

Clone this repository to your local machine:

git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
cd YOUR_REPO_NAME


3. Install Dependencies

Install all required Python libraries:

pip install -r requirements.txt


4. Get Your Kaggle API Key

This project requires the arashnic/book-recommendation-dataset from Kaggle.

Go to your Kaggle account settings (https://www.kaggle.com/settings).

Click "Create New Token" to download kaggle.json.

Place this file in the correct location:

Windows: C:\Users\<Your-Username>\.kaggle\

macOS/Linux: ~/.kaggle/

5. Run the Model Training Script (One Time Only)

You must run this script first to download the data and generate the .pkl model files.

python data_processing_and_model.py


This will create books.pkl, popular.pkl, pt.pkl, and similarity_scores.pkl in your project folder.

6. Run the Flask App

Once you have your .pkl files, you can run the web server:

flask run


Your app will be live at http://127.0.0.1:5000!