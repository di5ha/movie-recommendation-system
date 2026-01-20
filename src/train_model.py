import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import MultiLabelBinarizer
import pickle
import ast
import os

def load_data():
    print("Loading data...")
    movies = pd.read_csv('data/tmdb_5000_movies.csv')
    credits = pd.read_csv('data/tmdb_5000_credits.csv')
    
    # Merge datasets
    movies = movies.merge(credits, on='title')
    
    # Selecting relevant columns
    # We keep movie_id for reference
    movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew', 'budget', 'revenue', 'runtime', 'vote_average', 'vote_count', 'popularity']]
    
    return movies

def preprocess_data(movies):
    print("Preprocessing data...")
    
    # Handle missing values
    movies.dropna(inplace=True)
    
    # Convert JSON columns
    def convert(obj):
        L = []
        try:
            for i in ast.literal_eval(str(obj)):
                L.append(i['name'])
            return L
        except:
            return []

    movies['genres'] = movies['genres'].apply(convert)
    movies['keywords'] = movies['keywords'].apply(convert)
    
    # For cast, let's take top 3
    def convert3(obj):
        L = []
        counter = 0
        try:
            for i in ast.literal_eval(str(obj)):
                if counter != 3:
                    L.append(i['name'])
                    counter += 1
                else:
                    break
            return L
        except:
            return []
            
    movies['cast'] = movies['cast'].apply(convert3)
    
    # Fetch director
    def fetch_director(obj):
        L = []
        try:
            for i in ast.literal_eval(str(obj)):
                if i['job'] == 'Director':
                    L.append(i['name'])
                    break
            return L
        except:
            return []
            
    movies['crew'] = movies['crew'].apply(fetch_director)
    
    # One-Hot Encode Genres for the model
    mlb = MultiLabelBinarizer()
    genres_encoded = pd.DataFrame(mlb.fit_transform(movies['genres']), columns=mlb.classes_, index=movies.index)
    
    # Combine features
    # We will use budget, popularity, runtime, and genres to predict vote_average
    features = pd.concat([movies[['budget', 'popularity', 'runtime', 'vote_average']], genres_encoded], axis=1)
    
    # Clean features (drop NaNs from concatenation if any, though index matches)
    features.dropna(inplace=True)
    
    return movies, features

def perform_eda(movies):
    print("\n--- EDA ---")
    print(movies.info())
    print("\nDescribe numerical features:")
    print(movies[['budget', 'popularity', 'runtime', 'vote_average']].describe())
    
    # Correlation matrix
    numeric_df = movies[['budget', 'popularity', 'runtime', 'vote_average', 'revenue']]
    corr = numeric_df.corr()
    print("\nCorrelation Matrix:\n", corr)

def train_model(features):
    print("\nTraining Random Forest Model...")
    
    # X and y
    X = features.drop('vote_average', axis=1)
    y = features['vote_average']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Model
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nModel Evaluation:")
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"Mean Absolute Error: {mae:.4f}")
    print(f"R2 Score: {r2:.4f}")
    
    # Feature Importance
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\nTop 5 Feature Importances:")
    for f in range(5):
        print(f"{X.columns[indices[f]]}: {importances[indices[f]]:.4f}")
        
    return model

def main():
    movies = load_data()
    perform_eda(movies)
    movies_processed, features = preprocess_data(movies)
    
    model = train_model(features)
    
    # Save model
    with open('data/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("\nModel saved to data/model.pkl")
    
    # Save processed movies for the app (for content-based filtering if needed)
    movies_processed.to_pickle('data/movies_list.pkl')
    print("Processed movies list saved to data/movies_list.pkl")

if __name__ == "__main__":
    main()
