# Movie Recommender System

A professional movie recommender system built with Python, using a Random Forest model and a Streamlit web interface.

## Features
- **Data Analysis**: Comprehensive EDA on the TMDB dataset.
- **Machine Learning**: Random Forest Regressor to predict movie ratings (used for evaluation/hybrid filtering).
- **Recommendation**: Content-based filtering using movie metadata (genres, cast, crew, keywords).
- **Web App**: Interactive user interface built with Steamlit.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/di5ha/movie-recommendation-system.git
   cd movie-recommendation-system
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows use .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Download Data**:
   The app requires the TMDB dataset. Run the download script:
   ```bash
   python download_data.py
   ```
   *Note: This requires Kaggle API credentials.*

2. **Train Model** (Optional):
   To retrain the model and regenerate processed data:
   ```bash
   python src/train_model.py
   ```

3. **Run Application**:
   ```bash
   streamlit run app.py
   ```

## Project Structure
- `app.py`: Main Streamlit application.
- `src/`: Source code for modeling and processing.
- `notebooks/`: Jupyter notebooks for EDA and experimentation.
- `data/`: Dataset and model artifacts (not tracked in git).
