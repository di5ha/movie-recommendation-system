import kagglehub
import os

def download_dataset():
    print("Downloading dataset...")
    # Download latest version
    path = kagglehub.dataset_download("akshaydattatraykhare/movies-dataset")
    print("Path to dataset files:", path)
    
    # List files in the downloaded directory
    files = os.listdir(path)
    print("Files downloaded:", files)
    
    return path

if __name__ == "__main__":
    download_dataset()
