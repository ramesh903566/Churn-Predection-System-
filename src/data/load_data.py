import pandas as pd
from pathlib import Path
import sys

# Add the project root to sys.path so we can import config
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
import config

def load_data(filepath=None):
    """
    Load raw CSV data into a pandas DataFrame.
    """
    path_to_load = filepath if filepath else config.RAW_DATA_PATH
    
    try:
        df = pd.read_csv(path_to_load)
        print(f"Successfully loaded data from {path_to_load}. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"Error: The file {path_to_load} was not found.")
        print("Please ensure the raw data is placed in the data/raw/ directory.")
        raise
    except Exception as e:
        print(f"An error occurred while loading data: {e}")
        raise

if __name__ == "__main__":
    # Test the function
    df = load_data()
    print(df.head())
