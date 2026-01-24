import pandas as pd
import matplotlib.pyplot as plt

# File paths
input_file = r'c:\projects\sentiment-analysis\train_sample.csv'

def run_eda():
    print(f"Loading {input_file}...")
    try:
        df = pd.read_csv(input_file)
        
        print("\n--- Dataset Info ---")
        print(df.info())
        
        print("\n--- First 5 rows ---")
        print(df.head())
        
        print("\n--- Class Distribution ---")
        print(df['label'].value_counts())
        
        print("\n--- Missing Value Check ---")
        print(df.isnull().sum())

        # Simple check on text length
        df['text_length'] = df['text'].astype(str).apply(len)
        print("\n--- Text Length Stats ---")
        print(df['text_length'].describe())
        
    except Exception as e:
        print(f"Error checking data: {e}")

if __name__ == "__main__":
    run_eda()
