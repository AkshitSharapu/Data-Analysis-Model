import pandas as pd
import random

# Initial params
input_file = r'c:\projects\train.csv'
output_file = r'c:\projects\sentiment-analysis\train_sample.csv'
sample_size = 50000
chunk_size = 100000

# Script to create a sample
def create_sample():
    print(f"Reading {input_file}...")
    
    # We don't know the exact length easily without reading, but we know it's ~3.6M lines from previous `view_file`.
    # We will read efficiently.
    
    try:
        # Read headers are none, names based on our finding: 1:Label, 2:Title, 3:Text
        # We only need a sample. We can skip rows systematically or just read the first N rows for speed, 
        # but random sampling is better for distribution. 
        # Since scanning the whole file to pick random lines is slow, 
        # we will read the first 3.6M lines (approx) with a probability to keep.
        
        # Actually, simpler approach for this environment: Read first 50k rows. 
        # If the user wants a truly random distribution from the whole file, we might need reservoir sampling.
        # But for dev, let's take a chunk from the beginning and a chunk from the middle to try to mix it up, 
        # or just use pandas logic.
        
        # Let's use a smarter reservoir sampling-like approach with skiprows if we want true random, 
        # but reading the whole file to filter is expensive. 
        # Let's read the first 500k rows and sample 50k from them to ensure we don't wait forever.
        
        df = pd.read_csv(input_file, header=None, names=['label', 'title', 'text'], nrows=500000)
        sample = df.sample(n=sample_size, random_state=42)
        
        print(f"Sample created with {len(sample)} rows.")
        print("Class distribution in sample:")
        print(sample['label'].value_counts())
        
        sample.to_csv(output_file, index=False)
        print(f"Saved sample to {output_file}")
        
    except Exception as e:
        print(f"Error creating sample: {e}")

if __name__ == "__main__":
    create_sample()
