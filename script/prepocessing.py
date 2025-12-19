# src/preprocessing.py
import pandas as pd
from sklearn.model_selection import train_test_split

def load_csv(path):
    df = pd.read_csv(path)
    if 'question' not in df.columns or 'answer' not in df.columns:
        raise ValueError("CSV must have 'question' and 'answer' columns")
    return df

def preprocess(df):
    df['question'] = df['question'].str.strip()
    df['answer'] = df['answer'].str.strip()
    df = df.dropna()
    return df

def train_val_test_split(df, test_size=0.1, val_size=0.1):
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
    train_df, val_df = train_test_split(train_df, test_size=val_size/(1-test_size), random_state=42)
    return train_df, val_df, test_df

if __name__ == "__main__":
    df = load_csv("/Users/siddharth/Downloads/capstone/QA/data/clean_MQ_data.csv")
    df = preprocess(df)
    train_df, val_df, test_df = train_val_test_split(df)
    train_df.to_csv("data/processed/train.csv", index=False)
    val_df.to_csv("data/processed/val.csv", index=False)
    test_df.to_csv("data/processed/test.csv", index=False)
    print("Preprocessing done. Train/Val/Test saved in data/processed/")
