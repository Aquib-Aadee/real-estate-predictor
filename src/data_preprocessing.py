import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_clean_data(filepath):
    """
    Loads raw CSV data and handles missing values.
    """
    # 1. Load the dataset using pandas
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # 2. Handle missing values
    # In real estate, if 'square_footage' is missing, we can fill it with the median value.
    # If 'num_bedrooms' is missing, we drop those specific rows because it's a crucial feature.
    df['square_footage'] = df['square_footage'].fillna(df['square_footage'].median())
    df.dropna(subset=['num_bedrooms'], inplace=True)
    
    print("Data cleaned successfully.")
    return df

def split_data(df):
    """
    Splits the data into features (X) and the target variable (y), 
    then divides it into training and testing sets.
    """
    # X contains the features we use to make predictions (everything except price)
    X = df.drop('price', axis=1)
    
    # y contains the target we want to predict (just the price)
    y = df['price']
    
    # We hold back 20% of the data (test_size=0.2) to test the model later.
    # random_state=42 ensures we get the exact same split every time we run the code.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test

# This block allows you to test this script directly.
if __name__ == "__main__":
    # Assuming you have a 'raw_data.csv' in a 'data' folder
    # df = load_and_clean_data('../data/raw_data.csv')
    # X_train, X_test, y_train, y_test = split_data(df)
    print("Data preprocessing module is ready.")