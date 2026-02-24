from src.data_preprocessing import load_and_clean_data, split_data
from src.model_training import train_model, evaluate_model, save_model

if __name__ == "__main__":
    print("Starting Machine Learning Pipeline...")
    
    # 1. Load and clean the data
    df = load_and_clean_data('data/raw_data.csv')
    
    # 2. Split into training and testing sets
    X_train, X_test, y_train, y_test = split_data(df)
    
    # 3. Train the model
    model = train_model(X_train, y_train)
    
    # 4. Evaluate the model
    evaluate_model(model, X_test, y_test)
    
    # 5. Save the trained model
    save_model(model, 'models/saved_model.pkl')
    
    print("Pipeline completed successfully!")