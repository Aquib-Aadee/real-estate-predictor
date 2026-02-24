from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

def train_model(X_train, y_train):
    """
    Initializes and trains a Random Forest model.
    """
    # Initialize the model. We use a Regressor because we are predicting a continuous number (price).
    # n_estimators=100 means the model will build 100 internal decision trees.
    print("Training Random Forest model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    
    # The .fit() method is where the actual learning happens. 
    # The model looks for patterns connecting X_train to y_train.
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """
    Tests the model on unseen data to see how well it performs.
    """
    # Make predictions on the 20% of data we held back earlier
    predictions = model.predict(X_test)
    
    # Calculate Mean Absolute Error (MAE) - On average, how far off are our price predictions?
    mae = mean_absolute_error(y_test, predictions)
    
    # Calculate R-squared - How much of the price variance does our model explain? 
    # (1.0 is perfect, 0.0 is terrible)
    r2 = r2_score(y_test, predictions)
    
    print(f"Model Evaluation:")
    print(f"Mean Absolute Error: {mae:.2f}")
    print(f"R-squared Score: {r2:.2f}")

def save_model(model, filename):
    """
    Saves the trained model to a file so we don't have to retrain it every time.
    """
    joblib.dump(model, filename)
    print(f"Model saved as {filename}")

# Note: To run this properly, you would import the functions from data_preprocessing.py,
# pass the real data into train_model, evaluate it, and then run save_model.