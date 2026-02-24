# Real Estate Price Prediction: A Regression Analysis 🏠

## Project Motivation
This repository was developed to consolidate my foundational understanding of machine learning pipelines, regression algorithms, and software engineering best practices. It serves as a practical application of theoretical data science concepts in preparation for rigorous, graduate-level academic studies.

## Methodology
The objective of this project is to model and predict continuous residential property values based on historical features (e.g., square footage, bedroom count, property age). The pipeline follows a structured data science workflow:
1. **Data Preprocessing:** Handling missing values through median imputation and dropping incomplete critical records to ensure data integrity.
2. **Feature Engineering:** Structuring the dataset for supervised learning via train-test splitting to prevent data leakage.
3. **Model Selection:** Implementing a Random Forest Regressor, an ensemble learning method chosen for its robustness against overfitting compared to standard decision trees.

## Technical Implementation
* **Language:** Python
* **Core Libraries:** `pandas` (Data Manipulation), `scikit-learn` (Modeling and Metrics), `joblib` (Model Serialization)
* **Architecture:** Modular script design separating data preprocessing (`src/data_preprocessing.py`) from model training and evaluation (`src/model_training.py`).

## Evaluation Metrics
The model is evaluated on unseen test data using standard regression metrics:
* **Mean Absolute Error (MAE):** To measure the average magnitude of errors in the predictions.
* **Coefficient of Determination ($R^2$ Score):** To evaluate the proportion of the variance in the dependent variable that is predictable from the independent variables.

## Future Work & Limitations
While this baseline model provides a strong foundation, future iterations of this research could explore:
* Implementing **GridSearchCV** or **RandomizedSearchCV** for systematic hyperparameter tuning.
* Comparing the ensemble approach against gradient boosting frameworks like **XGBoost** or **LightGBM**.
* Integrating **k-fold Cross-Validation** to ensure the model's performance is consistent across different subsets of the data.

## Replication Instructions
To run this pipeline locally for review:
```bash
git clone [https://github.com/Aquib-Aadee/real-estate-predictor.git](https://github.com/Aquib-Aadee/real-estate-predictor.git)
cd real-estate-predictor
pip install -r requirements.txt
python main.py