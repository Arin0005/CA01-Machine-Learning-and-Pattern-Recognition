# Credit Card Default Prediction

A Machine Learning project that predicts whether a credit card customer is likely to default on their payment next month. The project uses the UCI Credit Card Default dataset and compares multiple classification algorithms to identify the best-performing model.

The final selected model is **Random Forest**, deployed using Streamlit.

## Project Overview

The objective of this project is to develop a classification model that predicts credit card payment default using customer information, repayment history, bill amounts and previous payment amounts.

The project includes:
- Data exploration and cleaning
- Class balancing using Random Undersampling
- Categorical feature encoding
- Training and comparison of classification models
- Model evaluation using different performance metrics
- Saving the trained model for deployment
- Building an interactive Streamlit application

## Dataset

**Dataset:** UCI Credit Card Default of Clients

The dataset contains information about 30,000 credit card customers in Taiwan, covering April to September 2005.

- Total records: 30,000
- Original input features: 23
- Target variable: `default.payment.next.month`

### Target Variable

| Value | Meaning |
|---|---|
| 0 | No Default |
| 1 | Default |

The original dataset contains more non-default customers than default customers. Random Undersampling was applied to balance the classes before splitting the data into training and testing sets.

After undersampling:
- No Default: 6,636 records
- Default: 6,636 records
- Total: 13,272 records

## Machine Learning Models

The following classification models were evaluated:

1. Logistic Regression
2. Decision Tree
3. K-Nearest Neighbours (KNN)
4. Gaussian Naive Bayes
5. Random Forest

Five-fold cross-validation using F1-score was used during model comparison.

### Model Performance

The following are the results obtained on the balanced test dataset:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.668 | 0.675 | 0.647 | 0.661 |
| Decision Tree | 0.701 | 0.768 | 0.576 | 0.659 |
| KNN | 0.664 | 0.680 | 0.619 | 0.648 |
| Naive Bayes | 0.534 | 0.519 | 0.919 | 0.663 |
| **Random Forest** | **0.708** | **0.756** | **0.613** | **0.677** |

### Selected Model: Random Forest

Random Forest was selected because it achieved the highest accuracy (70.8%) and F1-score (67.7%) among the evaluated models.

F1-score was considered important because it provides a balance between precision and recall.

## Project Structure

```text
credit-card-default-app/
│
├── app.py
├── requirements.txt
├── best_model.pkl
├── feature_columns.pkl
├── sample_rows.csv
└── README.md
```

| File | Description |
|---|---|
| `app.py` | Streamlit application |
| `requirements.txt` | Required Python libraries |
| `best_model.pkl` | Saved Random Forest model |
| `feature_columns.pkl` | Saved names and order of the encoded features |
| `sample_rows.csv` | Example customer records used for testing |
| `README.md` | Project documentation |

## Data Preprocessing

The following preprocessing steps were performed:

1. Removed the customer ID because it is an identifier rather than a predictive feature.
2. Checked the dataset for missing values and duplicate records.
3. Applied Random Undersampling to balance the target classes.
4. Split the balanced dataset into 80% training and 20% testing data.
5. Applied One-Hot Encoding to `SEX`, `EDUCATION` and `MARRIAGE`.
6. Checked numerical features for potential outliers using the IQR method.

The original 23 input features became 33 features after categorical encoding.

## Streamlit Application

The application allows users to test the trained model through two input methods:

- **Ready-made example:** Select an example customer from the sample data.
- **Manual input:** Enter customer information manually.

The application then:
1. Takes the 23 original customer features.
2. Applies the same categorical encoding used during model training.
3. Aligns the encoded features with the saved feature column order.
4. Loads the trained Random Forest model.
5. Displays the prediction.

### Prediction Output

| Prediction | Meaning |
|---|---|
| 0 | No Default next month |
| 1 | Default next month |

## Running the Project Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd credit-card-default-app
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Make sure the scikit-learn version matches the version used when saving the trained model.

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## Deployment

The application is deployed using **Streamlit Community Cloud** and connected to the GitHub repository.

Whenever the repository is updated, Streamlit can use the updated files to redeploy the application.

## Limitations

- The dataset represents Taiwanese credit card customers from 2005 and may not represent current financial behaviour.
- Random Undersampling removes some non-default records, resulting in a smaller training dataset.
- The test dataset is also balanced because undersampling was performed before the train-test split. Therefore, the reported metrics may not reflect performance on the original customer population, where the default rate was approximately 22.12%.
- The model provides predictions based on historical patterns and cannot guarantee whether a customer will default.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Imbalanced-learn
- Joblib
- Streamlit
- GitHub

---

**Note:** This project is developed for academic and educational purposes. Its predictions should not be used as the sole basis for real financial or lending decisions.
