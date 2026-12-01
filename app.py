
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide"
)

st.title("Credit Card Default Prediction")

st.write(
    "Test a trained machine learning model to predict "
    "whether a credit card customer may default next month."
)

st.info("0 = No Default | 1 = Default")

st.warning(
    "Educational demonstration only. This model uses historical "
    "Taiwanese credit card data from 2005 and is not suitable "
    "for real lending or financial decisions."
)

folder = Path(__file__).parent

features = [
    'LIMIT_BAL','SEX','EDUCATION','MARRIAGE','AGE',
    'PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6',
    'BILL_AMT1','BILL_AMT2','BILL_AMT3',
    'BILL_AMT4','BILL_AMT5','BILL_AMT6',
    'PAY_AMT1','PAY_AMT2','PAY_AMT3',
    'PAY_AMT4','PAY_AMT5','PAY_AMT6'
]

categorical_cols = ['SEX','EDUCATION','MARRIAGE']

pay_status_cols = [
    'PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6'
]

# Check required files
required_files = [
    'best_model.pkl',
    'feature_columns.pkl',
    'sample_rows.csv'
]

for file in required_files:
    if not (folder / file).exists():
        st.error(f"Missing {file}. Add it to your GitHub repository.")
        st.stop()

# Load saved model and data
try:
    model = joblib.load(folder / 'best_model.pkl')
    feature_columns = joblib.load(folder / 'feature_columns.pkl')
    samples = pd.read_csv(folder / 'sample_rows.csv')

except Exception as error:
    st.error("Could not load the saved files.")
    st.exception(error)
    st.stop()

# Check sample file columns
missing_columns = [
    name for name in ['example', 'actual_target'] + features
    if name not in samples.columns
]

if missing_columns:
    st.error(f"Missing columns in sample_rows.csv: {missing_columns}")
    st.stop()

# Choose input method
st.subheader("Choose input")

mode = st.radio(
    "Input method",
    ["Ready-made example", "Enter values manually"]
)

if mode == "Ready-made example":

    choice = st.selectbox(
        "Select an example",
        samples['example'].tolist()
    )

    selected = samples[samples['example'] == choice].iloc[0]

    values = selected[features].to_dict()

    st.write("Customer input details:")
    st.dataframe(
        pd.DataFrame([values], columns=features),
        hide_index=True
    )

    actual = int(selected['actual_target'])

    actual_text = (
        "No Default (0)" if actual == 0 else "Default (1)"
    )

    st.caption("Actual label in the dataset: " + actual_text)

    submitted = st.button("Predict")

else:

    st.write(
        "Enter the customer's details below. "
        "The fields start with an example customer's values."
    )

    start = samples.iloc[0]
    values = {}

    with st.form("input_form"):

        cols = st.columns(3)

        for i, name in enumerate(features):

            with cols[i % 3]:

                if name == 'SEX':
                    options = [1, 2]
                    default = int(start[name])

                    values[name] = st.selectbox(
                        name,
                        options,
                        index=options.index(default)
                    )

                elif name == 'EDUCATION':
                    options = [0, 1, 2, 3, 4, 5, 6]
                    default = int(start[name])

                    values[name] = st.selectbox(
                        name,
                        options,
                        index=options.index(default)
                    )

                elif name == 'MARRIAGE':
                    options = [0, 1, 2, 3]
                    default = int(start[name])

                    values[name] = st.selectbox(
                        name,
                        options,
                        index=options.index(default)
                    )

                elif name in pay_status_cols:

                    values[name] = st.number_input(
                        name,
                        min_value=-2,
                        max_value=8,
                        value=int(start[name]),
                        step=1
                    )

                elif name == 'AGE':

                    values[name] = st.number_input(
                        name,
                        min_value=18,
                        max_value=100,
                        value=int(start[name]),
                        step=1
                    )

                elif name == 'LIMIT_BAL':

                    values[name] = st.number_input(
                        name,
                        min_value=0.0,
                        value=float(start[name]),
                        step=10000.0,
                        format="%.0f"
                    )

                elif name.startswith('PAY_AMT'):

                    values[name] = st.number_input(
                        name,
                        min_value=0.0,
                        value=float(start[name]),
                        step=1000.0,
                        format="%.0f"
                    )

                else:

                    values[name] = st.number_input(
                        name,
                        value=float(start[name]),
                        step=1000.0,
                        format="%.0f"
                    )

        submitted = st.form_submit_button("Predict")


# Make prediction
if submitted:

    try:
        input_data = pd.DataFrame([values], columns=features)

        # Convert category codes to integers
        for col in categorical_cols:
            input_data[col] = input_data[col].astype(int)

        # Apply the same one-hot encoding used during training
        input_data = pd.get_dummies(
            input_data,
            columns=categorical_cols,
            dtype=int
        )

        # Match the training feature columns and their order
        input_data = input_data.reindex(
            columns=feature_columns,
            fill_value=0
        )

        result = int(model.predict(input_data)[0])

        st.subheader("Prediction result")

        if result == 0:
            st.success("Prediction: No Default next month (0)")

        elif result == 1:
            st.warning("Prediction: Default next month (1)")

        else:
            st.error("Unexpected model output. Check your target labels.")

        st.caption(
            "Selected model: Random Forest. "
            "This is a class prediction, not a probability or guarantee."
        )

    except Exception as error:
        st.error(
            "Prediction failed. Check that best_model.pkl and "
            "feature_columns.pkl came from the same notebook run."
        )
        st.exception(error)
