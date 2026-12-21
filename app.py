import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
from scipy.sparse import issparse

# ==========================================
# 1. LOAD TRAINED MODEL
# ==========================================

model = tf.keras.models.load_model('model.h5')


# ==========================================
# 2. LOAD ENCODERS AND SCALER
# ==========================================

with open('label_encoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

with open('onehot_encoder_geo.pkl', 'rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)


# ==========================================
# 3. STREAMLIT APPLICATION
# ==========================================

st.title("Customer Churn Prediction")

st.write("Enter customer details to predict whether the customer is likely to churn.")


# ==========================================
# 4. USER INPUT FIELDS
# ==========================================

geography = st.selectbox(
    "Geography",
    onehot_encoder_geo.categories_[0]
)

gender = st.selectbox(
    "Gender",
    label_encoder_gender.classes_
)

age = st.slider("Age", 18, 92)

balance = st.number_input(
    "Balance",
    min_value=0.0,
    value=0.0
)

credit_score = st.number_input(
    "Credit Score",
    min_value=0,
    value=600
)

estimated_salary = st.number_input(
    "Estimated Salary",
    min_value=0.0,
    value=50000.0
)

tenure = st.slider("Tenure", 0, 10)

num_of_products = st.slider(
    "Number of Products",
    1,
    4
)

has_cr_card = st.selectbox(
    "Has Credit Card",
    [0, 1]
)

is_active_member = st.selectbox(
    "Is Active Member",
    [0, 1]
)


# ==========================================
# 5. PREDICTION BUTTON
# ==========================================

if st.button("Predict Churn"):

    # Create input DataFrame

    input_data = pd.DataFrame({
        'CreditScore': [credit_score],
        'Gender': [
            label_encoder_gender.transform([gender])[0]
        ],
        'Age': [age],
        'Tenure': [tenure],
        'Balance': [balance],
        'NumOfProducts': [num_of_products],
        'HasCrCard': [has_cr_card],
        'IsActiveMember': [is_active_member],
        'EstimatedSalary': [estimated_salary]
    })


    # ==========================================
    # 6. GEOGRAPHY ONE-HOT ENCODING
    # ==========================================

    geo_input = pd.DataFrame({
        'Geography': [geography]
    })

    geo_encoded = onehot_encoder_geo.transform(geo_input)

    # Convert sparse matrix into NumPy array if required

    if issparse(geo_encoded):
        geo_encoded = geo_encoded.toarray()

    # Get encoded column names

    geo_columns = onehot_encoder_geo.get_feature_names_out(
        ['Geography']
    )

    # Create encoded DataFrame

    geo_encoded_df = pd.DataFrame(
        geo_encoded,
        columns=geo_columns
    )


    # ==========================================
    # 7. CONCATENATE INPUT AND ENCODED DATA
    # ==========================================

    input_data = pd.concat(
        [
            input_data.reset_index(drop=True),
            geo_encoded_df.reset_index(drop=True)
        ],
        axis=1
    )


    # ==========================================
    # 8. MATCH TRAINING FEATURES
    # ==========================================

    expected_columns = scaler.feature_names_in_

    missing_columns = set(expected_columns) - set(input_data.columns)

    extra_columns = set(input_data.columns) - set(expected_columns)

    if missing_columns or extra_columns:

        st.error("Input features do not match training features.")

        st.write("Missing columns:", list(missing_columns))
        st.write("Extra columns:", list(extra_columns))

        st.stop()

    input_data = input_data.reindex(
        columns=expected_columns
    )


    # ==========================================
    # 9. FEATURE SCALING
    # ==========================================

    input_data_scaled = scaler.transform(input_data)


    # ==========================================
    # 10. ANN MODEL PREDICTION
    # ==========================================

    prediction = model.predict(
        input_data_scaled,
        verbose=0
    )

    prediction_proba = float(prediction[0][0])


    # ==========================================
    # 11. DISPLAY RESULTS
    # ==========================================

    st.subheader("Prediction Result")

    st.metric(
        "Churn Probability",
        f"{prediction_proba:.2%}"
    )

    if prediction_proba > 0.5:

        st.error("Customer is likely to churn.")

    else:

        st.success("Customer is not likely to churn.")