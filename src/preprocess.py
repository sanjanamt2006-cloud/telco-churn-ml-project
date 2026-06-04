import pandas as pd

def clean_data(df):
    df = df.copy()

    # Fix TotalCharges issue
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Drop customerID
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    return df


def encode_data(df):
    df = df.copy()

    # Convert target column
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # One-hot encoding for categorical variables
    df = pd.get_dummies(df, drop_first=True)

    return df
