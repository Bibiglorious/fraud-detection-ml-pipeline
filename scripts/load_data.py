import pandas as pd


def load_data():

    vec = pd.read_csv(
        "data/raw/german_credit_data.csv"
    )

    return vec