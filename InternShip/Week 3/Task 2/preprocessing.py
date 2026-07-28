from pathlib import Path

import pandas as pd


# Fixed year makes the preprocessing reproducible
ANALYSIS_YEAR = 2026

INPUT_FILE = Path(
    "01_Raw_Data/marketing_campaign.csv"
)

OUTPUT_FOLDER = Path(
    "03_Cleaned_Data"
)

OUTPUT_FILE = (
    OUTPUT_FOLDER /
    "customer_personality_cleaned.csv"
)

OUTLIER_COLUMNS = [
    "Income",
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds"
]


def load_dataset(file_path):
    """
    Load the Customer Personality Analysis dataset.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        sep="\t"
    )

    df.columns = df.columns.str.strip()

    print("Dataset loaded successfully.")
    print("Initial Shape:", df.shape)

    return df


def correct_data_types(df):
    """
    Correct numerical and date data types.
    """

    numeric_columns = [
        column
        for column in df.columns
        if column not in [
            "Education",
            "Marital_Status",
            "Dt_Customer"
        ]
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["Income"] = df["Income"].astype(float)

    df["Dt_Customer"] = pd.to_datetime(
        df["Dt_Customer"],
        errors="coerce",
        dayfirst=True
    )

    return df


def handle_missing_values(df):
    """
    Handle missing Income values using median imputation.
    """

    invalid_income = (
        df["Income"] <= 0
    )

    df.loc[
        invalid_income,
        "Income"
    ] = pd.NA

    income_median = df["Income"].median()

    df["Income"] = df["Income"].fillna(
        income_median
    )

    print(
        "Income Median Used:",
        income_median
    )

    return df


def remove_duplicates(df):
    """
    Remove exact duplicates and repeated customer IDs.
    """

    rows_before = len(df)

    df = df.drop_duplicates()

    df = df.drop_duplicates(
        subset=["ID"],
        keep="first"
    )

    rows_removed = rows_before - len(df)

    print(
        "Duplicate Records Removed:",
        rows_removed
    )

    return df


def convert_dates(df):
    """
    Remove invalid dates and extract date features.
    """

    invalid_dates = df[
        "Dt_Customer"
    ].isnull().sum()

    df = df.dropna(
        subset=["Dt_Customer"]
    ).copy()

    df["Customer_Year"] = (
        df["Dt_Customer"].dt.year
    )

    df["Customer_Month"] = (
        df["Dt_Customer"].dt.month
    )

    df["Customer_Day"] = (
        df["Dt_Customer"].dt.day
    )

    print(
        "Invalid Dates Removed:",
        invalid_dates
    )

    return df


def standardize_categories(df):
    """
    Standardize Education and Marital Status.
    """

    df["Education"] = (
        df["Education"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    education_mapping = {
        "Phd": "PhD",
        "2N Cycle": "2n Cycle",
        "Masters": "Master"
    }

    df["Education"] = df[
        "Education"
    ].replace(education_mapping)

    df["Marital_Status"] = (
        df["Marital_Status"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    marital_mapping = {
        "Alone": "Single",
        "Absurd": "Single",
        "Yolo": "Single",
        "Widowed": "Widow"
    }

    df["Marital_Status"] = df[
        "Marital_Status"
    ].replace(marital_mapping)

    return df


def validate_customer_age(df):
    """
    Calculate age and remove unrealistic records.
    """

    df["Age"] = (
        ANALYSIS_YEAR -
        df["Year_Birth"]
    )

    invalid_age_condition = (
        (df["Age"] < 18) |
        (df["Age"] > 100) |
        (
            df["Year_Birth"] >
            ANALYSIS_YEAR
        )
    )

    invalid_age_count = int(
        invalid_age_condition.sum()
    )

    df = df.loc[
        ~invalid_age_condition
    ].copy()

    print(
        "Unrealistic Age Records Removed:",
        invalid_age_count
    )

    return df


def handle_outliers(df):
    """
    Cap Income and spending outliers using IQR.
    """

    for column in OUTLIER_COLUMNS:

        if column not in df.columns:
            continue

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_limit = q1 - (1.5 * iqr)
        upper_limit = q3 + (1.5 * iqr)

        if column.startswith("Mnt"):
            lower_limit = max(
                0,
                lower_limit
            )

        df[column] = df[column].clip(
            lower=lower_limit,
            upper=upper_limit
        )

    print("Outlier handling completed.")

    return df


def validate_cleaned_dataset(df):
    """
    Display final data-quality validation.
    """

    print("\nFinal Validation")
    print("-" * 40)

    print(
        "Missing Values:",
        int(df.isnull().sum().sum())
    )

    print(
        "Duplicate Rows:",
        int(df.duplicated().sum())
    )

    print(
        "Duplicate IDs:",
        int(df["ID"].duplicated().sum())
    )

    print(
        "Invalid Dates:",
        int(df["Dt_Customer"].isnull().sum())
    )

    invalid_ages = (
        (df["Age"] < 18) |
        (df["Age"] > 100)
    ).sum()

    print(
        "Invalid Ages:",
        int(invalid_ages)
    )


def save_cleaned_dataset(df):
    """
    Save the cleaned dataset.
    """

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    df = df.reset_index(drop=True)

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nExport completed successfully.")
    print("Final Shape:", df.shape)
    print("Saved To:", OUTPUT_FILE)


def main():
    """
    Execute the full preprocessing workflow.
    """

    df = load_dataset(INPUT_FILE)

    df = correct_data_types(df)

    df = handle_missing_values(df)

    df = remove_duplicates(df)

    df = convert_dates(df)

    df = standardize_categories(df)

    df = validate_customer_age(df)

    df = handle_outliers(df)

    validate_cleaned_dataset(df)

    save_cleaned_dataset(df)


if __name__ == "__main__":
    main()