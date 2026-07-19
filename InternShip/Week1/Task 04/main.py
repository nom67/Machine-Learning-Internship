import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("housing.csv")
print(df.head())
print(df.shape)
print(df.columns)
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.describe())
df["total_bedrooms"] = df["total_bedrooms"].fillna(
    df["total_bedrooms"].median()
)
print(df.isnull().sum())
df.hist(figsize=(15,10), bins=30)

plt.tight_layout()

plt.show()

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(10,8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.show()

plt.figure(figsize=(8,6))

sns.scatterplot(
    data=df,
    x="median_income",
    y="median_house_value"
)

plt.show()

plt.figure(figsize=(15,6))

sns.boxplot(data=numeric_df)

plt.xticks(rotation=45)

plt.show()

plt.figure(figsize=(8,5))

sns.histplot(
    df["median_house_value"],
    kde=True
)

plt.show()

df = pd.get_dummies(
    df,
    columns=["ocean_proximity"],
    drop_first=True
)

X = df.drop("median_house_value", axis=1)

y = df["median_house_value"]

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

from sklearn.linear_model import LinearRegression

 
linear_model = LinearRegression()

 
linear_model.fit(X_train_scaled, y_train)

 
linear_pred = linear_model.predict(X_test_scaled)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

poly_model = Pipeline([
    ("poly", PolynomialFeatures(degree=2)),
    ("scaler", StandardScaler()),
    ("linear", LinearRegression())
])

poly_model.fit(X_train, y_train)

poly_pred = poly_model.predict(X_test)

from sklearn.linear_model import Ridge

ridge_model = Ridge(alpha=1.0)

ridge_model.fit(X_train_scaled, y_train)

ridge_pred = ridge_model.predict(X_test_scaled)

from sklearn.linear_model import Lasso

lasso_model = Lasso(alpha=0.1)

lasso_model.fit(X_train_scaled, y_train)

lasso_pred = lasso_model.predict(X_test_scaled)

from sklearn.linear_model import ElasticNet

elastic_model = ElasticNet(alpha=0.1, l1_ratio=0.5)

elastic_model.fit(X_train_scaled, y_train)

elastic_pred = elastic_model.predict(X_test_scaled)

from sklearn.tree import DecisionTreeRegressor

tree_model = DecisionTreeRegressor(
    random_state=42
)

tree_model.fit(X_train, y_train)

tree_pred = tree_model.predict(X_test)

from sklearn.ensemble import RandomForestRegressor

forest_model = RandomForestRegressor (
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
)

forest_model.fit(X_train, y_train)

forest_pred = forest_model.predict(X_test)

from sklearn.ensemble import GradientBoostingRegressor

gb_model = GradientBoostingRegressor(
    random_state=42
)

gb_model.fit(X_train, y_train)

gb_pred = gb_model.predict(X_test)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

def evaluate_model(model_name, y_true, y_pred):
    
    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_true, y_pred)

    mape = mean_absolute_percentage_error(y_true, y_pred)

    n = len(y_true)

    p = X.shape[1]

    adjusted_r2 = 1 - ((1-r2)*(n-1)/(n-p-1))

    return [
        model_name,
        mae,
        mse,
        rmse,
        r2,
        adjusted_r2,
        mape
    ]

results = []

results.append(evaluate_model("Linear Regression", y_test, linear_pred))
results.append(evaluate_model("Polynomial Regression", y_test, poly_pred))
results.append(evaluate_model("Ridge Regression", y_test, ridge_pred))
results.append(evaluate_model("Lasso Regression", y_test, lasso_pred))
results.append(evaluate_model("Elastic Net", y_test, elastic_pred))
results.append(evaluate_model("Decision Tree", y_test, tree_pred))
results.append(evaluate_model("Random Forest", y_test, forest_pred))
results.append(evaluate_model("Gradient Boosting", y_test, gb_pred))

comparison = pd.DataFrame(
    results,
    columns=[
        "Model",
        "MAE",
        "MSE",
        "RMSE",
        "R2",
        "Adjusted R2",
        "MAPE"
    ]
)

print(comparison)

from sklearn.model_selection import cross_val_score

models = {
    "Linear": LinearRegression(),
    "Ridge": Ridge(alpha=1),
    "Lasso": Lasso(alpha=0.1),
    "ElasticNet": ElasticNet(alpha=0.1),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    )
}

cv_results = []

for name, model in models.items():

    if name in ["Linear","Ridge","Lasso","ElasticNet"]:

        scores = cross_val_score(
            model,
            X_train_scaled,
            y_train,
            cv=5,
            scoring="r2"
        )

    else:

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=5,
            scoring="r2"
        )

    cv_results.append([
        name,
        scores.mean(),
        scores.std()
    ])


cv_df = pd.DataFrame(
    cv_results,
    columns=[
        "Model",
        "Mean CV Score",
        "Std Dev"
    ]
)

print(cv_df)

from sklearn.model_selection import RepeatedKFold

rkf = RepeatedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

repeated_results = []

for name, model in models.items():

    if name in ["Linear","Ridge","Lasso","ElasticNet"]:

        scores = cross_val_score(
            model,
            X_train_scaled,
            y_train,
            cv=rkf,
            scoring="r2"
        )

    else:

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=rkf,
            scoring="r2"
        )

    repeated_results.append([
        name,
        scores.mean(),
        scores.std()
    ])

repeated_df = pd.DataFrame(
    repeated_results,
    columns=[
        "Model",
        "Repeated CV Mean",
        "Repeated CV Std"
    ]
)

print(repeated_df)

residuals = y_test - forest_pred

plt.figure(figsize=(8,6))

plt.scatter(
    forest_pred,
    residuals
)

plt.axhline(
    0,
    color="red"
)

plt.xlabel("Predicted Values")

plt.ylabel("Residuals")

plt.title("Residual Plot")

plt.show()

plt.figure(figsize=(8,6))

sns.histplot(
    residuals,
    kde=True
)

plt.title("Residual Distribution")

plt.show()

from sklearn.model_selection import learning_curve

train_sizes,train_scores,test_scores = learning_curve(

RandomForestRegressor(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
),

X,

y,

cv=5,

scoring="r2"

)

train_mean = train_scores.mean(axis=1)

test_mean = test_scores.mean(axis=1)


plt.figure(figsize=(8,6))

plt.plot(
    train_sizes,
    train_mean,
    label="Training Score"
)

plt.plot(
    train_sizes,
    test_mean,
    label="Validation Score"
)

plt.xlabel("Training Samples")

plt.ylabel("R2 Score")

plt.title("Learning Curve")

plt.legend()

plt.show()

importance = pd.DataFrame({

"Feature":X.columns,

"Importance":forest_model.feature_importances_

})

importance = importance.sort_values(
by="Importance",
ascending=False
)

print(importance)

importance = importance.sort_values(
by="Importance",
ascending=False
)

print(importance)

plt.figure(figsize=(10,6))

sns.barplot(
data=importance,
x="Importance",
y="Feature"
)

plt.title("Feature Importance")

plt.show()

from statsmodels.stats.outliers_influence import variance_inflation_factor


X_vif = X.astype(float)

vif = pd.DataFrame()

vif["Feature"] = X_vif.columns

vif["VIF"] = [
    variance_inflation_factor(X_vif.values, i)
    for i in range(X_vif.shape[1])
]

print("\nVariance Inflation Factor (VIF):")
print(vif)

plt.figure(figsize=(10,6))

sns.barplot(
    data=comparison,
    x="Model",
    y="R2"
)

plt.xticks(rotation=45)

plt.title("Model Comparison (R² Score)")

plt.show()

best = comparison.sort_values(
    by="R2",
    ascending=False
)

print(best)