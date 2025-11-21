# Importing necessary librairies

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import mean_absolute_percentage_error
import time
import numpy as np

# Opening the file
df = pd.read_csv("Data/energy_production_final.csv")


# Define our target
TARGET = 'production_total'

# Defining our x and y
X = df.drop(columns=[TARGET])
y = df[TARGET]

# Separating the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Separate the numerical and categorial columns
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X.select_dtypes(include=['object', 'bool']).columns

# Preprocess pipeline for numerical and categorical columns
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

print("The preprocessing is complete! 😄")
time.sleep(2)

# Now we create the complete pipeline with models

# Starting with Random Forest Regressor
model_rand_f = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Train the model using Random Forest Regressor
model_rand_f.fit(X_train, y_train)
y_pred_randf_test = model_rand_f.predict(X_test)
y_pred_randf_train = model_rand_f.predict(X_train)
print("The Random Forest model is trained! 😄")
time.sleep(2)
print("\n")
print(f"The Random Forest Test R² score is: {r2_score(y_test, y_pred_randf_test)}")
time.sleep(1)
print("\n")
print(f"The Random Forest Train R² score is: {r2_score(y_train, y_pred_randf_train)}")
time.sleep(1)
print("\n")
print(f"The random forest percentage error is: {mean_absolute_percentage_error(y_test, y_pred_randf_test)}")
time.sleep(1)
print("\n")
print("Your R² score is too close to 1, you are probably overfitting! 😰")
time.sleep(1)
print("Let's try a Linear Regression model instead! 🚀")
time.sleep(2)

# Moving on to Linear Regression
model_lin_reg = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# Train the model, again with Linear Regression
model_lin_reg.fit(X_train, y_train)
y_pred_lin_test = model_lin_reg.predict(X_test)
y_pred_lin_train = model_lin_reg.predict(X_train)
print("The Linear Regression model is trained! 😄")
time.sleep(2)
print("\n")
print(f"The linear regression Test R² score is: {r2_score(y_test, y_pred_lin_test)}")
time.sleep(1)
print("\n")
print(f"The linear regression Train R² score is: {r2_score(y_train, y_pred_lin_train)}")
time.sleep(1)
print("\n")
print(f"The linear regression percentage error is: {mean_absolute_percentage_error(y_test, y_pred_lin_test)}")
time.sleep(1)
print("Your R² score is 1, you are overfitting again! 😰")
time.sleep(1)
print("Let's try a Gradient Boosting Regressor model instead! 🚀")
time.sleep(2)

# Now moving to Gradient Boosting Regression
model_gbr = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', GradientBoostingRegressor(n_estimators=100, random_state=42))
])
# Train the model one more time
model_gbr.fit(X_train, y_train)
y_pred_gbr_test = model_gbr.predict(X_test)
y_pred_gbr_train = model_gbr.predict(X_train)
print("The Gradient Boosting Regressor model is trained! 😄")
time.sleep(2)
print("\n")
print(f"The Gradient Boosting Regressor Test R² score is: {r2_score(y_test, y_pred_gbr_test)}")
time.sleep(1)
print("\n")
print(f"The Gradient Boosting Regressor Train R² score is: {r2_score(y_train, y_pred_gbr_train)}")
time.sleep(1)
print("\n")
print(f"The Gradient Boosting percentage error is: {mean_absolute_percentage_error(y_test, y_pred_gbr_test)}")
time.sleep(1)
print("\n")
print("Your R² score is close to 1, you are probably overfitting again! 😰")
time.sleep(1)
print("Let's try a K-Neighbors Regressor model instead! 🚀")
time.sleep(1)

# Finally moving to KNN Regression
model_knn = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', KNeighborsRegressor(n_neighbors=5))
])
# Train the model one last time (Hopefully)
model_knn.fit(X_train, y_train)
y_pred_knn_test = model_knn.predict(X_test)
y_pred_knn_train = model_knn.predict(X_train)
print("The K-Neighbors Regressor model is trained! 😄")
time.sleep(2)
print("\n")
print(f"The K-Neighbors Regressor Test R² score is: {r2_score(y_test, y_pred_knn_test)}")
time.sleep(1)
print("\n")
print(f"The K-Neighbors Regressor Train R² score is: {r2_score(y_train, y_pred_knn_train)}")
time.sleep(1)
print("\n")
print(f"The K-Neighbors mean absolute percentage error is: {mean_absolute_percentage_error(y_test, y_pred_knn_test)}")
time.sleep(1)
print("\n")
print("This model is close to perfect!")
time.sleep(1)
print("\n")
print("Why this model is perfect and not overfitting you ask?")
time.sleep(1)
print("\n")
print("The train r2 score and test r2 score are very close which means they are not overfitting.")
time.sleep(1)
print("\n")
print("Here's a side by side comparison between the four training models:")
time.sleep(2)
print("\n")
print(f"Random Forest Regressor -> Test R²: {r2_score(y_test, y_pred_randf_test)}, Train R²: {r2_score(y_train, y_pred_randf_train)} , MAPE: {mean_absolute_percentage_error(y_test, y_pred_randf_test)}")
print("\n")
print(f"Linear Regression -> Test R²: {r2_score(y_test, y_pred_lin_test)}, Train R²: {r2_score(y_train, y_pred_lin_train)}, MAPE: {mean_absolute_percentage_error(y_test, y_pred_lin_test)}")
print("\n")
print(f"Gradient Boosting Regressor -> Test R²: {r2_score(y_test, y_pred_gbr_test)}, Train R²: {r2_score(y_train, y_pred_gbr_train)}, MAPE: {mean_absolute_percentage_error(y_test, y_pred_gbr_test)}")
print("\n")
print(f"KNeighbors Regressor -> Test R²: {r2_score(y_test, y_pred_knn_test)}, Train R²: {r2_score(y_train, y_pred_knn_train)}, MAPE: {mean_absolute_percentage_error(y_test, y_pred_knn_test)}")



print("Here is the production total per year from 2014 to 2024:")

yrs = df.groupby('Year')['production_total'].sum().reset_index()
print(yrs)

print("Now it's time to predict the total production for the year 2025.")

X1 = yrs[['Year']]
y1 = yrs['production_total']

X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.2, random_state=42)

preprocessor1 = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['Year'])
])

model_knn1 = Pipeline(steps=[
    ('preprocessor', preprocessor1),
    ('regressor', KNeighborsRegressor(n_neighbors=5))
])

year25 = pd.DataFrame({'Year': [2025]})

model_knn1.fit(X1_train, y1_train)
preds = model_knn1.predict(year25)
print(f"Predicted total production for 2025 is: {preds}")

