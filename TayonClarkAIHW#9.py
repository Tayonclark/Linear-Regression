import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import  train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

car_details = pd.read_csv('CAR DETAILS FROM CAR DEKHO.csv')
print("First Five Rows of Data")
print(car_details.head())
print("\nDataset Info:")
print(car_details.info())

cd = car_details.drop(columns=["name"])
cd = pd.get_dummies(
    cd,
    columns=["fuel", "seller_type", "transmission", "owner"],
    drop_first = True,
)

A = cd.drop(columns=["selling_price"])
B = cd["selling_price"]
A_train, A_test, B_train, B_test = train_test_split(
    A, B,
    test_size= 0.30,
    random_state=50
)

model_cd = LinearRegression()
model_cd.fit(A_train, B_train)

Model_pred = model_cd.predict(A_test)

Mean_s_error = mean_squared_error(B_test, Model_pred)
Mean_a_error = mean_absolute_error(B_test, Model_pred)
sqrt = np.sqrt(Mean_s_error)
r_score= r2_score(B_test, Model_pred)

print("\n Model Error")
print(f"mean Squared Error: {Mean_s_error:,.2f}")
print(f"mean Absolute Error: {Mean_a_error:,.2f}")
print(f"R mean Squared Error: {sqrt:,.2f}")
print(f"Rsqrt: {r_score:,.2f}")

