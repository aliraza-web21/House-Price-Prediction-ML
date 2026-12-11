from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
df = pd.read_csv("Housing_Preprocessed.csv")
model = LinearRegression()
X = df.drop("price", axis=1)
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model.fit(X_train,y_train)
area = int(input("Enter Area: "))
bedrooms = int(input("Enter Bedrooms: "))
bathrooms = int(input("Enter Bathrooms: "))
stories = int(input("Enter Stories: "))
mainroad = int(input("Mainroad (1=Yes, 0=No): "))
guestroom = int(input("Guestroom (1=Yes, 0=No): "))
basement = int(input("Basement (1=Yes, 0=No): "))
hotwaterheating = int(input("Hotwaterheating (1=Yes, 0=No): "))
airconditioning = int(input("Airconditioning (1=Yes, 0=No): "))
parking = int(input("Enter Parking: "))
prefarea = int(input("Preferred Area (1=Yes, 0=No): "))
furnished = int(input("Furnished (1=Yes, 0=No): "))
semi_furnished = int(input("Semi-furnished (1=Yes, 0=No): "))
unfurnished = int(input("Unfurnished (1=Yes, 0=No): "))

input_data = pd.DataFrame([{
    "area": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "stories": stories,
    "mainroad": mainroad,
    "guestroom": guestroom,
    "basement": basement,
    "hotwaterheating": hotwaterheating,
    "airconditioning": airconditioning,
    "parking": parking,
    "prefarea": prefarea,
   "furnished": furnished,
    "semi-furnished": semi_furnished,
    "unfurnished": unfurnished
}])

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

print("Predicted House Price:", y_pred[0])

