from pandas import read_csv

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


""" 
prepearing data section 
"""
encoder = LabelEncoder()
data = read_csv("datasets/Student_Performance.csv")

# encode True/False to 1/0
data["Extracurricular Activities"] = encoder.fit_transform(
    data["Extracurricular Activities"]
)
# Parameter
X = data.drop(columns="Performance Index")
# Target Variable
y = data["Performance Index"]

# split data for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)


"""
training LinearRegression model 
"""
model = LinearRegression()
model.fit(X_train, y_train)


"""
Model Informatio

"""
print(f"Model coef : {model.coef_}")
print(f"Model Intercept : {model.intercept_}")
"""
Evaluate Model 
"""

y_pred = model.predict(X_test)
r2 = r2_score(y_true=y_test, y_pred=y_pred)
mae = mean_absolute_error(y_true=y_test, y_pred=y_pred)


print(f"R2 Score : {r2}")
print(f"Mean Absolute Error : {mae}")
