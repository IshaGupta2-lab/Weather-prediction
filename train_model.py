import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib



# Load dataset

data = pd.read_csv(
    "dataset/weather.csv"
)



# Input features

X = data[
    [
        "humidity",
        "pressure",
        "wind_speed",
        "rainfall"
    ]
]


# Target

y = data["temperature"]



# Split data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



# Create model

model = LinearRegression()



# Train

model.fit(
    X_train,
    y_train
)



# Accuracy

score = model.score(
    X_test,
    y_test
)


print(
    "Model Accuracy:",
    score
)



# Save model

joblib.dump(
    model,
    "weather_model.pkl"
)


print(
    "weather_model.pkl created successfully"
)