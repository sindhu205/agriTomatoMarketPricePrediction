
print("AGRICULTURAL MARKET PRICE PREDICTION")
print()
print("TOMATO PRICE PREDICTION USING PYTHON")
print()

print("1. IMPORT LIBRARIES")
print()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


print("2. GENERATE DATASET")
print()

np.random.seed(42)

dates = pd.date_range(start="2024-01-01", periods=365, freq="D")

price = (
    2000
    + np.arange(365) * 2
    + 400 * np.sin(2 * np.pi * np.arange(365) / 365)
    + np.random.normal(0, 150, 365)
)

df = pd.DataFrame({
    "Date": dates,
    "Market": "Coimbatore",
    "Commodity": "Tomato",
    "Modal_Price": price
})

print("FIRST FIVE ROWS")
print()
print(df.head())
print()

print("DATASET SHAPE")
print()
print(df.shape)
print()

print("DATASET INFORMATION")
print()
df.info()
print()

print("MISSING VALUES")
print()
print(df.isnull().sum())
print()

print("3. DATA PREPROCESSING")
print()

df["Date"] = pd.to_datetime(df["Date"])

df["Day"] = df["Date"].dt.day
df["Month"] = df["Date"].dt.month
df["Year"] = df["Date"].dt.year
df["DayOfYear"] = df["Date"].dt.dayofyear

print("DESCRIPTIVE STATISTICS")
print()
print(df["Modal_Price"].describe())
print()

print("04. EXPLORATORY DATA ANALYSIS")
print()

monthly_price = (
    df.groupby("Month")["Modal_Price"]
    .mean()
    .reset_index()
)

print("MONTHLY AVERAGE PRICE")
print()
print(monthly_price)
print()

print("5. DATA VISUALIZATION - 4 CHARTS IN ONE FRAME")
print()

sns.set_style("whitegrid")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

print("Chart 1: Scatter Plot")
print()

sns.scatterplot(
    data=df,
    x="Date",
    y="Modal_Price",
    ax=axes[0, 0]
)

axes[0, 0].set_title("Daily Tomato Price")
axes[0, 0].tick_params(axis="x", rotation=45)


print("Chart 2: Bar Plot")
print()

sns.barplot(
    data=monthly_price,
    x="Month",
    y="Modal_Price",
    ax=axes[0, 1]
)

axes[0, 1].set_title("Monthly Average Tomato Price")
axes[0, 1].set_xlabel("Month")
axes[0, 1].set_ylabel("Average Price")


print("Chart 3: Histogram")
print()

sns.histplot(
    data=df,
    x="Modal_Price",
    kde=True,
    ax=axes[1, 0]
)

axes[1, 0].set_title("Tomato Price Distribution")


print("Chart 4: Box Plot")
print()

sns.boxplot(
    data=df,
    x="Month",
    y="Modal_Price",
    ax=axes[1, 1]
)

axes[1, 1].set_title("Monthly Tomato Price Variation")

plt.tight_layout()
plt.show()


print("6. MOVING AVERAGE ANALYSIS")
print()

df["Moving_Average"] = (
    df["Modal_Price"].rolling(window=7).mean()
)

print("\nMOVING AVERAGE")
print(df[["Date", "Modal_Price", "Moving_Average"]].tail(10))


print("7. FEATURE ENGINEERING")
print()

df["Previous_Price"] = df["Modal_Price"].shift(1)

df["Previous_7Day_Avg"] = (
    df["Modal_Price"].shift(1).rolling(window=7).mean()
)

df = df.dropna().reset_index(drop=True)

features = [
    "Day",
    "Month",
    "Year",
    "DayOfYear",
    "Previous_Price",
    "Previous_7Day_Avg"
]

X = df[features]
y = df["Modal_Price"]


print("8. TRAIN TEST SPLIT")
print()

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]


print("9. MODEL TRAINING")
print()

model = LinearRegression()

model.fit(X_train, y_train)

print("MODEL TRAINING COMPLETED")
print()

print("10. PRICE PREDICTION")
print()

y_pred = model.predict(X_test)

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("ACTUAL VS PREDICTED PRICE")
print()
print(results.head(10))
print()


print("11. MODEL EVALUATION")
print()

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("MODEL EVALUATION")
print()

print("Mean Absolute Error:", mae)
print()
print("Mean Squared Error:", mse)
print()
print("Root Mean Squared Error:", rmse)
print()
print("R2 Score:", r2)
print()

print("12. ACTUAL VS PREDICTED PRICE VISUALIZATION")
print()

plt.figure(figsize=(12, 5))

sns.scatterplot(
    x=y_test.values,
    y=y_pred
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Tomato Price")

plt.tight_layout()
plt.show()


print("13. FUTURE 7 DAYS PRICE PREDICTION")
print()

future_predictions = []

recent_prices = df["Modal_Price"].tail(7).tolist()

last_date = df["Date"].max()

for i in range(1, 8):

    future_date = last_date + pd.Timedelta(days=i)

    previous_price = recent_prices[-1]

    previous_7day_avg = np.mean(recent_prices[-7:])

    future_features = pd.DataFrame([{
        "Day": future_date.day,
        "Month": future_date.month,
        "Year": future_date.year,
        "DayOfYear": future_date.dayofyear,
        "Previous_Price": previous_price,
        "Previous_7Day_Avg": previous_7day_avg
    }])

    predicted_price = model.predict(future_features)[0]

    future_predictions.append({
        "Date": future_date,
        "Predicted_Price": predicted_price
    })

    recent_prices.append(predicted_price)


print("14. DISPLAY FUTURE PREDICTIONS")
print()

future_df = pd.DataFrame(future_predictions)

print("NEXT 7 DAYS TOMATO PRICE PREDICTION")
print()

print(future_df)
print()

print("15. FUTURE PRICE VISUALIZATION")
print()

plt.figure(figsize=(12, 5))

sns.boxplot(
    data=future_df,
    x="Date",
    y="Predicted_Price"
)

plt.title("Next 7 Days Tomato Price Prediction")
plt.xlabel("Date")
plt.ylabel("Predicted Price")

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


print("16. FINAL RESULT")
print()

print("PROJECT COMPLETED SUCCESSFULLY")
print()
print("Commodity: Tomato")
print()
print("Market: Coimbatore")
print()
print("Algorithm: Linear Regression")
print()
print("Prediction Period: Next 7 Days")
print()