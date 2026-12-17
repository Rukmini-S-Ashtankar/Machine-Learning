import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

df = pd.read_csv('stock_data.csv')

df['Prev_Price'] = df['Price'].shift(1)
df = df.dropna()

X = df[['Prev_Price']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred):.2f}")

last_price = df['Price'].iloc[-1]
next_day = model.predict([[last_price]])
print(f"Last Price: ${last_price:.2f}")
print(f"Predicted Next Day Price: ${next_day[0]:.2f}")

plt.figure(figsize=(10, 5))
plt.plot(df['Day'], df['Price'], label='Actual Price', color='blue')
plt.plot(df['Day'].iloc[len(X_train):], y_pred, label='Predicted Price', color='red', linestyle='--')
plt.title('Stock Price Prediction')
plt.xlabel('Day')
plt.ylabel('Price ($)')
plt.legend()
plt.grid(True)
plt.savefig('stock_prediction.png')
plt.show()
