import numpy as np
import pandas as pd

np.random.seed(42)
days = 200
price = 100
prices = []

for i in range(days):
    price += np.random.randn() * 2 + 0.3
    prices.append(price)

df = pd.DataFrame({'Day': range(1, days+1), 'Price': prices})
df.to_csv('stock_data.csv', index=False)
print("stock_data.csv created!")
print(df.head())
