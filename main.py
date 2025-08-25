# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Step 1: Create a small dataset (features = Size & Rooms, target = Price)
data = {
    'Size': [650, 800, 1200, 1500, 2000, 2300, 3000],   # square feet
    'Rooms': [1, 2, 2, 3, 3, 4, 5],
    'Price': [150000, 200000, 250000, 320000, 400000, 450000, 600000]  # in $
}
df = pd.DataFrame(data)

# Step 2: Define inputs (X) and output (y)
X = df[['Size', 'Rooms']]   # features
y = df['Price']             # target

# Step 3: Split dataset into train (80%) and test (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Test the model
predictions = model.predict(X_test)

print("Predicted Prices:", predictions)
print("Actual Prices:", y_test.values)

# Step 6: Try predicting a new house
new_house = pd.DataFrame([[1800, 3]], columns=['Size', 'Rooms'])
print("Predicted price for new house:", model.predict(new_house)[0])
