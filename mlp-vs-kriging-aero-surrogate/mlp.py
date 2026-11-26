import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

#3 inputs -> 2 hidden layers -> 1 output
#Hidden Layer1 :Dense(16, activation="reLU)
#Hidden Layer2 :Dense(16, activation="reLU)

# Set random seeds to make the experiment reproducible.
np.random.seed(42)
tf.keras.utils.set_random_seed(42)

df = pd.read_csv("synthetic_aero_demo_dataset.csv")

print("\n--- Dataset Information ---")
df.info()
print("Missing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()
print(df.describe())

# Input features
X = df[["AoA_deg", "Mach", "Re_1e6"]].values

# Target variables
Y = df["CL_synthetic"].values

# Split dataset
X_train, X_temp, Y_train, Y_temp = train_test_split(X, Y, test_size=0.30, random_state=42)
X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.50, random_state=42)
print("Train:", len(X_train), "| Validation:", len(X_val), "| Test:", len(X_test))

scaler = StandardScaler()

X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# The mean and standard deviation after scaling.
print("\nTraining mean after scaling:", X_train_s.mean(axis=0))
print("Training std after scaling:", X_train_s.std(axis=0))

# Build Network
mlp = tf.keras.Sequential([tf.keras.layers.Input(shape=(3,)),
                           tf.keras.layers.Dense(16, activation="relu", name="hidden_layer1"),
                           tf.keras.layers.Dense(16, activation="relu", name="Hidden_layer2"),
                           tf.keras.layers.Dense(1, activation="linear", name="output_layer")])

# Display the model architecture
mlp.summary()

# Compile the model
mlp.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

# Train the model
history = mlp.fit(X_train_s, 
                  Y_train, 
                  validation_data=(X_val_s, Y_val), 
                  epochs=150, 
                  batch_size=32, 
                  verbose=0)
print("\nTraining complete.")

plt.figure(figsize=(8,5))
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("MLP Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.show()

# Generate predictions for the test data.
Y_pred = mlp.predict(X_test_s, verbose=0).flatten()

# Calculate evaluation metrics.
test_mse = mean_squared_error(Y_test, Y_pred)
test_rmse = np.sqrt(test_mse)
test_mae = mean_absolute_error(Y_test, Y_pred)
test_r2 = r2_score(Y_test, Y_pred)

print("\n--- Test Performance ---")
print(f"Test MSE:  {test_mse:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")
print(f"Test MAE:  {test_mae:.4f}")
print(f"Test R2:   {test_r2:.4f}")

plt.figure(figsize=(8, 5))
plt.plot(Y_test, label="Target")
plt.plot(Y_pred, label="Prediction")
plt.xlabel("Actual CL")
plt.ylabel("Predicted CL")
plt.title("MLP Actual vs Predicted CL")
plt.legend()
plt.grid(True)
plt.show()




