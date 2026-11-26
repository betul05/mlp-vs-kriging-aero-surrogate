import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pykrige.ok3d import OrdinaryKriging3D
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv("synthetic_aero_demo_dataset.csv")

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

# Create Ordinary Kriging model
OK = OrdinaryKriging3D(X_train_s[:,0],
                       X_train_s[:,1],
                       X_train_s[:,2],
                       Y_train,
                       variogram_model= "spherical",
                       verbose=False,
                       enable_plotting=False
                       )

# Predict CL for test data
Y_pred, variance = OK.execute("points",
                              X_test_s[:,0],
                              X_test_s[:,1],
                              X_test_s[:,2]
                              )

# Convert predictions to NumPy array
Y_pred = np.array(Y_pred).flatten()
variance = np.array(variance).flatten()

# Calculate prediction standard deviation
std = np.sqrt(np.maximum(variance, 0))

# Calculate performance metrics
test_mse = mean_squared_error(Y_test, Y_pred)
test_rmse = np.sqrt(test_mse)
test_mae = mean_absolute_error(Y_test, Y_pred)
test_r2 = r2_score(Y_test, Y_pred)

print("\n--- Ordinary Kriging Test Performance ---")
print(f"MSE:  {test_mse:.4f}")
print(f"RMSE: {test_rmse:.4f}")
print(f"MAE:  {test_mae:.4f}")
print(f"R2:   {test_r2:.4f}")

# Print predictions and uncertainty
results = pd.DataFrame({
    "Target": Y_test,
    "Prediction": Y_pred,
    "Variance": variance,
    "Std": std
})
print(results.round(4))

# Plot Target and Prediction
plt.figure(figsize=(8, 5))
plt.plot(Y_test, label="Target")
plt.plot(Y_pred, label="Prediction")
plt.xlabel("Actual Target")
plt.ylabel("Predicted CL")
plt.title("Ordinary Kriging: Target vs Prediction")
plt.legend()
plt.grid(True)
plt.show()

