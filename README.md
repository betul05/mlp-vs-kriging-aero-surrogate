# MLP vs. Ordinary Kriging for Aerodynamic Surrogate Modeling

A small learning project comparing Multi-Layer Perceptron (MLP) and Ordinary Kriging for predicting a synthetic aerodynamic coefficient (CL).

## Project Overview

The aim of this project is to explore two surrogate modeling approaches and compare their prediction performance on a synthetic aerodynamic dataset.

The input features are:
- Angle of Attack (AoA)
- Mach number
- Reynolds number

The target variable is the synthetic lift coefficient (CL).

## Methods

### Multi-Layer Perceptron (MLP)
A neural network with two hidden layers, each containing 16 neurons, was trained using TensorFlow/Keras.

### Ordinary Kriging
Ordinary Kriging was implemented using PyKrige with a spherical variogram model. In addition to predictions, the model provides prediction variance as an uncertainty estimate.

## Dataset

The dataset was synthetically generated for educational and experimentation purposes.

**It does not contain real experimental, CFD, wind tunnel, or aircraft data. The values are artificial and should not be interpreted as physically validated aerodynamic results.**

## Evaluation

Both models were evaluated using the same training, validation, and test split.

Metrics:
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R-squared (R²)

Plots include model predictions, MLP training/validation loss, and Kriging prediction variance.

## Technologies

Python, NumPy, Pandas, Matplotlib, Scikit-learn, TensorFlow/Keras, PyKrige.

## Purpose

This project was created as a learning exercise to understand surrogate modeling, neural networks, Kriging, data preprocessing, model evaluation, and uncertainty estimation.

## Disclaimer

This is an educational project using synthetic data. It is not intended for real aerodynamic analysis or engineering applications.
