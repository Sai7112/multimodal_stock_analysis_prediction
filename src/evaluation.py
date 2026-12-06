import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from sklearn.metrics import mean_absolute_error, mean_squared_error


# Generate predictions from both models
def generate_predictions(
    baseline_model,
    multimodal_model,
    X_num_test,
    X_text_test,
    target_scaler,
    y_test_scaled,
    sequence_dates,
    test_mask
):
    baseline_model.eval()
    multimodal_model.eval()

    with torch.inference_mode():

        raw_baseline_pred = (
            baseline_model(X_num_test).cpu().numpy()
        )

        raw_multimodal_pred = (
            multimodal_model(
                X_num_test,
                X_text_test
            ).cpu().numpy()
        )

    # Convert predictions back to original scale
    y_test_actual = target_scaler.inverse_transform(
        y_test_scaled.reshape(-1, 1)
    ).ravel()

    baseline_pred = target_scaler.inverse_transform(
        raw_baseline_pred.reshape(-1, 1)
    ).ravel()

    multimodal_pred = target_scaler.inverse_transform(
        raw_multimodal_pred.reshape(-1, 1)
    ).ravel()

    test_dates = pd.to_datetime(
        sequence_dates[test_mask]
    )

    return (
        y_test_actual,
        baseline_pred,
        multimodal_pred,
        test_dates
    )


# Calculate MAE and RMSE
def calculate_metrics(
    y_test_actual,
    baseline_pred,
    multimodal_pred,
    historical_vol_pred
):

    baseline_results = {
        "MAE": mean_absolute_error(
            y_test_actual,
            baseline_pred
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                y_test_actual,
                baseline_pred
            )
        )
    }

    multimodal_results = {
        "MAE": mean_absolute_error(
            y_test_actual,
            multimodal_pred
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                y_test_actual,
                multimodal_pred
            )
        )
    }

    results = pd.DataFrame(
        [baseline_results, multimodal_results],
        index=[
            "Numerical LSTM Baseline",
            "Multimodal LSTM + FinBERT"
        ]
    )

    # Check historical baseline alignment
    if len(historical_vol_pred) != len(y_test_actual):
        raise ValueError(
            "Historical baseline and test targets "
            "have different lengths."
        )

    historical_results = {
        "MAE": mean_absolute_error(
            y_test_actual,
            historical_vol_pred
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                y_test_actual,
                historical_vol_pred
            )
        )
    }

    comparison = pd.concat([
        results,
        pd.DataFrame(
            [historical_results],
            index=["Historical Volatility Baseline"]
        )
    ])

    return comparison


# Plot actual vs predicted volatility
def plot_predictions(
    test_dates,
    y_test_actual,
    baseline_pred,
    multimodal_pred
):

    plt.figure(figsize=(14, 5))

    plt.plot(
        test_dates,
        y_test_actual,
        label="Actual volatility",
        color="black",
        alpha=0.6
    )

    plt.plot(
        test_dates,
        baseline_pred,
        label="Numerical LSTM",
        alpha=0.8
    )

    plt.plot(
        test_dates,
        multimodal_pred,
        label="Multimodal LSTM + FinBERT",
        alpha=0.8
    )

    plt.title("DJIA Five-Day Volatility Prediction")
    plt.xlabel("Date")
    plt.ylabel("Realized volatility")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# Plot model performance comparison
def plot_model_comparison(comparison):

    comparison[["MAE", "RMSE"]].plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("Model Performance Comparison")
    plt.xlabel("Models")
    plt.ylabel("Error Metric Value")

    plt.xticks(rotation=15)
    plt.legend(title="Metrics")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


# Plot training loss
def plot_training_loss(
    baseline_losses,
    multimodal_losses
):

    plt.figure(figsize=(10, 6))

    plt.plot(
        range(1, len(baseline_losses) + 1),
        baseline_losses,
        label="Numerical LSTM"
    )

    plt.plot(
        range(1, len(multimodal_losses) + 1),
        multimodal_losses,
        label="Multimodal LSTM + FinBERT"
    )

    plt.title("Training Loss Comparison")
    plt.xlabel("Epochs")
    plt.ylabel("Training Loss (MSE)")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
