# **Multimodal Stock Market Volatility Prediction Using LSTM and FinBERT**

## About the Project

This project explores stock market volatility prediction by combining historical market data with financial news.

It uses Long Short-Term Memory (LSTM) networks to learn temporal patterns from numerical market features and FinBERT to generate contextual embeddings from financial news headlines.

The objective is to investigate whether combining numerical market information with financial news representations can improve future volatility prediction compared with numerical-only approaches.

The experiments use historical Dow Jones Industrial Average (DJIA) market data and financial news headlines.

## Project Objectives

- Analyze historical stock market data.
- Calculate log returns and rolling volatility features.
- Extract financial news representations using FinBERT.
- Develop numerical-only and multimodal LSTM models.
- Compare different modelling approaches using evaluation metrics.
- Investigate the contribution of financial news embeddings to volatility prediction.

## Methodology

The project follows these main stages:

1. **Data Collection:** Collect historical DJIA market data and corresponding financial news headlines.
2. **Data Preprocessing:** Clean and align market data and news records by date.
3. **Feature Engineering:** Calculate log returns, rolling volatility and volume-related features.
4. **News Representation:** Generate 768-dimensional contextual embeddings using FinBERT.
5. **Sequence Preparation:** Construct sequences using a 10-day historical window.
6. **Model Training:** Train numerical-only and multimodal LSTM models.
7. **Evaluation:** Compare model predictions using MAE, MSE, RMSE and R².

### Numerical Features

The following five numerical features are used:

- Log Return
- 5-Day Rolling Volatility
- 10-Day Rolling Volatility
- 20-Day Rolling Volatility
- Volume Feature

### Multimodal Feature Representation

The multimodal model combines:

- 5 numerical market features.
- 768-dimensional FinBERT news embeddings.

This produces a combined feature representation of 773 dimensions per time step.

## Models Used

### 1. Mean Baseline

A simple baseline that predicts the arithmetic mean of the training-set volatility values for every test observation.

### 2. Numerical LSTM

Uses historical numerical market features to learn temporal patterns and predict future volatility.

### 3. Multimodal LSTM + FinBERT

Combines numerical market features with contextual financial news embeddings.

FinBERT extracts contextual representations from financial headlines, while the LSTM learns temporal patterns from the combined feature sequences.

### 4. Weighted Multimodal LSTM

An additional experiment that applies higher training weights to high-volatility observations to investigate whether emphasizing extreme volatility improves prediction performance.

## Model Architecture

| Component | Configuration |
|---|---|
| Numerical input features | 5 |
| FinBERT embedding dimensions | 768 |
| Multimodal input features | 773 |
| Sequence length | 10 |
| LSTM units | 64 |
| Dropout | 0.2 |
| Dense layer | 32 neurons |
| Output layer | 1 neuron |
| Optimizer | Adam |
| Loss function | Mean Squared Error |

## Model Performance

The models were evaluated on the test dataset containing 299 observations.

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Mean Baseline | 0.004184 | 0.000026 | 0.005059 | -0.185330 |
| Numerical LSTM | 0.003014 | 0.000022 | 0.004664 | -0.007537 |
| **Multimodal LSTM + FinBERT** | **0.002810** | **0.000019** | **0.004314** | **0.138346** |
| Weighted Multimodal LSTM | 0.003172 | 0.000023 | 0.004810 | -0.071310 |

### Results and Observations

- Multimodal LSTM + FinBERT achieved the lowest MAE and RMSE among the evaluated models.
- The multimodal model performed better than the numerical-only LSTM on all four reported metrics.
- The weighted multimodal experiment did not improve prediction performance.
- The multimodal model achieved a positive R² of approximately 0.138, indicating modest explanatory performance.
- The model captures some general volatility patterns but struggles with sudden market movements and extreme volatility spikes.

These findings suggest that financial news embeddings may provide additional predictive information. However, further validation is necessary before drawing strong conclusions about their general effectiveness.

## Visualizations

### 1. Actual vs Predicted Volatility

Compares actual five-day realized volatility with predictions from the Multimodal LSTM + FinBERT model.

![Actual vs Predicted Volatility](results/Actual%20vs%20Predicted%20Five-Day_realized_volatilityy.png)

### 2. Model Performance Comparison

Compares MAE and RMSE across the evaluated models.

![Model Performance Comparison](results/model_performance_compariison.png)

### 3. Training and Validation Loss

Shows the training and validation loss during model training.

![Training Loss](results/Training_Loss.png)

## Evaluation Metrics

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted values.
- **Mean Squared Error (MSE):** Measures the average squared prediction error.
- **Root Mean Squared Error (RMSE):** Measures prediction error while penalizing larger errors more heavily.
- **R-squared (R²):** Measures how much variation in the target variable is explained by the model relative to a mean baseline.

Lower MAE, MSE and RMSE values indicate better performance. Higher R² values generally indicate better explanatory performance.

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Hugging Face Transformers
- FinBERT
- Matplotlib
- yfinance
- Google Colab

## Project Structure

```text
multimodal_stock_analysis_prediction/
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── finbert.py
│   ├── models.py
│   ├── training.py
│   └── evaluation.py
│
├── artifacts/
│   └── finbert_embeddings.npy
│
├── results/
│   ├── model_metrics.csv
│   ├── model_performance.png
│   ├── actual_vs_predicted_volatility.png
│   └── Training_Loss.png
│
├── best_numerical_lstm.keras
├── best_multimodal_lstm.keras
├── Multi_Modal_Stock_prediction_.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Future Improvements

- Experiment with attention-based multimodal fusion.
- Explore Transformer-based time-series architectures.
- Investigate different financial news embedding strategies.
- Evaluate the model across different financial markets.
- Perform walk-forward validation and test on an untouched holdout dataset.
- Improve the prediction of extreme volatility events.
- Explore additional market indicators and financial features.

## Limitations

- The dataset covers a limited historical period.
- Financial market behaviour can change over time.
- Sudden volatility spikes remain difficult to predict.
- The test set has been used for multiple exploratory comparisons, so the reported results should not be considered an independent final validation.
- Further testing is required to establish generalization to unseen market conditions.

## Conclusion

This project investigates a multimodal approach to stock market volatility prediction using historical market features, LSTM networks and FinBERT embeddings.

Among the evaluated checkpoints, Multimodal LSTM + FinBERT achieved the best overall test metrics. The results provide an encouraging initial indication that combining financial news representations with numerical market information can be useful, although additional validation and experimentation are necessary.
