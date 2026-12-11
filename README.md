# Multimodal Stock Market Volatility Prediction Using LSTM and FinBERT

## About the Project

This project investigates stock market volatility prediction by combining historical financial market data with financial news headlines.

It uses Long Short-Term Memory (LSTM) networks to learn temporal patterns from numerical market features and FinBERT to generate contextual embeddings from financial news.

The objective is to investigate whether combining numerical market information with financial news representations can improve future volatility prediction compared with numerical-only approaches.

The experiments use historical Dow Jones Industrial Average (DJIA) market data and corresponding financial news headlines.

## Project Objectives

- Analyze historical stock market data.
- Calculate log returns and rolling volatility features.
- Extract contextual financial news representations using FinBERT.
- Develop numerical-only and multimodal LSTM models.
- Predict five-day realized volatility.
- Compare model performance using MAE and RMSE.
- Investigate the contribution of financial news embeddings to volatility prediction.

## Dataset Sources

The project uses two data sources:

1. **Historical DJIA market data:** Downloaded using Yahoo Finance through the `yfinance` library.
2. **Financial news headlines:** [Daily News for Stock Market Prediction dataset](https://github.com/ShravanChintha/Stock-Market-prediction-using-daily-news-headlines).

The market data and financial news records are aligned by date.

## Methodology

The project follows these main stages:

1. **Data Collection:** Collect historical DJIA market data and financial news headlines.
2. **Data Preprocessing:** Clean and align market data and news records by date.
3. **Feature Engineering:** Calculate log returns, rolling volatility and volume-related features.
4. **News Representation:** Generate 768-dimensional contextual embeddings using FinBERT.
5. **Sequence Preparation:** Construct sequences using a 20-day historical window.
6. **Data Splitting:** Divide the dataset chronologically into training and testing sets.
7. **Model Training:** Train numerical-only and multimodal LSTM models.
8. **Evaluation:** Compare predictions using MAE and RMSE.

## Dataset and Features

### Numerical Features

The following five numerical features are used:

- Log Return
- 5-Day Rolling Volatility
- 10-Day Rolling Volatility
- 20-Day Rolling Volatility
- Volume Feature

### Target Variable

The target variable is five-day realized volatility, calculated using the next five daily log returns.

### Financial News Representation

FinBERT converts financial news headlines into contextual embeddings.

- Model: `ProsusAI/finbert`
- Embedding dimension: 768
- Representation: CLS token embedding

### Multimodal Input

The multimodal model combines:

- 5 numerical market features
- 768-dimensional FinBERT news embeddings

The numerical and textual representations are processed through separate branches before being combined in the multimodal architecture.

## Models Used

### 1. Numerical LSTM

- Uses historical numerical market features.
- Learns temporal patterns through an LSTM network.
- Predicts future volatility using numerical information only.

### 2. Multimodal LSTM + FinBERT

- Combines numerical market features with financial news embeddings.
- Uses an LSTM branch for numerical time-series information.
- Uses a dense neural network branch for FinBERT embeddings.
- Combines both representations through a fusion network to predict volatility.

### 3. Historical Volatility Baseline

- Uses historical volatility as a reference prediction.
- Provides a simple benchmark for evaluating the trained models.

## Model Architecture

| Component | Configuration |
|---|---|
| Numerical input features | 5 |
| FinBERT embedding dimensions | 768 |
| Sequence length | 20 days |
| Numerical LSTM hidden units | 32 |
| Text projection layer | 64 neurons |
| Fusion layer | 32 neurons |
| Dropout | 0.2 |
| Output layer | 1 neuron |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Mean Squared Error |
| Training epochs | 30 |
| Batch size | 32 |

## Experimental Results

The dataset was divided chronologically into training and testing sets.

The final test dataset contains **398 observations**.

### Model Performance

| Model | MAE | RMSE |
|---|---:|---:|
| Numerical LSTM | **0.002750** | **0.004111** |
| Multimodal LSTM + FinBERT | 0.002996 | 0.004309 |
| Historical Volatility Baseline | 0.003374 | 0.004660 |

### Results and Observations

- The Numerical LSTM achieved the lowest MAE and RMSE.
- The Multimodal LSTM + FinBERT outperformed the historical volatility baseline.
- The multimodal model did not outperform the numerical-only LSTM on the test dataset.
- The multimodal model achieved lower training loss, but its test performance was slightly worse than the numerical-only model.
- Both trained models showed difficulty capturing sudden volatility spikes.

These findings indicate that incorporating financial news embeddings is a promising approach to investigate, but the current experiment does not demonstrate an improvement over the numerical-only LSTM.

Further experiments and validation are necessary to understand the contribution of financial news information.

## Visualizations

### 1. Actual vs Predicted Volatility

Compares actual five-day realized volatility with predictions from the numerical LSTM and multimodal LSTM models.

![Actual vs Predicted Volatility](results/Actual%20vs%20Predicted%20Five-Day_realized_volatilityy.png)

### 2. Model Performance Comparison

Compares MAE and RMSE across the three evaluated approaches.

![Model Performance Comparison](results/model_performance_compariison.png)

### 3. Training Loss Comparison

Shows the training loss of the numerical LSTM and multimodal LSTM models across training epochs.

![Training Loss Comparison](results/Training_Loss.png)

## Evaluation Metrics

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted values.
- **Root Mean Squared Error (RMSE):** Measures prediction error while penalizing larger errors more heavily.

Lower MAE and RMSE values indicate better prediction performance.

## Technologies Used

- Python
- PyTorch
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
├── results/
│   ├── Actual vs Predicted Five-Day_realized_volatilityy.png
│   ├── model_performance_compariison.png
│   └── Training_Loss.png
│
├── Multi_Modal_Stock_prediction_.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/SAI7112/multimodal_stock_analysis_prediction.git
```

Navigate to the project directory:

```bash
cd multimodal_stock_analysis_prediction
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

1. Open the repository's `Multi_Modal_Stock_prediction_.ipynb` notebook.
2. Launch it using Google Colab or Jupyter Notebook.
3. Install the required dependencies if they are not already installed.
4. Execute the notebook cells in their intended order.
5. The pipeline performs data preprocessing, feature engineering, FinBERT embedding generation, model training and evaluation.

The first FinBERT execution requires downloading the pretrained model. Generated embeddings can be cached for subsequent runs.

## Future Improvements

- Experiment with attention-based multimodal fusion.
- Explore Transformer-based time-series architectures.
- Investigate alternative financial news embedding strategies.
- Evaluate the model across different financial markets.
- Perform walk-forward validation.
- Improve prediction performance during extreme volatility events.
- Explore additional technical indicators and financial features.
- Investigate strategies
