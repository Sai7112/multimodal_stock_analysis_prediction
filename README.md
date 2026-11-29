**# Multimodal Stock Market Volatility Prediction**

**## About the Project**

This project aims to predict stock market volatility by combining historical market data with financial news. I used an LSTM model to learn patterns from numerical market data and FinBERT to extract meaningful information from financial news.

The idea behind this project is to explore whether combining market data and financial news can provide useful information for forecasting future market volatility.

**## What I Did**

- Collected and processed historical stock market data.
- Created features such as log returns and rolling volatility.
- Used historical market features to train an LSTM model.
- Used FinBERT to generate embeddings from financial news.
- Combined numerical market features and news embeddings in a multimodal model.
- Compared the numerical-only model, multimodal model, and historical volatility baseline.

**## Models Used**

**### Numerical LSTM**
This model uses historical numerical market features to learn patterns over time and predict future volatility.

**### Multimodal LSTM + FinBERT**
This model combines numerical market data with financial news embeddings. The LSTM learns from market data, while FinBERT represents the financial news. Both representations are combined to make the prediction.

**### Historical Volatility Baseline**
I also used historical volatility as a baseline to compare the performance of the deep learning models.

**## Evaluation**

I evaluated the models using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

These metrics help measure how close the predicted volatility values are to the actual values.

**## Technologies Used**

- Python
- Pandas
- NumPy
- PyTorch
- Scikit-learn
- Hugging Face Transformers
- FinBERT
- LSTM
- Matplotlib

**## Future Improvements**

- Experiment with different deep learning architectures.
- Explore attention-based feature fusion.
- Fine-tune FinBERT using financial news data.
- Test the model on different financial markets and datasets.
