# **Multimodal Stock Market Volatility Prediction**

## **About the Project**

This project aims to predict stock market volatility by combining historical market data with financial news. I used an LSTM model to learn patterns from numerical market data and FinBERT to extract meaningful information from financial news.

The idea behind this project is to explore whether combining market data and financial news can provide useful information for forecasting future market volatility.

## **What I Did**

- Collected and processed historical stock market data.
- Created features such as log returns and rolling volatility.
- Used historical market features to train an LSTM model.
- Used FinBERT to generate embeddings from financial news.
- Combined numerical market features and news embeddings in a multimodal model.
- Compared the numerical-only model, multimodal model, and historical volatility baseline.
- Evaluated model performance using MAE and RMSE.

## **Models Used**

### **Numerical LSTM**

This model uses historical numerical market features to learn patterns over time and predict future volatility.

### **Multimodal LSTM + FinBERT**

This model combines numerical market data with financial news embeddings. The LSTM learns from market data, while FinBERT represents the financial news. Both representations are combined to make the prediction.

### **Historical Volatility Baseline**

I also used historical volatility as a baseline to compare the performance of the deep learning models.

## **Model Performance**

The models were evaluated using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

| Model | MAE | RMSE |
|---|---:|---:|
| Numerical LSTM | 0.002752 | 0.004111 |
| Multimodal LSTM + FinBERT | **0.002738** | **0.004032** |
| Historical Volatility Baseline | 0.003908 | 0.005294 |

The Multimodal LSTM + FinBERT model achieved the lowest MAE and RMSE among the three approaches on the test dataset.

The results show a small improvement over the numerical-only LSTM model, suggesting that financial news embeddings may provide additional information for volatility prediction.

## **Visualizations**

### **1. Actual vs Predicted Volatility**

This graph compares actual stock market volatility with predictions from the two LSTM models.

![Actual vs Predicted Volatility](results/Actual%20vs%20Predicted%20Five-Day_realized_volatility.png)


### **2. Model Performance Comparison**

This graph compares the MAE and RMSE values of all three models.

![Model Performance Comparison](results/model_performace.png)

### **3. Training Loss Comparison**

This graph shows how the training loss changes over 30 epochs for both deep learning models.

![Training Loss Comparison](results/Training_Loss.png)

## **Evaluation Metrics**

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted volatility.
- **Root Mean Squared Error (RMSE):** Measures prediction error while giving greater weight to larger errors.

Lower MAE and RMSE values indicate better prediction performance.

## **Technologies Used**

- Python
- Pandas
- NumPy
- PyTorch
- Scikit-learn
- Hugging Face Transformers
- FinBERT
- LSTM
- Matplotlib

## **Future Improvements**

- Experiment with different deep learning architectures.
- Explore attention-based feature fusion.
- Fine-tune FinBERT using financial news data.
- Test the model on different financial markets and datasets.
