import pandas as pd
import numpy as np
import yfinance as yf


def load_and_prepare_data():

    # 1. Load financial news dataset

    url = (
        "https://raw.githubusercontent.com/"
        "ShravanChintha/Stock-Market-prediction-using-daily-news-headlines/"
        "master/Combined_News_DJIA.csv"
    )

    news = pd.read_csv(url)

    print("News dataset loaded successfully!")
    print("News shape:", news.shape)

    # Clean news columns
    news.columns = [str(c).strip() for c in news.columns]

    # Convert dates
    news["Date"] = pd.to_datetime(
        news["Date"], errors="coerce"
    )

    news = news.dropna(subset=["Date"]).copy()
    news["Date"] = news["Date"].dt.normalize()

    # Identify headline columns
    headline_cols = [
        c for c in news.columns
        if c.lower().startswith("top")
    ]

    print("Number of headline columns:", len(headline_cols))

    # Combine daily headlines
    news["headline_text"] = (
        news[headline_cols]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )

    news = news[
        ["Date", "headline_text"]
    ].sort_values("Date")

    news = (
        news.drop_duplicates("Date")
        .reset_index(drop=True)
    )

    print("News records:", len(news))

    
    # 2. Download stock market data
 

    prices = yf.download(
        "^DJI",
        start="2008-01-01",
        end="2017-01-01",
        auto_adjust=True,
        progress=False
    )

    if prices.empty:
        raise RuntimeError(
            "Price download failed. Check your connection."
        )

    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(0)

    prices = prices.reset_index()

    prices.columns = [
        str(c).lower().replace(" ", "_")
        for c in prices.columns
    ]

    prices["date"] = pd.to_datetime(
        prices["date"]
    ).dt.normalize()

    prices = (
        prices.sort_values("date")
        .drop_duplicates("date")
    )

    print("Price rows:", len(prices))
    print(
        "Price range:",
        prices["date"].min(),
        "to",
        prices["date"].max()
    )

    # 3. Feature engineering
  
    prices["log_return"] = np.log(
        prices["close"] / prices["close"].shift(1)
    )

    prices["volatility_5d"] = (
        prices["log_return"].rolling(5).std()
    )

    prices["volatility_10d"] = (
        prices["log_return"].rolling(10).std()
    )

    prices["volatility_20d"] = (
        prices["log_return"].rolling(20).std()
    )

    prices["volume_feature"] = np.log1p(
        prices["volume"].fillna(0).clip(lower=0)
    )

    # Next-five-day realized volatility target
    future_sq = pd.concat(
        [
            prices["log_return"].shift(-i).pow(2)
            for i in range(1, 6)
        ],
        axis=1
    )

    prices["target_volatility"] = np.sqrt(
        future_sq.mean(axis=1)
    )

    # 4. Merge news and stock data

    data = prices.merge(
        news.rename(columns={"Date": "date"}),
        on="date",
        how="inner"
    )

    # Numerical feature columns
    feature_cols = [
        "log_return",
        "volatility_5d",
        "volatility_10d",
        "volatility_20d",
        "volume_feature"
    ]

    # Handle infinite and missing values
    data = data.replace(
        [np.inf, -np.inf], np.nan
    )

    data = data.dropna(
        subset=feature_cols + [
            "target_volatility",
            "headline_text"
        ]
    ).reset_index(drop=True)

    print("Aligned rows:", len(data))
    print(
        "Date range:",
        data["date"].min(),
        "to",
        data["date"].max()
    )

    print(
        "Number of unique dates:",
        data["date"].nunique()
    )

    print(
        "Empty news documents:",
        data["headline_text"].str.strip().eq("").sum()
    )

    return data, prices, news, feature_cols
