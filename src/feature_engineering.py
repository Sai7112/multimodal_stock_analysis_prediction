import pandas as pd
import numpy as np


def create_features_and_merge(prices, news):

    # 1. Calculate log returns
    prices = prices.copy()

    prices["log_return"] = np.log(
        prices["close"] / prices["close"].shift(1)
    )

    # 2. Calculate rolling volatility
    prices["volatility_5d"] = (
        prices["log_return"].rolling(5).std()
    )

    prices["volatility_10d"] = (
        prices["log_return"].rolling(10).std()
    )

    prices["volatility_20d"] = (
        prices["log_return"].rolling(20).std()
    )

    # 3. Volume feature
    prices["volume_feature"] = np.log1p(
        prices["volume"].fillna(0).clip(lower=0)
    )

    # 4. Next-five-day realized volatility target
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

    # 5. Merge news and stock data
    data = prices.merge(
        news.rename(columns={"Date": "date"}),
        on="date",
        how="inner"
    )

    # 6. Numerical feature columns
    feature_cols = [
        "log_return",
        "volatility_5d",
        "volatility_10d",
        "volatility_20d",
        "volume_feature"
    ]

    # 7. Handle infinite and missing values
    data = data.replace(
        [np.inf, -np.inf], np.nan
    )

    data = data.dropna(
        subset=feature_cols + [
            "target_volatility",
            "headline_text"
        ]
    ).reset_index(drop=True)

    # 8. Display information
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

    return data, prices, feature_cols
