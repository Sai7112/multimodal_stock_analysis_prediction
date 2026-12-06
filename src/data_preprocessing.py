import pandas as pd
import yfinance as yf
import ast
def clean_headline(value):

    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.startswith(("b'", 'b"')):
        try:
            decoded = ast.literal_eval(value)

            if isinstance(decoded, bytes):
                return decoded.decode(
                    "utf-8",
                    errors="replace"
                )

        except (ValueError, SyntaxError):
            pass

    return value
def load_raw_data():

    # 1. Load financial news dataset
    url = (
        "https://raw.githubusercontent.com/"
        "ShravanChintha/Stock-Market-prediction-using-daily-news-headlines/"
        "master/Combined_News_DJIA.csv"
    )

    news = pd.read_csv(url)

    print("News dataset loaded successfully!")
    print("News shape:", news.shape)

    # 2. Clean news columns
    news.columns = [str(c).strip() for c in news.columns]

    # 3. Convert dates
    news["Date"] = pd.to_datetime(
        news["Date"],
        errors="coerce"
    )

    news = news.dropna(subset=["Date"]).copy()
    news["Date"] = news["Date"].dt.normalize()

    # 4. Identify headline columns
    headline_cols = [
        c for c in news.columns
        if c.lower().startswith("top")
    ]

    print("Number of headline columns:", len(headline_cols))

    # 5. Combine daily headlines
    # 5. Clean individual headlines
    news[headline_cols] = news[headline_cols].apply(
        lambda col: col.map(clean_headline)
    )
    
    # 6. Combine daily headlines
    news["headline_text"] = (
        news[headline_cols]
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

    # 6. Download stock market data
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

    # 7. Handle MultiIndex columns
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(0)

    prices = prices.reset_index()

    # 8. Standardize column names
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
        .reset_index(drop=True)
    )

    print("Price rows:", len(prices))

    print(
        "Price range:",
        prices["date"].min(),
        "to",
        prices["date"].max()
    )

    # 9. Return raw datasets
    return prices, news

def load_and_prepare_data():

    from src.feature_engineering import create_features_and_merge

    # 1. Load raw stock and news data
    prices, news = load_raw_data()

    # 2. Perform feature engineering and merge
    data, prices, feature_cols = create_features_and_merge(
        prices,
        news
    )

    # 3. Return values expected by the original notebook
    return data, prices, news, feature_cols
