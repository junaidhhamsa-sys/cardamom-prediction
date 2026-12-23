import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Cardamom Prediction System",
    page_icon="🌿",
    layout="wide"
)


# ==========================================
# LOAD DATA
# ==========================================

yield_df = pd.read_csv(
    "data/dedicated_cardamom_yield.csv"
)

price_df = pd.read_csv(
    "data/Indian Small Cardamom Price History.csv"
)


# ==========================================
# LOAD MODELS
# ==========================================

yield_model = joblib.load(
    "models/yield_model.pkl"
)

price_model = joblib.load(
    "models/price_model.pkl"
)


# ==========================================
# PRICE DATE CONVERSION
# ==========================================
price_df["Date of Auction"] = pd.to_datetime(
    price_df["Date of Auction"],
    dayfirst=True
)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🌿 Cardamom Prediction")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Data Analysis",
        "Yield Prediction",
        "Price Prediction",
        "Model Performance"
    ]
)


# ==========================================
# MAIN TITLE
# ==========================================

st.title("🌿 Cardamom Yield & Price Prediction System")

st.markdown(
    """
    ### Machine Learning Based Cardamom Analysis

    This application provides:

    - 📊 Agricultural data analysis
    - 🌱 Cardamom yield prediction
    - 💰 Cardamom price prediction
    - 📈 Machine learning model performance
    """
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("📊 Dashboard")

    st.write(
        "Overview of the Cardamom Yield and Price datasets."
    )

    # --------------------------------------
    # KEY METRICS
    # --------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Yield Records",
            f"{len(yield_df):,}"
        )

    with col2:
        st.metric(
            "Price Records",
            f"{len(price_df):,}"
        )

    with col3:
        st.metric(
            "Average Yield",
            f"{yield_df['Yield'].mean():.2f}"
        )

    with col4:
        st.metric(
            "Average Price",
            f"₹{price_df['Avg.Price (Rs./Kg)'].mean():,.0f}"
        )

    st.divider()

    # --------------------------------------
    # DATASET INFORMATION
    # --------------------------------------

    st.subheader("📁 Dataset Information")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🌱 Yield Dataset")

        st.write(
            f"**Rows:** {yield_df.shape[0]}"
        )

        st.write(
            f"**Columns:** {yield_df.shape[1]}"
        )

        st.dataframe(
            yield_df.head(10),
            width="stretch"
        )

    with col2:

        st.markdown("### 💰 Price Dataset")

        st.write(
            f"**Rows:** {price_df.shape[0]}"
        )

        st.write(
            f"**Columns:** {price_df.shape[1]}"
        )

        st.dataframe(
            price_df.head(10),
            width="stretch"
        )

    st.divider()

    # --------------------------------------
    # YIELD TREND
    # --------------------------------------

    st.subheader("📈 Average Cardamom Yield by Year")

    yield_trend = (
        yield_df
        .groupby("Crop_Year")["Yield"]
        .mean()
        .reset_index()
    )

    yield_trend["Crop_Year"] = yield_trend["Crop_Year"].astype(str)
    yield_trend = yield_trend.set_index("Crop_Year")

    st.line_chart(
        yield_trend,
        y="Yield"
    )

    # --------------------------------------
    # PRICE TREND
    # --------------------------------------

    st.subheader("💰 Average Cardamom Price by Year")

    price_trend = (
        price_df
        .groupby(price_df["Date of Auction"].dt.year)
        ["Avg.Price (Rs./Kg)"]
        .mean()
        .reset_index()
    )

    price_trend.columns = [
        "Year",
        "Average Price"
    ]

    price_trend["Year"] = price_trend["Year"].astype(str)
    price_trend = price_trend.set_index("Year")

    st.line_chart(
        price_trend,
        y="Average Price"
    )


# ==========================================
# SHARED HELPERS
# ==========================================

PRICE_COL = "Avg.Price (Rs./Kg)"

YIELD_FEATURES = [
    "Crop_Year", "Season", "State", "Area",
    "Annual_Rainfall", "Fertilizer", "Pesticide"
]

PRICE_FEATURES = [
    "Year", "Month", "DayOfWeek", "Previous_Price", "Price_2_Ago",
    "Price_MA_3", "Previous_Qty_Arrived", "Previous_Qty_Sold"
]


def build_price_features(df):
    """Same feature steps as notebook/price_prediction.ipynb."""
    data = df.sort_values("Date of Auction").reset_index(drop=True)
    data["Year"] = data["Date of Auction"].dt.year
    data["Month"] = data["Date of Auction"].dt.month
    data["DayOfWeek"] = data["Date of Auction"].dt.dayofweek
    data["Previous_Price"] = data[PRICE_COL].shift(1)
    data["Price_2_Ago"] = data[PRICE_COL].shift(2)
    data["Price_MA_3"] = data[PRICE_COL].shift(1).rolling(window=3).mean()
    data["Previous_Qty_Arrived"] = data["Total Qty Arrived (Kgs)"].shift(1)
    data["Previous_Qty_Sold"] = data["Qty Sold (Kgs)"].shift(1)
    return data.dropna().reset_index(drop=True)


def scores(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R²": r2_score(actual, predicted)
    }


def show_figure(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ==========================================
# DATA ANALYSIS
# ==========================================

if page == "Data Analysis":

    st.header("🔍 Data Analysis")

    yield_tab, price_tab = st.tabs(["🌱 Yield", "💰 Price"])

    with yield_tab:

        st.subheader("Summary statistics")
        st.dataframe(yield_df.describe())

        st.subheader("Average yield by state")
        st.bar_chart(yield_df.groupby("State")["Yield"].mean())

        st.subheader("Yield distribution")
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.histplot(yield_df["Yield"], bins=30, ax=ax)
        show_figure(fig)

        st.subheader("Correlation between numeric columns")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(
            yield_df.corr(numeric_only=True),
            annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, ax=ax
        )
        show_figure(fig)

    with price_tab:

        st.subheader("Summary statistics")
        st.dataframe(price_df.describe(include="number"))

        zero_rows = int((price_df[PRICE_COL] == 0).sum())
        if zero_rows:
            st.warning(f"Rows with an average price of 0: {zero_rows}")

        st.subheader("Average price by month")
        monthly = price_df.groupby(
            price_df["Date of Auction"].dt.to_period("M")
        )[PRICE_COL].mean()
        monthly.index = monthly.index.to_timestamp()
        st.line_chart(monthly)

        st.subheader("Price distribution")
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.histplot(price_df[PRICE_COL], bins=40, ax=ax)
        show_figure(fig)

        st.subheader("Correlation between numeric columns")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(
            price_df.select_dtypes("number").corr(),
            annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, ax=ax
        )
        show_figure(fig)


# ==========================================
# YIELD PREDICTION
# ==========================================

if page == "Yield Prediction":

    st.header("🌱 Yield Prediction")

    st.warning(
        "This model is weak: its test R² is about 0.03, so it explains "
        "almost none of the variation in yield. Treat the result as a "
        "demonstration, not as farming advice."
    )

    state = st.selectbox("State", sorted(yield_df["State"].unique()))

    state_rows = yield_df[yield_df["State"] == state]

    season = st.selectbox(
        "Season",
        sorted(state_rows["Season"].unique()),
        format_func=str.strip
    )

    def number(label, column):
        return st.number_input(
            label,
            min_value=0.0,
            value=float(state_rows[column].median()),
            key=f"{column}-{state}",
            help=(
                f"Data for {state}: {state_rows[column].min():,.1f} "
                f"to {state_rows[column].max():,.1f}"
            )
        )

    col1, col2 = st.columns(2)

    with col1:
        crop_year = st.number_input(
            "Crop year", min_value=1997, max_value=2030,
            value=int(yield_df["Crop_Year"].max()), step=1
        )
        area = number("Area", "Area")
        rainfall = number("Annual rainfall", "Annual_Rainfall")

    with col2:
        fertilizer = number("Fertilizer", "Fertilizer")
        pesticide = number("Pesticide", "Pesticide")

    if st.button("Predict yield", type="primary"):

        inputs = pd.DataFrame(
            [[crop_year, season, state, area,
              rainfall, fertilizer, pesticide]],
            columns=YIELD_FEATURES
        )

        st.metric("Predicted yield", f"{yield_model.predict(inputs)[0]:.3f}")

        if crop_year > yield_df["Crop_Year"].max():
            st.info("This year is later than any year in the data.")


# ==========================================
# PRICE PREDICTION
# ==========================================

if page == "Price Prediction":

    st.header("💰 Price Prediction")

    history = price_df.sort_values("Date of Auction")
    last_date = history["Date of Auction"].iloc[-1]
    recent = history.tail(3).iloc[::-1]

    st.write(
        "Predicts the average price of one auction from the three "
        "auctions before it. The fields start with the latest three "
        f"in the data (up to {last_date:%d %b %Y})."
    )

    auction_date = st.date_input(
        "Auction date",
        value=(last_date + pd.Timedelta(days=1)).date()
    )

    col1, col2, col3 = st.columns(3)

    labels = ["Previous price", "2 auctions ago", "3 auctions ago"]
    prices = []

    for column, label, value in zip(
        [col1, col2, col3], labels, recent[PRICE_COL]
    ):
        with column:
            prices.append(st.number_input(
                f"{label} (₹/Kg)", min_value=0.0, value=float(value)
            ))

    col1, col2 = st.columns(2)

    with col1:
        arrived = st.number_input(
            "Previous quantity arrived (Kg)", min_value=0.0,
            value=float(recent["Total Qty Arrived (Kgs)"].iloc[0])
        )

    with col2:
        sold = st.number_input(
            "Previous quantity sold (Kg)", min_value=0.0,
            value=float(recent["Qty Sold (Kgs)"].iloc[0])
        )

    if st.button("Predict price", type="primary"):

        inputs = pd.DataFrame(
            [[auction_date.year, auction_date.month, auction_date.weekday(),
              prices[0], prices[1], sum(prices) / 3, arrived, sold]],
            columns=PRICE_FEATURES
        )

        st.metric(
            "Predicted average price",
            f"₹{price_model.predict(inputs)[0]:,.2f} / Kg"
        )

        if auction_date > (last_date + pd.Timedelta(days=30)).date():
            st.info(
                "This date is well past the end of the data, so the "
                "prediction is less reliable."
            )


# ==========================================
# MODEL PERFORMANCE
# ==========================================

if page == "Model Performance":

    st.header("📈 Model Performance")

    # Yield: same split as the notebook
    _, X_test, _, y_test = train_test_split(
        yield_df[YIELD_FEATURES], yield_df["Yield"],
        test_size=0.20, random_state=42
    )
    yield_predicted = yield_model.predict(X_test)

    # Price: last 20% of auctions by date
    price_data = build_price_features(price_df)
    test = price_data.iloc[int(len(price_data) * 0.80):]
    price_predicted = price_model.predict(test[PRICE_FEATURES])

    st.subheader("🌱 Yield model (Random Forest)")
    st.write(f"Tested on {len(y_test)} records.")

    result = scores(y_test, yield_predicted)
    for column, (name, value) in zip(st.columns(3), result.items()):
        column.metric(name, f"{value:.3f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(y_test, yield_predicted)
    ax.set_xlabel("Actual yield")
    ax.set_ylabel("Predicted yield")
    show_figure(fig)

    st.subheader("💰 Price model (Linear Regression)")
    st.write(f"Tested on the latest {len(test)} auctions.")

    st.dataframe(
        pd.DataFrame(
            [
                scores(test[PRICE_COL], price_predicted),
                scores(test[PRICE_COL], test["Previous_Price"])
            ],
            index=["Saved model", "Baseline: repeat previous price"]
        )
    )

    st.caption(
        "Prices move little between auctions, so R² is high even for the "
        "baseline. Compare the two rows to see what the model adds."
    )

    st.line_chart(
        pd.DataFrame(
            {
                "Actual": test[PRICE_COL].to_numpy(),
                "Predicted": price_predicted
            },
            index=test["Date of Auction"]
        )
    )
