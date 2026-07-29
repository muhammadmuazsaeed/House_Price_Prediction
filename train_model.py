import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

DATA_PATH = "data/data.csv"
MODEL_DIR = "models"


def load_and_clean_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Same columns dropped as in the original project
    df.drop(
        columns=[
            "date",
            "sqft_living",
            "sqft_lot",
            "waterfront",
            "view",
            "condition",
            "sqft_above",
            "sqft_basement",
            "yr_built",
            "yr_renovated",
            "street",
            "statezip",
            "country",
        ],
        inplace=True,
    )

    # Drop rows with price 0 (a few exist in this dataset and are noise)
    df = df[df["price"] > 0].reset_index(drop=True)

    return df


def train():
    df = load_and_clean_data(DATA_PATH)

    le = LabelEncoder()
    df["city"] = le.fit_transform(df["city"])

    X = df[["bedrooms", "bathrooms", "floors", "city"]]
    y = df["price"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("Model trained.")
    print(f"Mean Absolute Error: {mae:,.2f}")
    print(f"Mean Squared Error:  {mse:,.2f}")
    print(f"R2 Score:            {r2:.4f}")

    # Save everything needed by the Streamlit app
    joblib.dump(model, f"{MODEL_DIR}/model.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    joblib.dump(le, f"{MODEL_DIR}/encoder.pkl")

    # Save list of valid cities (original names, sorted) for the dropdown in the UI
    cities_sorted = sorted(le.classes_.tolist())
    joblib.dump(cities_sorted, f"{MODEL_DIR}/city_list.pkl")

    # Save metrics for display in the app
    metrics = {"mae": mae, "mse": mse, "r2": r2}
    joblib.dump(metrics, f"{MODEL_DIR}/metrics.pkl")

    print(f"\nSaved model, scaler, encoder, city list, and metrics to '{MODEL_DIR}/'.")


if __name__ == "__main__":
    train()
