import os
import math
import numpy as np
import pandas as pd
import streamlit as st
import time
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data.csv"
RANDOM_STATE = 42
FEATURES = ["bedrooms", "bathrooms", "sqft_living", "yr_built", "condition", "floors"]
TARGET = "price"


def _format_money(x: float) -> str:
    return f"${x:,.2f}"


def _safe_rerun():
    """Rerun the Streamlit script in a way that is compatible across versions.

    Tries st.experimental_rerun(), otherwise raises the internal RerunException
    if available. As a last resort toggles a session flag so UI updates on next run.
    """
    try:
        # Preferred (public) API
        st.experimental_rerun()
    except Exception:
        # Try to raise the runtime's RerunException (internal API)
        try:
            from streamlit.runtime.scriptrunner.script_runner import RerunException

            raise RerunException()
        except Exception:
            # Fallback: flip a session flag to indicate a rerun request
            st.session_state["__rerun_request"] = time.time()


def _clean_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(
            "data.csv is missing required columns: " + ", ".join(missing)
        )

    # Keep only what we need, coerce to numeric, and drop rows with missing target.
    df = df[FEATURES + [TARGET]].copy()
    for c in FEATURES + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=[TARGET])
    return df


@st.cache_resource
def train_and_compare_models(data_path: str, data_mtime: float):
    """Train two models, evaluate on a 20% hold-out set, then refit on all data.

    Returns:
        models: dict[str, fitted_estimator]
        metrics: dict[str, dict[str, float]] (SMAPE and MedianAE)
        n_rows: int
        test_df: pd.DataFrame (features, actuals, and per-model predictions on the test set)
    """
    df_raw = pd.read_csv(DATA_PATH)
    df = _clean_training_frame(df_raw)

    X = df[FEATURES]
    y = df[TARGET]

    # Hold-out evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    models = {
        "Gradient Boosting": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=300,
                        random_state=RANDOM_STATE,
                        max_depth=4,
                        learning_rate=0.1,
                    ),
                ),
            ]
        ),
        "Ridge Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
    }

    metrics: dict[str, dict[str, float]] = {}
    preds_on_test: dict[str, pd.Series] = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        preds_on_test[name] = pd.Series(preds, index=X_test.index)

        # Symmetric MAPE (SMAPE) to avoid divide-by-zero issues
        denom = np.abs(y_test) + np.abs(preds)
        with np.errstate(divide="ignore", invalid="ignore"):
            smape_vals = np.where(denom == 0, 0.0, 2.0 * np.abs(preds - y_test) / denom)
        smape = float(np.nanmean(smape_vals)) * 100.0
        median_ae = float(np.median(np.abs(y_test - preds)))

        metrics[name] = {
            "SMAPE": smape,
            "MedianAE": median_ae,
        }

    # Automatic selection is performed later based on the user's chosen metric (SMAPE or MedianAE)

    # Prepare a DataFrame with test features, actuals, and each model's predictions.
    test_df = X_test.copy()
    test_df[TARGET] = y_test
    for name, preds in preds_on_test.items():
        col = f"pred_{name.replace(' ', '_')}"
        test_df[col] = preds

    # Refit on all data for the final predictors.
    for model in models.values():
        model.fit(X, y)

    return models, metrics, int(len(df)), test_df

st.set_page_config(page_title="House Price Prediction", layout="centered")
st.title("House Price Prediction")
st.caption(
    "Compares two algorithms (Gradient Boosting vs Ridge Regression) and shows which one performs better."
)

if not os.path.exists(DATA_PATH):
    st.error(
        f"Couldn't find `{DATA_PATH}` in this folder. Put your dataset next to `house.py` and refresh."
    )
    st.stop()

data_mtime = os.path.getmtime(DATA_PATH)

try:
    models, metrics, n_rows, test_df = train_and_compare_models(
        DATA_PATH, data_mtime
    )
except Exception as e:
    st.error(f"Failed to load/train models: {e}")
    st.stop()

st.subheader("Model comparison (from a hold-out test split)")

# Let the user pick which metric to use for automatic model selection (only SMAPE and MedianAE)
selection_options = ["SMAPE", "MedianAE"]
selection_metric = st.selectbox("Metric to use for automatic selection", selection_options, index=0, key="selection_metric")

# Compute the automatic best model using the chosen metric (lower is better for both SMAPE and MedianAE)
auto_best = min(metrics.keys(), key=lambda k: metrics[k][selection_metric])

# Build a metrics table sorted by the selected metric and format SMAPE/MedianAE for readability
metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "Model"})
metrics_df = metrics_df.sort_values(by=[selection_metric], ascending=True)
metrics_df_display = metrics_df.copy()
metrics_df_display["SMAPE"] = metrics_df_display["SMAPE"].map(lambda x: f"{x:.2f}%")
metrics_df_display["MedianAE"] = metrics_df_display["MedianAE"].map(lambda x: _format_money(x))
st.dataframe(metrics_df_display, use_container_width=True)

best_row = metrics[auto_best]
st.info(f"**Auto-chosen model (by {selection_metric}):** {auto_best} — SMAPE={best_row['SMAPE']:.2f}%, MedianAE={_format_money(best_row['MedianAE'])}")

st.markdown(f"**Test set size:** {len(test_df):,} rows (20% of the cleaned data)")

with st.expander("Why this model was chosen — detailed comparison"):
    st.write("**Hold-out metrics (formatted)**")
    mdf = pd.DataFrame(metrics).T.copy()
    mdf_display = mdf.assign(SMAPE=lambda d: d['SMAPE'].map(lambda x: f"{x:.2f}%"), MedianAE=lambda d: d['MedianAE'].map(lambda x: _format_money(x)))
    st.table(mdf_display[["SMAPE", "MedianAE"]])

    st.write("**Sample of the hold-out (test) set with model predictions**")
    display_df = test_df.copy()
    # Format money-like columns
    display_df[TARGET] = display_df[TARGET].map(lambda x: _format_money(x))
    for col in [c for c in display_df.columns if c.startswith("pred_")]:
        display_df[col] = display_df[col].map(lambda x: _format_money(float(x)))

    st.dataframe(display_df.head(10), use_container_width=True)

    st.write(
        "In short: this app now compares models using **SMAPE** (percentage error, good for relative comparisons) "
        "and **MedianAE** (typical absolute error). Lower is better for both metrics."
    )

    # Show comparison for the selected metric and let the user override
    comp_df = pd.DataFrame(metrics).T[[selection_metric]].rename(columns={selection_metric: selection_metric})
    st.write(f"**Comparison on {selection_metric}:**")
    st.table(comp_df.assign(**{selection_metric: lambda d: d[selection_metric].map(lambda x: f"{x:,.2f}")}))

    # compute delta and percent improvement (lower-is-better for SMAPE and MedianAE)
    other_models = [m for m in metrics.keys() if m != auto_best]
    if other_models:
        other = other_models[0]
        a = metrics[auto_best][selection_metric]
        b = metrics[other][selection_metric]
        # percent improvement = (other - auto) / other
        pct = ((b - a) / b) * 100 if b != 0 else float("nan")
        st.write(f"{auto_best} has lower {selection_metric} than {other} by {b - a:.2f} ({pct:.1f}% improvement).")

    model_choice = st.selectbox("Model to use for predictions (override)", [f"Auto ({selection_metric}: {auto_best})"] + list(metrics.keys()), key="model_choice")
    if model_choice.startswith("Auto"):
        selected_model = auto_best
    else:
        selected_model = model_choice
    st.session_state["selected_model"] = selected_model
    if selected_model != auto_best:
        st.info(f"Using **{selected_model}** for predictions (you overrode the automatic choice).")

with st.expander("Training details"):
    st.write(f"Training rows used (after cleaning): **{n_rows:,}**")
    st.write(f"Features: `{', '.join(FEATURES)}`")
    st.write("Target: `price`")

# Interactive UI
st.subheader("Interactive assistant — tell me about the house in a short back-and-forth chat")

# Conversation steps (key, prompt, type, validator)
STEPS = [
    ("bedrooms", "How many bedrooms?", int, lambda v: v >= 0, "e.g., 3"),
    ("bathrooms", "How many bathrooms?", float, lambda v: v >= 0, "e.g., 1.5"),
    ("sqft_living", "Living area in sq ft?", float, lambda v: v > 0, "e.g., 1400"),
    ("yr_built", "Year built?", int, lambda v: 1800 <= v <= 2025, "e.g., 1998"),
    ("condition", "Condition (1-5)?", int, lambda v: 1 <= v <= 5, "1=poor, 5=excellent"),
    ("floors", "Number of floors?", float, lambda v: v >= 0, "e.g., 1 or 2"),
    ("actual_price", "Actual price (optional — enter 0 to skip)", float, lambda v: v >= 0, "e.g., 350000"),
]

# Initialize conversation state
if "chat" not in st.session_state:
    st.session_state.chat = [
        {"sender": "bot", "text": "👋 Hi — I can predict a house price. I'll ask a few short questions."},
        {"sender": "bot", "text": f"{STEPS[0][1]} ({STEPS[0][4]})"},
    ]
    st.session_state.step = 0
    st.session_state.responses = {}
    st.session_state.finished = False


def render_chat():
    for msg in st.session_state.chat:
        if msg["sender"] == "bot":
            st.markdown(f"**Agent:** {msg['text']}")
        else:
            st.markdown(f"> **You:** {msg['text']}")


render_chat()

# If conversation finished, show restart option
if st.session_state.get("finished", False):
    if st.button("Start a new conversation"):
        # reset state
        st.session_state.chat = [
            {"sender": "bot", "text": "👋 Hi — I can predict a house price. I'll ask a few short questions."},
            {"sender": "bot", "text": f"{STEPS[0][1]} ({STEPS[0][4]})"},
        ]
        st.session_state.step = 0
        st.session_state.responses = {}
        st.session_state.finished = False
        _safe_rerun()

# Use native chat_input if available (newer Streamlit). Fallback to text_input.
if hasattr(st, "chat_input"):
    user_msg = st.chat_input(placeholder="Type your answer and press Enter")
else:
    user_msg = st.text_input("Your answer", key="legacy_user_input", placeholder="Type your answer and press Enter")

if user_msg:
    text = user_msg.strip()
    if text == "":
        # ignore empty submissions
        _safe_rerun()

    # show user's message
    if hasattr(st, "chat_message"):
        with st.chat_message("user"):
            st.write(text)
    else:
        st.session_state.chat.append({"sender": "user", "text": text})

    step_idx = st.session_state.step
    key, prompt, typ, validator, example = STEPS[step_idx]

    # Try to convert
    try:
        if typ is int:
            val = int(float(text))
        else:
            val = typ(text)
    except Exception:
        reply = f"I couldn't parse that as a {typ.__name__}. {prompt} ({example})"
        if hasattr(st, "chat_message"):
            with st.chat_message("assistant"):
                st.write(reply)
        else:
            st.session_state.chat.append({"sender": "bot", "text": reply})
        _safe_rerun()

    # Validate
    if not validator(val):
        reply = f"That value looks invalid. {prompt} ({example})"
        if hasattr(st, "chat_message"):
            with st.chat_message("assistant"):
                st.write(reply)
        else:
            st.session_state.chat.append({"sender": "bot", "text": reply})
        _safe_rerun()

    # Accept and store
    st.session_state.responses[key] = val
    reply = f"Got it: {val}."
    if hasattr(st, "chat_message"):
        with st.chat_message("assistant"):
            st.write(reply)
    else:
        st.session_state.chat.append({"sender": "bot", "text": reply})

    # Move to next step or finish
    st.session_state.step += 1
    if st.session_state.step < len(STEPS):
        next_prompt = STEPS[st.session_state.step][1]
        next_example = STEPS[st.session_state.step][4]
        if hasattr(st, "chat_message"):
            with st.chat_message("assistant"):
                st.write(f"{next_prompt} ({next_example})")
        else:
            st.session_state.chat.append({"sender": "bot", "text": f"{next_prompt} ({next_example})"})
        _safe_rerun()
    else:
        # All inputs captured: run prediction
        if hasattr(st, "chat_message"):
            with st.chat_message("assistant"):
                st.write("Thanks — running prediction now... 🚀")
        else:
            st.session_state.chat.append({"sender": "bot", "text": "Thanks — running prediction now..."})

        sample_df = pd.DataFrame([
            {
                "bedrooms": st.session_state.responses["bedrooms"],
                "bathrooms": st.session_state.responses["bathrooms"],
                "sqft_living": st.session_state.responses["sqft_living"],
                "yr_built": st.session_state.responses["yr_built"],
                "condition": st.session_state.responses["condition"],
                "floors": st.session_state.responses["floors"],
            }
        ])

        preds = {name: float(m.predict(sample_df)[0]) for name, m in models.items()}
        # Use user's override if set, otherwise use the auto-chosen model for the selected metric
        selected_model = st.session_state.get("selected_model", auto_best)
        chosen = preds[selected_model]

        # Add results to chat with a compact card
        if hasattr(st, "chat_message"):
            with st.chat_message("assistant"):
                st.markdown("**Predictions:**")
                for n, p in preds.items():
                    st.write(f"- **{n}**: {_format_money(p)}")
                st.write(f"**Model used for prediction:** **{selected_model}** — {_format_money(chosen)}")
                # show key metrics for the model actually used
                st.write(f"Hold-out metrics (model used): SMAPE={metrics[selected_model]['SMAPE']:.2f}%, MedianAE={_format_money(metrics[selected_model]['MedianAE'])}")
        else:
            pred_lines = [f"{n}: {_format_money(p)}" for n, p in preds.items()]
            st.session_state.chat.append({"sender": "bot", "text": "Predictions:\n" + "\n".join(pred_lines)})
            st.session_state.chat.append({"sender": "bot", "text": f"Model used for prediction: **{selected_model}** — {_format_money(chosen)}"})
            st.session_state.chat.append({"sender": "bot", "text": f"Hold-out metrics (model used): SMAPE={metrics[selected_model]['SMAPE']:.2f}%, MedianAE={_format_money(metrics[selected_model]['MedianAE'])}"})

        # Celebrate and show a small metrics card
        st.success(f"Final prediction: {_format_money(chosen)} 🎉")

        # Charts: bar chart comparing model predictions (and actual if provided)
        try:
            import matplotlib.pyplot as plt

            chart_df = pd.DataFrame({"model": list(preds.keys()), "prediction": list(preds.values())})
            actual_val = st.session_state.responses.get("actual_price", 0)
            
            # Scatter: sqft_living vs price with prediction point
            df_plot = pd.read_csv(DATA_PATH)
            df_plot = _clean_training_frame(df_plot)
            if len(df_plot) > 3000:
                df_plot = df_plot.sample(3000, random_state=RANDOM_STATE)

            fig2, ax2 = plt.subplots(figsize=(6, 4))
            ax2.scatter(df_plot["sqft_living"], df_plot["price"], alpha=0.3, s=10, label="Training samples")
            ax2.scatter(
                [st.session_state.responses["sqft_living"]],
                [chosen],
                color="red",
                s=80,
                label="Your prediction",
            )
            if actual_val and actual_val > 0:
                ax2.scatter([st.session_state.responses["sqft_living"]], [actual_val], color="green", s=80, label="Actual")
            ax2.set_xlabel("Living area (sq ft)")
            ax2.set_ylabel("Price")
            ax2.legend()
            st.pyplot(fig2)

        except Exception:
            # If matplotlib isn't available or plotting fails, show a simple table instead
            st.table(pd.DataFrame(list(preds.items()), columns=["Model", "Prediction"]).assign(Prediction=lambda d: d["Prediction"].map(_format_money)))

        st.session_state.finished = True
        _safe_rerun()