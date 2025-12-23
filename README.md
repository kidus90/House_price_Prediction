# House Price Prediction (Streamlit)

This is a Streamlit app that trains and compares two models (Gradient Boosting and Ridge Regression) on a housing dataset. It also has a small chat assistant that asks you questions about a house and then predicts its price.

---

## Repository structure
- **`house.py`** – the Streamlit app, training code, and chat assistant  
- **`data.csv`** – the dataset with housing rows  

---

## How the app works
1. Load `data.csv` and keep only number columns plus the `price` column.  
2. Clean the data (turn values into numbers, drop rows with missing price).  
3. Split the data into 80% train and 20% test.  
4. Build two pipelines:  
   - Gradient Boosting (`GradientBoostingRegressor`)  
   - Ridge Regression (`Ridge`)  
   Each pipeline uses median imputer and standard scaler.  
5. Train both models and test them.  
6. Check results with two metrics:  
   - **SMAPE** (percentage error, lower is better)  
   - **MedianAE** (absolute error, lower is better, shown as money)  
7. Let the user choose which metric to focus on. The app picks the best model for that metric.  
8. Retrain both models on all data.  
9. Use the chosen model in a chat to predict one house price and show where it fits compared to training data.  

---

## Code details (`house.py`)

### Constants
- `DATA_PATH` – name of the dataset file (`data.csv`)  
- `RANDOM_STATE` – random seed for reproducible results  
- `FEATURES` – list of feature columns  
- `TARGET` – target column (`price`)  

### Helper functions
- `_format_money(x)` – formats numbers as money (e.g. `$350,000.00`)  
- `_safe_rerun()` – refreshes Streamlit safely after user input  
- `_clean_training_frame(df)` – checks required columns, keeps them, converts to numbers, drops rows with missing price  

### `train_and_compare_models(data_path, data_mtime)`
Cached so models retrain only when data changes. Steps:  
1. Read and clean `data.csv`  
2. Split into train/test  
3. Build Gradient Boosting and Ridge pipelines  
4. Train and predict  
5. Compute SMAPE and MedianAE  
6. Build test DataFrame with predictions  
7. Retrain models on full dataset  
8. Return models, metrics, row count, and test DataFrame  

---

## Streamlit layout
1. Set page config and title  
2. Check if `data.csv` exists, else show error  
3. Pass file modification time to cache function  
4. Show errors if training fails  
5. Model comparison section:  
   - User picks metric (SMAPE or MedianAE)  
   - Best model chosen automatically  
   - Show table of metrics  
   - Show summary line with chosen model and values  
6. Expander “Why this model was chosen”:  
   - Show table of metrics  
   - Show sample test set with predictions  
   - Show improvement numbers  
   - Let user override choice  

---

## Chat assistant
The app asks questions about a house and predicts price.

### Steps
- `bedrooms`  
- `bathrooms`  
- `sqft_living`  
- `yr_built` (1800–2025)  
- `condition` (1–5)  
- `floors`  
- `actual_price` (optional, 0 = skip)  

### Session state
- `chat` – list of messages  
- `step` – current question index  
- `responses` – collected answers  
- `finished` – whether chat ended  

Button “Start a new conversation” resets everything.

### Input flow
- Uses `st.chat_input` or `text_input`  
- Parse answer into int/float  
- If wrong type, show error and re‑ask  
- If valid, save and move to next question  

### Prediction
1. Build one‑row DataFrame from answers  
2. Each model predicts price  
3. Choose final model (auto or manual)  
4. Show predictions, chosen model, and metrics  
5. Show final predicted price  

### Visualization
- If matplotlib is installed: scatter plot of `sqft_living` vs `price` with predicted point (red) and actual point (green if given)  
- If not: show table of predictions  

---

## Quick start
Needs Python 3.8+ and pip.

Install packages:

```bash
pip install pandas numpy scikit-learn streamlit matplotlib
```

Run app:

```bash
streamlit run house.py
```

Open http://localhost:8501 in browser.

---

## Data requirements
`data.csv` must have these columns:  
- `bedrooms`  
- `bathrooms`  
- `sqft_living`  
- `yr_built`  
- `condition`  
- `floors`  
- `price`  

Notes:  
- App does 80/20 split for testing, then retrains on all data.  
- If file or columns are missing, app shows error and stops.  

---

## Optional: virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows PowerShell
pip install -r requirements.txt
```