# Uber Ride Demand Forecasting System (Project 15)

An AI/ML web application that forecasts hourly Uber ride pickup demand per New York City grid zone using a **Gradient Boosting Regressor**, compares it against a **same-hour-last-week baseline** (using MAE and RMSE), and applies a **surge pricing rule** via a **Flask + HTML/CSS** dashboard.

## Project Structure

```text
uber-demand-forecasting/
├── generate_sample_data.py   # Generates sample NYC Uber pickup data (Kaggle schema)
├── sample_uber_data.csv      # Ready-to-use sample dataset
├── train.py                  # Preprocesses data, trains Gradient Boosting model, evaluates MAE/RMSE
├── app.py                    # Flask backend, /predict REST API, input validation, surge rule
├── templates/
│   └── index.html            # Frontend UI dashboard with 24-hour demand chart
├── test_app.py               # Automated unit tests (UT-01 to UT-04)
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
└── .gitignore                # Git ignore rules
```

## Quick Start (VS Code / Terminal)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model and evaluate against the baseline:**
   ```bash
   python train.py
   ```
   *(Optional: If you download `uber-raw-data-apr14.csv` from the Kaggle "Uber Pickups in New York City" dataset and place it in this folder, `train.py` will automatically use it instead of `sample_uber_data.csv`.)*

3. **Run the automated unit tests:**
   ```bash
   pytest
   ```

4. **Launch the web dashboard:**
   ```bash
   python app.py
   ```
   Open **http://127.0.0.1:5000** in your browser.

## API Endpoint

- **POST `/predict`**
  - Request JSON:
    ```json
    {
      "zone": "40.75_-73.98",
      "date": "2014-04-22",
      "hour": 18,
      "horizon": 2
    }
    ```
  - Returns JSON with predicted hourly pickups, demand level (`LOW`, `MEDIUM`, `HIGH`), and surge pricing status.
