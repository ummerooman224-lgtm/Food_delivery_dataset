# Food Delivery Analytics Platform

A local-first Streamlit and Pandas analytics platform for exploring delivery operations. The repository bundles the supplied 1,000-row `food_delivery_dataset_sample.csv`. Its `Dataset_Note` explicitly identifies the records as synthetic sample data; dashboard values describe this sample and must not be presented as verified real-world or company performance.

## Features

- Eight sidebar sections: Executive Overview, Delivery Performance, Traffic & Weather Analysis, Customer & Order Analysis, Vehicle Analysis, Interactive Data Explorer, Intelligent Food Delivery Assistant, and About Dataset.
- Dynamic date, city, vehicle, order type, weather, traffic, speed, festival, delivery-time, distance, and rating filters. Reset restores the full dataset.
- Filter-aware record, delivery-time, delivery-person rating, distance, and supplied fast-speed KPIs. Unsupported revenue, customer, payment, and menu-item metrics are identified as unavailable rather than fabricated.
- Interactive Plotly charts for delivery-time distributions, city/vehicle/order comparisons, date trends, distance relationships, weather/traffic comparisons, ratings, and vehicle speed.
- Transparent duplicate, missing, and invalid-value reporting. Numeric missing values are not imputed.
- Searchable filtered table and downloadable filtered CSV. The bundled original CSV is never overwritten; uploaded CSV/XLSX data is processed in memory for that session.
- A local rule-based Intelligent Data Assistant computes answers directly with Pandas. It requires no API key, external model, or network request and labels information missing from the data.

## Project structure

```text
fooddelivery/
|-- .streamlit/config.toml
|-- data/food_delivery_dataset_sample.csv
|-- streamlit/app.py
|-- streamlit/minihakaton_of_food_delivery.ipynb
|-- utils/analytics.py
|-- utils/assistant.py
|-- utils/charts.py
|-- utils/data_loader.py
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## Dataset and limitations

The bundled CSV contains 1,000 records and these fields: `Order_Date`, `Delivery_person_Age`, `Delivery_person_Ratings`, `multiple_deliveries`, `Time_taken (min)`, `distance_km`, `Type_of_order`, `Type_of_vehicle`, `Festival`, `City`, `delivery_speed`, `Road_traffic_density`, `Weather_conditions`, and `Dataset_Note`.

The sample has no customer IDs, customer satisfaction scores, payment methods, order prices/revenue, item-level product identifiers, or order-time field. Those KPIs and analyses cannot be calculated from this file. `Delivery_person_Ratings` is a rider rating, not a customer rating. A date column exists, but it contains dates only, not order hours. Traffic and weather comparisons are observational and do not establish causation.

## Local installation and run

From the repository root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit/app.py
```

The app loads `data/food_delivery_dataset_sample.csv` relative to the project root. The sidebar can optionally load another CSV or Excel file for the current session.

## Using the local assistant

Choose **Intelligent Food Delivery Assistant** in the sidebar. Try questions such as “What is the average delivery time?”, “Which vehicle has the lowest average delivery time?”, “What is the average delivery-person rating?”, “How does traffic relate to delivery time?”, or “What are the main insights from this dataset?”. Answers are calculated locally from the currently filtered rows. Unsupported questions get a clear help response; no credential or external API is used.

## GitHub

Create a GitHub repository, then from the project root:

```powershell
git init
git add .
git status --short
git commit -m "Build food delivery analytics dashboard"
git branch -M main
git remote add origin https://github.com/USERNAME/REPOSITORY.git
git push -u origin main
```

Before committing, confirm `git status` does not list `.env`, `.venv`, or private credentials. `.gitignore` excludes local environment and secret files while keeping the sample CSV available to deploy.

## Streamlit Community Cloud deployment

1. Push this repository, including `data/food_delivery_dataset_sample.csv`, to GitHub.
2. Sign in to Streamlit Community Cloud and select **Create app**.
3. Choose the repository, branch (usually `main`), and set **Main file path** to `streamlit/app.py`.
4. Deploy. Cloud installs the root `requirements.txt`; the app locates the CSV and `utils` modules relative to the repository, not the machine's working directory.
5. Open the deployed app and verify the synthetic-sample disclosure, overview metrics, and sidebar pages.

No API secrets or external AI service are required. Deployment must be started and verified in Streamlit Community Cloud by the repository owner; this README only prepares the project for deployment.