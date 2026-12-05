# Food Delivery Performance Dashboard

Interactive Streamlit dashboard for delivery KPIs, traffic/weather analysis, distance bands, cleaned-data export, and an optional OpenAI analyst chat.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env`, then start the app:

```powershell
streamlit run app.py
```

You can also configure `OPENAI_MODEL`; it defaults to `gpt-4o-mini`. Never commit `.env`. The `.gitignore` already excludes it.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app from this repository, select branch `main`, and set the main file to `app.py`.
3. In the app's **Settings → Secrets**, add:

   ```toml
   OPENAI_API_KEY = "your-openai-api-key"
   OPENAI_MODEL = "gpt-4o-mini"
   ```

4. Deploy. Cloud installs the packages from `requirements.txt` and applies `.streamlit/config.toml`.
5. Upload the delivery CSV from the app sidebar. It must include `Time_taken (min)` and `distance_km`.

The key is read from the environment, local `.env`, or Streamlit Secrets; it is never displayed. The AI analyst sends aggregate statistics only, not raw dataset rows. Do not put an API key or private dataset in GitHub.
