# IronGate Revenue Cycle Intelligence — Sharp HealthCare
Independent synthetic-data demonstration. No affiliation or endorsement implied.

Run from this directory in Windows PowerShell:
```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Deploy by uploading these files to a GitHub repository and selecting app.py in Streamlit Community Cloud. No credentials required. Suggested subdomain: sharprevenueintelligence (availability not checked).

60,000 fictional claims, four fictional payers, five service categories, two years of dates, eight fictional policy documents. Logistic regression uses pre-submission features and a July 2025 temporal cutoff. Outcomes are generated from a known synthetic probability model, so performance is illustrative only. Keyword analytics, TF-IDF search and deterministic orchestration simulate Cortex; no live Snowflake or LLM. Denied allowed amounts are not recoverable revenue estimates. Policy text is fictional and not billing advice.
