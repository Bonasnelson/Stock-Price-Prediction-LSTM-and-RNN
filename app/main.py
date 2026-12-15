"""Browse AAPL prices, indicators and the forecasts of the project's models.

Run with ``python -m streamlit run app/main.py``. It reads the cached prices and the
files in ``results/``; it trains nothing.
"""

import streamlit as st

from stockpred import views

pages = [
    st.Page(views.prices_page, title="Prices and indicators", url_path="prices", default=True),
    st.Page(views.returns_page, title="Return forecasts", url_path="returns"),
    st.Page(views.volatility_page, title="Volatility", url_path="volatility"),
]
st.set_page_config(page_title="AAPL forecasts", layout="wide")
st.navigation(pages).run()
