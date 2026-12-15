"""The three Streamlit pages: prices and indicators, return forecasts and volatility.

Drawing only; the tables come from ``stockpred.browse``. ``app/main.py`` lists the pages.
"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from stockpred import browse, data, export

INK = "#1f2937"
MUTED = "#6b7280"
RETURN_COLOURS = {
    "training mean return": "#2a6fdb",
    "ARIMA": "#d9730d",
    "RNN": "#1b9e77",
    "LSTM": "#7a4fb5",
    "multivariate LSTM": "#c0392b",
}
VOLATILITY_COLOURS = {
    "HAR": "#2a6fdb",
    "HAR with indicators": "#d9730d",
    "GARCH": "#1b9e77",
    "LSTM": "#7a4fb5",
    "multivariate LSTM": "#c0392b",
}
LIMITS = (
    "The test period is 2024 to the end of November 2026; no setting was chosen with it. "
    "This shows how models behaved on past data and is not advice about buying or selling."
)
SEED_NOTE = (
    "Lines for the networks are averages of five training runs. The tables average the "
    "score of each run, so their numbers differ slightly from the lines."
)


@st.cache_data
def load_prices() -> pd.DataFrame:
    return data.load_prices()


@st.cache_data
def load_daily(file: str, day_columns: tuple):
    path = export.RESULTS_DIR / file
    if not path.exists():
        return None
    return export.read_daily(path, list(day_columns))


@st.cache_data
def load_results():
    return (
        browse.read_return_results(export.RESULTS_DIR),
        pd.read_csv(export.RESULTS_DIR / browse.VOLATILITY_RESULT_FILE),
    )


def colour_of(method: str, colours: dict) -> str:
    if method.startswith("ARIMA"):  # the name carries the chosen order
        return colours["ARIMA"]
    return colours.get(method, MUTED)


def date_range(label: str, first, last, days: int, key: str):
    """A date range inside [first, last]; stops the page until both ends are chosen."""
    default = (max(first, last - pd.Timedelta(days=days)), last)
    chosen = st.date_input(label, value=default, min_value=first, max_value=last, key=key)
    if len(chosen) != 2:
        st.info("Choose an end date.")
        st.stop()
    return pd.Timestamp(chosen[0]), pd.Timestamp(chosen[1])


def hover_points(base: alt.Chart, y: str, colour: alt.Color, tooltip: list) -> alt.Chart:
    """Invisible points that show a tooltip when the pointer is near them."""
    hover = alt.selection_point(nearest=True, on="pointerover", fields=["date", "series"], empty=False)
    return (
        base.mark_point(size=80, filled=True)
        .encode(
            y=y,
            color=colour,
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=tooltip,
        )
        .add_params(hover)
    )


def line_chart(table: pd.DataFrame, value: str, title: str, colours: dict, dashed=()) -> alt.Chart:
    """Lines by series with a legend and a tooltip. ``colours`` maps series to colour."""
    domain = list(colours)
    colour = alt.Color(
        "series:N",
        scale=alt.Scale(domain=domain, range=list(colours.values())),
        legend=alt.Legend(orient="top", title=None),
    )
    dash = alt.StrokeDash(
        "series:N",
        scale=alt.Scale(domain=domain, range=[[4, 3] if name in dashed else [1, 0] for name in domain]),
        legend=None,
    )
    y = alt.Y(f"{value}:Q", title=title, scale=alt.Scale(zero=False))
    base = alt.Chart(table).encode(x=alt.X("date:T", title=None))
    lines = base.mark_line(strokeWidth=2).encode(y=y, color=colour, strokeDash=dash)
    tooltip = [
        alt.Tooltip("date:T", title="Date"),
        alt.Tooltip("series:N", title="Series"),
        alt.Tooltip(f"{value}:Q", title=title, format=",.2f"),
    ]
    return (lines + hover_points(base, y, colour, tooltip)).properties(height=320)


def show_chart(chart: alt.Chart, description: str) -> None:
    st.altair_chart(chart, alt=description)


def missing_daily(file: str) -> None:
    st.info(
        f"The saved forecasts ({file}) are not in results/. Create them once with "
        "`python -m stockpred.export`; it trains the models again and takes about 15 minutes."
    )


def prices_page() -> None:
    st.title("Prices and indicators")
    st.caption("AAPL, daily, adjusted for splits and dividends. Indicators are the ones the models use.")
    try:
        frame = browse.indicator_frame(load_prices())
    except Exception as error:  # the cache is missing and the download failed
        st.error(f"The prices could not be loaded: {error}")
        st.stop()
    start, end = date_range("Dates", frame.index[0], frame.index[-1], 730, "prices_dates")
    shown = frame.loc[start:end].reset_index().rename(columns={"index": "date"})
    if shown.empty:
        st.info("There are no trading days in that range.")
        st.stop()

    lines = shown.melt(
        id_vars="date",
        value_vars=["close", "sma_10", "sma_50"],
        var_name="series",
        value_name="price",
    )
    lines["series"] = lines["series"].map({"close": "Close", "sma_10": "10-day average", "sma_50": "50-day average"})
    colours = {"Close": INK, "10-day average": "#2a6fdb", "50-day average": "#d9730d"}
    band = (
        alt.Chart(shown)
        .mark_area(opacity=0.12, color=MUTED)
        .encode(x="date:T", y=alt.Y("bollinger_lower:Q", title=None), y2="bollinger_upper:Q")
    )
    price = line_chart(lines, "price", "Price (USD)", colours)
    show_chart(band + price, "AAPL close with 10 and 50 day averages and Bollinger bands")
    st.caption("The grey band is the Bollinger band: 20-day average plus and minus two standard deviations.")

    rsi = alt.Chart(shown).mark_line(color=INK, strokeWidth=1.5).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("rsi_14:Q", title="RSI (14)", scale=alt.Scale(domain=[0, 100])),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("rsi_14:Q", title="RSI", format=".1f")],
    )
    levels = alt.Chart(pd.DataFrame({"level": [30, 70]})).mark_rule(strokeDash=[4, 3], color=MUTED).encode(y="level:Q")
    show_chart((rsi + levels).properties(height=160), "Relative strength index with lines at 30 and 70")

    macd = shown.melt(id_vars="date", value_vars=["macd", "macd_signal"], var_name="series", value_name="value")
    macd["series"] = macd["series"].map({"macd": "MACD", "macd_signal": "Signal"})
    show_chart(
        line_chart(macd, "value", "MACD (USD)", {"MACD": INK, "Signal": "#d9730d"}).properties(height=200),
        "MACD and its signal line",
    )

    volume = alt.Chart(shown).mark_bar(color=MUTED).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("volume:Q", title="Volume"),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("volume:Q", title="Volume", format=",.0f")],
    )
    show_chart(volume.properties(height=140), "Daily trading volume")

    with st.expander("Table"):
        st.dataframe(shown.set_index("date").round(4), width="stretch")
    st.caption(LIMITS)


def returns_page() -> None:
    st.title("Return forecasts")
    st.caption("Each model predicts tomorrow's return from what is known today; the price is today's close times that return.")
    try:
        results, _ = load_results()
    except FileNotFoundError as error:
        st.error(f"A results file is missing ({Path(error.filename).name}). Run the notebooks in order.")
        st.stop()
    st.info(browse.verdict(results))

    daily = load_daily(export.RETURNS_FILE, tuple(export.RETURNS_DAY))
    if daily is None:
        missing_daily(export.RETURNS_FILE)
    else:
        table, methods = daily
        default = [m for m in (browse.NAIVE, "multivariate LSTM") if m in methods]
        chosen = st.multiselect("Models", methods, default=default, max_selections=4)
        start, end = date_range("Dates", table["date"].min(), table["date"].max(), 90, "returns_dates")
        long = browse.predicted_prices(table, chosen, start, end)
        colours = {browse.ACTUAL_PRICE: INK}
        colours.update({m: MUTED if m == browse.NAIVE else colour_of(m, RETURN_COLOURS) for m in chosen})
        show_chart(
            line_chart(long, "price", "Next close (USD)", colours, dashed=(browse.NAIVE,)),
            "Actual next close and the forecast of each chosen model",
        )
        st.caption(
            "The forecast lines sit almost on top of the naive line because every model predicts a "
            "return close to zero. They follow the price; they do not call its moves."
        )
        with st.expander("Table"):
            st.dataframe(long.pivot(index="date", columns="series", values="price").round(2), width="stretch")

    st.subheader("Scores on the test period")
    shown = results.set_index("model")[
        ["mae_return", "direction_accuracy", "mae_vs_naive", "mae_vs_naive_low", "mae_vs_naive_high"]
    ]
    shown.columns = [
        "Mean absolute error (return)",
        "Right direction",
        "Error minus naive",
        "95% interval low",
        "95% interval high",
    ]
    st.dataframe(shown, width="stretch")
    st.caption("Lower error is better. A difference counts only if its interval excludes zero. " + SEED_NOTE)
    st.caption(LIMITS)


def volatility_page() -> None:
    st.title("Volatility")
    st.caption("How large tomorrow's move will be, whatever its direction. Shown as daily volatility in percent.")
    try:
        _, results = load_results()
    except FileNotFoundError as error:
        st.error(f"A results file is missing ({Path(error.filename).name}). Run notebook 07.")
        st.stop()
    winners = browse.beating_har(results)
    st.info(
        "Better than HAR, with an interval below zero: " + ", ".join(winners) + "."
        if winners
        else "No method beats HAR by more than the noise."
    )

    daily = load_daily(export.VARIANCE_FILE, tuple(export.VARIANCE_DAY))
    if daily is None:
        missing_daily(export.VARIANCE_FILE)
    else:
        table, methods = daily
        options = [m for m in VOLATILITY_COLOURS if m in methods]
        default = [m for m in ("HAR", "HAR with indicators") if m in options]
        chosen = st.multiselect("Methods", options, default=default)
        start, end = date_range("Dates", table["date"].min(), table["date"].max(), 120, "volatility_dates")
        long = browse.forecast_volatility(table, chosen, start, end)
        colours = {browse.ACTUAL_VOLATILITY: INK, **{m: VOLATILITY_COLOURS[m] for m in chosen}}
        show_chart(
            line_chart(long, "volatility", "Daily volatility (%)", colours),
            "Estimated actual volatility and the forecast of each chosen method",
        )
        st.caption(
            "The actual line is itself an estimate (squared overnight return plus the Garman-Klass "
            "range estimate), so it is jumpy even when the forecasts are good."
        )
        with st.expander("Table"):
            st.dataframe(long.pivot(index="date", columns="series", values="volatility").round(3), width="stretch")

    st.subheader("Scores on the test period")
    shown = results.set_index("model")[
        ["qlike", "qlike_vs_reference", "qlike_vs_reference_low", "qlike_vs_reference_high", "days"]
    ]
    shown.columns = ["QLIKE", "Minus HAR", "95% interval low", "95% interval high", "Days"]
    st.dataframe(shown, width="stretch")
    st.caption("QLIKE: lower is better. 'Minus HAR' below zero means better than HAR. " + SEED_NOTE)
    st.caption(LIMITS)

