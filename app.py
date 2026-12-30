"""Indian stock market chatbot: IPO, investment and intraday analysis.

Install:  pip install streamlit yfinance pandas
Run:      streamlit run india_stock_bot.py

Data: Yahoo Finance (free; can be delayed or incomplete). Not investment advice.
To improve the bot, change the settings and rules below.
"""
import hmac
import re
from datetime import time, timedelta

import pandas as pd
import streamlit as st
import yfinance as yf

# ---------------- SETTINGS (change as you like) ----------------
WATCHLIST = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL", "ITC",
    "LT", "HINDUNILVR", "AXISBANK", "KOTAKBANK", "MARUTI", "SUNPHARMA", "TITAN",
    "ASIANPAINT", "NTPC", "TATASTEEL", "WIPRO", "BAJFINANCE",
]
# Banks and finance companies get their own rules (add more symbols here)
FINANCIALS = {
    "HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK", "BAJFINANCE", "BAJAJFINSV",
    "INDUSINDBK", "BANKBARODA", "PNB", "CANBK", "IDFCFIRSTB", "FEDERALBNK", "AUBANK",
    "SHRIRAMFIN", "CHOLAFIN", "MUTHOOTFIN",
}
REWARD_RISK = 2.0      # intraday target = 2 x risk
ATR_MULTIPLE = 1.5     # intraday stop-loss distance limit
IPO_COLUMNS = ["Name", "QIB (x)", "Total (x)", "GMP %", "IPO P/E", "Peer P/E",
               "Profit growth %", "OFS %"]
SKIP = {"ANALYSE", "ANALYZE", "ANALYSIS", "STOCK", "SHARE", "BATAO", "KA", "KI", "KE",
        "KARO", "DIKHAO", "OF", "FOR", "THE", "ME", "AUR", "HAI"}


# ---------------- DATA ----------------
def from_statements(stock, price):
    """Ratios from the latest annual statements. Missing figures are left out."""
    def table(name):
        try:
            frame = getattr(stock, name)
            return frame[sorted(frame.columns, reverse=True)]
        except Exception:
            return pd.DataFrame()

    def item(frame, row, year=0):
        if row not in frame.index or frame.shape[1] <= year:
            return None
        value = frame.loc[row].iloc[year]
        return None if pd.isna(value) else float(value)

    income, balance = table("income_stmt"), table("balance_sheet")
    profit = item(income, "Net Income")
    revenue, before = item(income, "Total Revenue"), item(income, "Total Revenue", 1)
    equity, debt = item(balance, "Stockholders Equity"), item(balance, "Total Debt")
    eps = item(income, "Diluted EPS")
    out = {}
    if profit is not None and equity and equity > 0:
        out["returnOnEquity"] = profit / equity
    if profit is not None and revenue and revenue > 0:
        out["profitMargins"] = profit / revenue
    if debt is not None and equity and equity > 0:
        out["debtToEquity"] = 100 * debt / equity
    if revenue is not None and before and before > 0:
        out["revenueGrowth"] = revenue / before - 1
    # Skip P/E if the company reports in another currency (e.g. USD)
    if eps and eps > 0 and price / eps < 500:
        out["trailingPE"] = price / eps
    assets, shares = item(balance, "Total Assets"), item(balance, "Ordinary Shares Number")
    old_profit = item(income, "Net Income", 1)
    if profit is not None and assets and assets > 0:
        out["returnOnAssets"] = profit / assets
    if profit is not None and old_profit and old_profit > 0:
        out["earningsGrowth"] = profit / old_profit - 1
    if equity and equity > 0 and shares and 0.05 < price * shares / equity < 100:
        out["priceToBook"] = price * shares / equity
    return out


@st.cache_data(ttl=900)
def load_daily(symbol):
    stock = yf.Ticker(symbol + ".NS")
    prices = stock.history(period="2y")
    if prices.empty:
        raise ValueError("data nahi mila")
    try:
        info = dict(stock.info or {})
    except Exception:
        info = {}
    # Yahoo often blocks "info" on cloud servers: work it out from the statements
    for key, value in from_statements(stock, float(prices["Close"].dropna().iloc[-1])).items():
        if info.get(key) is None:
            info[key] = value
    return prices, info


@st.cache_data(ttl=60)
def load_intraday(symbol):
    prices = yf.Ticker(symbol + ".NS").history(period="5d", interval="5m")
    if prices.empty:
        raise ValueError("intraday data nahi mila")
    return prices.tz_convert("Asia/Kolkata")


# ---------------- INVESTMENT ANALYSIS ----------------
def rsi(close, period=14):
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def fundamental_checks(info, financial=False):
    """Each rule: True = pass, False = fail, None = no data."""
    def check(key, rule):
        value = info.get(key)
        return None if value is None else bool(rule(value))

    if financial:
        return {
            "Return on equity > 12%": check("returnOnEquity", lambda v: v > 0.12),
            "Return on assets > 1%": check("returnOnAssets", lambda v: v > 0.01),
            "Profit growth > 10%": check("earningsGrowth", lambda v: v > 0.10),
            "P/E 0 se 25 ke beech": check("trailingPE", lambda v: 0 < v <= 25),
            "Price/Book 0 se 3 ke beech": check("priceToBook", lambda v: 0 < v <= 3),
        }
    return {
        "Return on equity > 15%": check("returnOnEquity", lambda v: v > 0.15),
        "Profit margin > 10%": check("profitMargins", lambda v: v > 0.10),
        "Debt/equity < 1": check("debtToEquity", lambda v: v < 100),
        "Revenue growth > 10%": check("revenueGrowth", lambda v: v > 0.10),
        "P/E 0 se 30 ke beech": check("trailingPE", lambda v: 0 < v <= 30),
    }


def technical_checks(close):
    last = close.iloc[-1]
    ma50 = close.rolling(50).mean().iloc[-1]
    ma200 = close.rolling(200).mean().iloc[-1]
    strength = rsi(close).iloc[-1]
    enough = not pd.isna(ma200)
    return {
        "Price > 50-day average": bool(last > ma50) if enough else None,
        "Price > 200-day average": bool(last > ma200) if enough else None,
        "50-day > 200-day average": bool(ma50 > ma200) if enough else None,
        "RSI 40 se 70 ke beech": None if pd.isna(strength) else bool(40 <= strength <= 70),
    }


def rate(symbol):
    prices, info = load_daily(symbol)
    fundamental = fundamental_checks(info, symbol in FINANCIALS)
    technical = technical_checks(prices["Close"].dropna())
    every = list(fundamental.values()) + list(technical.values())
    known = [v for v in every if v is not None]
    return {
        "Share": symbol,
        "Type": "Bank/Finance" if symbol in FINANCIALS else "Company",
        "Price": round(float(prices["Close"].dropna().iloc[-1]), 2),
        "Score %": round(100 * sum(known) / len(known)) if known else 0,
        "Fundamental": f"{sum(v is True for v in fundamental.values())}/5",
        "Technical": f"{sum(v is True for v in technical.values())}/4",
        "Data": f"{len(known)}/9",
    }, fundamental, technical, prices


# ---------------- INTRADAY ----------------
def intraday_plan(prices, now):
    """Opening range (first 15 min) breakout, confirmed by VWAP."""
    finished = prices[prices.index + timedelta(minutes=5) <= now]
    today = finished[finished.index.date == now.date()]
    if len(today) < 4:
        return {"Signal": "WAIT", "Reason": "Aaj ka data abhi kam hai (9:35 ke baad dekhein)"}
    if now - today.index[-1] > timedelta(minutes=12):
        return {"Signal": "NO TRADE", "Reason": "Data purana hai ya market band hai"}
    if not time(9, 35) <= now.time() <= time(14, 45):
        return {"Signal": "NO TRADE", "Reason": "Naya trade sirf 9:35 se 2:45 ke beech"}

    high = today["High"].iloc[:3].max()
    low = today["Low"].iloc[:3].min()
    typical = (today["High"] + today["Low"] + today["Close"]) / 3
    volume = today["Volume"].sum()
    if volume == 0:
        return {"Signal": "NO TRADE", "Reason": "Volume data nahi hai"}
    vwap = (typical * today["Volume"]).sum() / volume
    previous = finished["Close"].shift()
    true_range = pd.concat([finished["High"] - finished["Low"],
                            (finished["High"] - previous).abs(),
                            (finished["Low"] - previous).abs()], axis=1).max(axis=1)
    atr = true_range.tail(14).mean()
    last = today["Close"].iloc[-1]

    if last > high and last > vwap:
        side, entry = "BUY", high
        stop = max(low, entry - ATR_MULTIPLE * atr)
    elif last < low and last < vwap:
        side, entry = "SELL (short)", low
        stop = min(high, entry + ATR_MULTIPLE * atr)
    else:
        return {"Signal": "WAIT",
                "Reason": f"Breakout nahi: {high:.2f} ke upar ya {low:.2f} ke neeche ka wait"}
    risk = abs(entry - stop)
    if risk <= 0:
        return {"Signal": "NO TRADE", "Reason": "Range bahut chhoti hai"}
    direction = 1 if side == "BUY" else -1
    if (last - entry) * direction > 0.5 * risk:
        return {"Signal": "NO TRADE", "Reason": f"Price entry {entry:.2f} se door nikal gaya"}
    return {"Signal": side, "Entry": round(float(entry), 2), "Stop-loss": round(float(stop), 2),
            "Exit (target)": round(float(entry + direction * REWARD_RISK * risk), 2),
            "Reason": "Opening range breakout + VWAP. 3:10 tak exit karein."}


# ---------------- IPO ----------------
def ipo_score(row):
    """Score out of 100. A blank field gets 0 points."""
    def value(name):
        number = pd.to_numeric(row.get(name), errors="coerce")
        return None if pd.isna(number) else float(number)

    def points(number, levels):
        if number is None:
            return 0
        return next((score for limit, score in levels if number >= limit), 0)

    score = points(value("QIB (x)"), [(50, 30), (10, 20), (2, 10)])
    score += points(value("Total (x)"), [(20, 15), (5, 10), (1, 5)])
    score += points(value("GMP %"), [(30, 20), (10, 12), (0.01, 5)])
    score += points(value("Profit growth %"), [(20, 10), (0.01, 5)])
    price, peer = value("IPO P/E"), value("Peer P/E")
    if price and peer and price > 0 and peer > 0:
        score += 20 if price <= peer else 10 if price <= 1.25 * peer else 0
    sale = value("OFS %")
    if sale is not None and sale <= 50:
        score += 5
    return score


def show_ipo():
    st.write("IPO ki jaankari NSE/BSE aur prospectus (RHP) se bharein. "
             "Subscription aakhri din ka daalein. GMP unofficial hota hai.")
    upload = st.file_uploader("Pehle save ki hui IPO list (CSV)", type="csv")
    start = pd.read_csv(upload) if upload else pd.DataFrame(columns=IPO_COLUMNS)
    start = start.reindex(columns=IPO_COLUMNS)
    types = {c: "float" for c in IPO_COLUMNS[1:]}
    table = st.data_editor(start.astype(types), num_rows="dynamic", key="ipo")
    table = table.dropna(subset=["Name"])
    if table.empty:
        return
    result = table.copy()
    result["Score"] = [ipo_score(row) for _, row in table.iterrows()]
    result["Listing gain"] = ["Strong" if s >= 70 else "Average" if s >= 45 else "Weak"
                              for s in result["Score"]]
    result = result.sort_values("Score", ascending=False)
    st.dataframe(result[["Name", "Score", "Listing gain"]], hide_index=True)
    st.download_button("List save karein", table.to_csv(index=False), "ipo_list.csv")


# ---------------- CHAT ----------------
def symbols_in(text):
    words = re.findall(r"[A-Z0-9&\-]+", text.upper())
    return [w for w in words if w not in SKIP and w not in {"INTRADAY", "INVEST", "INVESTMENT",
            "BEST", "KAUN", "SA", "SE", "LIYE", "K", "AAJ", "IPO"}]


def show_investment(symbols):
    if symbols:
        for symbol in symbols[:4]:
            try:
                row, fundamental, technical, prices = rate(symbol)
            except Exception as error:
                st.warning(f"{symbol}: {error}")
                continue
            st.subheader(f"{symbol}: {row['Score %']}% (data {row['Data']})")
            if all(v is None for v in fundamental.values()):
                st.warning("Fundamental data nahi mila. Yeh score sirf technical hai.")
            for title, checks in (("Fundamental", fundamental), ("Technical", technical)):
                marks = {True: "✅", False: "❌", None: "➖ data nahi:"}
                st.markdown(f"**{title}**\n\n" +
                            "\n".join(f"- {marks[v]} {k}" for k, v in checks.items()))
            close = prices["Close"]
            st.line_chart(pd.DataFrame({"Price": close, "50-day": close.rolling(50).mean(),
                                        "200-day": close.rolling(200).mean()}).tail(250))
        return
    rows, failed = [], []
    with st.spinner("Watchlist check ho rahi hai..."):
        for symbol in WATCHLIST:
            try:
                rows.append(rate(symbol)[0])
            except Exception:
                failed.append(symbol)
    if failed:
        st.warning("Data nahi mila: " + ", ".join(failed))
    if rows:
        st.write("Investment ke liye sabse zyada score wale (watchlist mein se):")
        complete = [r for r in rows if int(r["Data"].split("/")[0]) >= 8]
        if complete:
            st.dataframe(pd.DataFrame(complete).sort_values("Score %", ascending=False).head(5),
                         hide_index=True)
        skipped = [r["Share"] for r in rows if r not in complete]
        if skipped:
            st.warning("Adhoora data, ranking mein shamil nahi: " + ", ".join(skipped))
        st.caption("Bank/Finance ke niyam alag hain; NPA aur capital check nahi hote.")


def show_intraday(symbols):
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    rows = []
    with st.spinner("Intraday check ho raha hai..."):
        for symbol in symbols or WATCHLIST:
            try:
                plan = intraday_plan(load_intraday(symbol), now)
            except Exception as error:
                plan = {"Signal": "NO DATA", "Reason": str(error)}
            rows.append({"Share": symbol, **plan})
    table = pd.DataFrame(rows)
    if not symbols:
        trades = table[table["Signal"].isin(["BUY", "SELL (short)"])]
        if trades.empty:
            st.write("Abhi koi setup nahi hai. Trade na karna bhi theek faisla hai.")
            table = table.head(5)
        else:
            table = trades
    st.dataframe(table, hide_index=True)
    st.caption(f"Time: {now:%d-%m %H:%M}. Free data late ho sakta hai: order se pehle "
               "broker app mein live price milayein. Stop-loss zaroor lagayein.")


def reply(question):
    text = question.upper()
    if "IPO" in text:
        st.write("IPO tab mein jaankari bharein, wahan ranking dikhegi.")
    elif "INTRADAY" in text:
        show_intraday(symbols_in(text))
    elif "INVEST" in text or symbols_in(text):
        show_investment(symbols_in(text))
    else:
        st.write("Likhiye: `invest`, `intraday`, `TCS` ya `intraday SBIN`.")


def logged_in():
    if st.session_state.get("ok"):
        return True
    try:
        password = str(st.secrets["APP_PASSWORD"])
    except Exception:
        st.error("Secrets mein APP_PASSWORD daalein.")
        return False
    typed = st.text_input("Password", type="password")
    if typed and hmac.compare_digest(typed.encode(), password.encode()):
        st.session_state["ok"] = True
        st.rerun()
    elif typed:
        st.error("Galat password")
    return False


def main():
    st.set_page_config(page_title="India Stock Bot", page_icon="📈")
    st.title("India Stock Bot")
    st.caption("Sirf padhai aur research ke liye. Yeh SEBI-registered salah nahi hai.")
    if not logged_in():
        return
    st.warning("Free data late ho sakta hai. Intraday entry/exit par asli paisa na lagayein.")
    chat, ipo = st.tabs(["Chat", "IPO"])
    with ipo:
        show_ipo()
    with chat:
        question = st.text_input("Sawal likhiye", placeholder="invest / intraday / TCS")
        if question:
            reply(question)


if __name__ == "__main__":
    main()
