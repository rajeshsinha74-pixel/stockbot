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
# Nifty 50 (30 Sep 2026 se: BSE aaya, Wipro nikla). Har 6 mahine mein list badalti hai.
NIFTY50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO",
    "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL", "BSE", "CIPLA", "COALINDIA", "DRREDDY",
    "EICHERMOT", "ETERNAL", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HINDALCO",
    "HINDUNILVR", "ICICIBANK", "INDIGO", "INFY", "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK",
    "LT", "M&M", "MARUTI", "MAXHEALTH", "NESTLEIND", "NTPC", "ONGC", "POWERGRID", "RELIANCE",
    "SBILIFE", "SHRIRAMFIN", "SBIN", "SUNPHARMA", "TCS", "TATACONSUM", "TMPV", "TATASTEEL",
    "TECHM", "TITAN", "TRENT", "ULTRACEMCO",
]
NAMES = {'ADANIENT': 'Adani Enterprises', 'ADANIPORTS': 'Adani Ports', 'APOLLOHOSP': 'Apollo Hospitals', 'ASIANPAINT': 'Asian Paints', 'AXISBANK': 'Axis Bank', 'BAJAJ-AUTO': 'Bajaj Auto', 'BAJFINANCE': 'Bajaj Finance', 'BAJAJFINSV': 'Bajaj Finserv', 'BEL': 'Bharat Electronics', 'BHARTIARTL': 'Bharti Airtel', 'BSE': 'BSE Ltd', 'CIPLA': 'Cipla', 'COALINDIA': 'Coal India', 'DRREDDY': "Dr. Reddy's Laboratories", 'EICHERMOT': 'Eicher Motors', 'ETERNAL': 'Eternal (Zomato)', 'GRASIM': 'Grasim Industries', 'HCLTECH': 'HCL Technologies', 'HDFCBANK': 'HDFC Bank', 'HDFCLIFE': 'HDFC Life', 'HINDALCO': 'Hindalco', 'HINDUNILVR': 'Hindustan Unilever', 'ICICIBANK': 'ICICI Bank', 'INDIGO': 'InterGlobe Aviation (IndiGo)', 'INFY': 'Infosys', 'ITC': 'ITC', 'JIOFIN': 'Jio Financial', 'JSWSTEEL': 'JSW Steel', 'KOTAKBANK': 'Kotak Mahindra Bank', 'LT': 'Larsen & Toubro', 'M&M': 'Mahindra & Mahindra', 'MARUTI': 'Maruti Suzuki', 'MAXHEALTH': 'Max Healthcare', 'NESTLEIND': 'Nestle India', 'NTPC': 'NTPC', 'ONGC': 'ONGC', 'POWERGRID': 'Power Grid', 'RELIANCE': 'Reliance Industries', 'SBILIFE': 'SBI Life', 'SHRIRAMFIN': 'Shriram Finance', 'SBIN': 'State Bank of India', 'SUNPHARMA': 'Sun Pharma', 'TCS': 'Tata Consultancy Services', 'TATACONSUM': 'Tata Consumer', 'TMPV': 'Tata Motors Passenger Vehicles', 'TATASTEEL': 'Tata Steel', 'TECHM': 'Tech Mahindra', 'TITAN': 'Titan', 'TRENT': 'Trent', 'ULTRACEMCO': 'UltraTech Cement'}
# Intraday ke liye chhoti list (poori list bahut slow hogi)
WATCHLIST = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL", "ITC",
    "LT", "HINDUNILVR", "AXISBANK", "KOTAKBANK", "MARUTI", "SUNPHARMA", "TITAN",
    "ASIANPAINT", "NTPC", "TATASTEEL", "BAJFINANCE", "M&M",
]
# Banks and finance companies get their own rules (add more symbols here)
FINANCIALS = {
    "HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK", "BAJFINANCE", "BAJAJFINSV",
    "INDUSINDBK", "BANKBARODA", "PNB", "CANBK", "IDFCFIRSTB", "FEDERALBNK", "AUBANK",
    "SHRIRAMFIN", "CHOLAFIN", "MUTHOOTFIN", "JIOFIN",
}
REWARD_RISK = 2.0      # intraday target = 2 x risk
ATR_MULTIPLE = 1.5     # intraday stop-loss distance limit
IPO_COLUMNS = ["Name", "QIB (x)", "Total (x)", "GMP %", "IPO P/E", "Peer P/E",
               "Profit growth %", "OFS %"]
SKIP = {"ANALYSE", "ANALYZE", "ANALYSIS", "STOCK", "SHARE", "BATAO", "KA", "KI", "KE",
        "KARO", "DIKHAO", "NIFTY", "NIFTY50", "OF", "FOR", "THE", "ME", "AUR", "HAI"}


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


def actual_values(info, close):
    """The real number behind each rule, as text."""
    def show(key, scale=1.0, unit=""):
        value = info.get(key)
        return None if value is None else f"{value * scale:,.2f}{unit}"

    last = close.iloc[-1]
    ma50 = close.rolling(50).mean().iloc[-1]
    ma200 = close.rolling(200).mean().iloc[-1]
    strength = rsi(close).iloc[-1]
    roe = show("returnOnEquity", 100, "%")
    price_earning = show("trailingPE")
    return {
        "Return on equity > 15%": roe,
        "Return on equity > 12%": roe,
        "Return on assets > 1%": show("returnOnAssets", 100, "%"),
        "Profit margin > 10%": show("profitMargins", 100, "%"),
        "Profit growth > 10%": show("earningsGrowth", 100, "%"),
        "Revenue growth > 10%": show("revenueGrowth", 100, "%"),
        "Debt/equity < 1": show("debtToEquity", 0.01),
        "P/E 0 se 30 ke beech": price_earning,
        "P/E 0 se 25 ke beech": price_earning,
        "Price/Book 0 se 3 ke beech": show("priceToBook"),
        "Price > 50-day average": f"price {last:,.2f}, average {ma50:,.2f}",
        "Price > 200-day average": f"price {last:,.2f}, average {ma200:,.2f}",
        "50-day > 200-day average": f"50-day {ma50:,.2f}, 200-day {ma200:,.2f}",
        "RSI 40 se 70 ke beech": f"RSI {strength:,.1f}",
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


def intraday_plan_v2(prices, now):
    """Fewer, stricter trades: the old rule plus time, trend and volume filters."""
    plan = intraday_plan(prices, now)
    if plan["Signal"] not in ("BUY", "SELL (short)"):
        return plan
    finished = prices[prices.index + timedelta(minutes=5) <= now]
    dates = finished.index.date
    today, before = finished[dates == now.date()], finished[dates < now.date()]
    last = today["Close"].iloc[-1]
    side = 1 if plan["Signal"] == "BUY" else -1
    reason = None
    if now.time() > time(11, 30):
        reason = "11:30 ke baad naya trade nahi"
    elif before.empty or (last - before["Close"].iloc[-1]) * side <= 0:
        reason = "Kal ke close ke hisaab se trend saath nahi"
    elif today["Volume"].iloc[-1] < 1.5 * today["Volume"].iloc[:-1].mean():
        reason = "Breakout par volume kam hai"
    return {"Signal": "NO TRADE", "Reason": reason} if reason else plan


# ---------------- BACKTEST ----------------
@st.cache_data(ttl=3600)
def load_history_5min(symbol):
    prices = yf.Ticker(symbol + ".NS").history(period="60d", interval="5m")
    if prices.empty:
        raise ValueError("data nahi mila")
    return prices.tz_convert("Asia/Kolkata")


def backtest(prices, cost_percent, rule=intraday_plan):
    """Replay the intraday rule, at most one trade per day.

    Buy/sell happens at the OPEN of the candle after the signal (what you could really get).
    If stop-loss and target are in the same candle, stop-loss is assumed to hit first.
    Whatever is still open is closed at 3:10.
    """
    trades, done, dates = [], set(), prices.index.date
    for i in range(len(prices) - 1):
        stamp = prices.index[i]
        now = stamp + timedelta(minutes=5)
        day = dates[i]
        if day in done or not time(9, 35) <= now.time() <= time(14, 45):
            continue
        plan = rule(prices.iloc[max(0, i - 100):i + 1], now)
        if plan["Signal"] not in ("BUY", "SELL (short)") or dates[i + 1] != day:
            continue
        side = 1 if plan["Signal"] == "BUY" else -1
        stop, target = plan["Stop-loss"], plan["Exit (target)"]
        entry = float(prices["Open"].iloc[i + 1])
        if (entry - stop) * side <= 0 or (target - entry) * side <= 0:
            continue
        done.add(day)
        later = prices.iloc[i + 1:]
        later = later[(later.index.date == day) & (later.index.time < time(15, 10))]
        price, result = float(later["Close"].iloc[-1]), "Time exit"
        for _, candle in later.iterrows():
            worst = candle["Low"] if side == 1 else candle["High"]
            best = candle["High"] if side == 1 else candle["Low"]
            if (worst - stop) * side <= 0:
                # a gap through the stop fills at the open, which is worse
                price = min(stop, candle["Open"]) if side == 1 else max(stop, candle["Open"])
                result = "Stop-loss"
                break
            if (best - target) * side >= 0:
                price, result = target, "Target"
                break
        gross = (price - entry) * side / entry * 100
        trades.append({"Date": day, "Side": plan["Signal"], "Entry": round(entry, 2),
                       "Exit": round(float(price), 2), "Result": result,
                       "Gross %": gross, "Net %": gross - cost_percent})
    return trades


def show_backtest():
    st.write("Intraday niyam ko pichhle lagbhag 60 din par chala kar dekhein. Order nahi lagta.")
    choice = st.selectbox("Share", ["Sabhi 20 shares"] + WATCHLIST)
    amount = st.number_input("Har trade mein kitne rupaye", value=10000, min_value=1000,
                             step=1000)
    cost = st.number_input("Har trade ka kharcha % (brokerage + tax + price ka farak)",
                           value=0.10, min_value=0.0, step=0.05,
                           help="Andaaza hai. Apne broker ke hisaab se badlein.")
    if not st.button("Backtest chalayein"):
        return
    symbols = WATCHLIST if choice.startswith("Sabhi") else [choice]
    trades, new_trades, failed = [], [], []
    progress = st.progress(0.0, text="Backtest chal raha hai...")
    for count, symbol in enumerate(symbols, 1):
        try:
            history = load_history_5min(symbol)
            trades += [{"Share": symbol, **t} for t in backtest(history, cost)]
            new_trades += [{"Share": symbol, **t}
                           for t in backtest(history, cost, intraday_plan_v2)]
        except Exception:
            failed.append(symbol)
        progress.progress(count / len(symbols), text=f"{count}/{len(symbols)}: {symbol}")
    progress.empty()
    if failed:
        st.warning("Data nahi mila: " + ", ".join(failed))
    if not trades:
        st.write("Koi trade nahi mila.")
        return
    days = sorted({t["Date"] for t in trades})
    middle = days[len(days) // 2]
    compare = []
    for label, found in (("Purana", trades), ("Naya", new_trades)):
        money = [(t["Date"], t["Net %"] * amount / 100, t["Gross %"] * amount / 100,
                  t["Net %"] > 0) for t in found]
        compare.append({
            "Niyam": label, "Trades": len(money),
            "Jeet %": round(100 * sum(m[3] for m in money) / len(money)) if money else 0,
            "Kharche se pehle": round(sum(m[2] for m in money)),
            "Kharche ke baad": round(sum(m[1] for m in money)),
            "Pehla aadha": round(sum(m[1] for m in money if m[0] < middle)),
            "Doosra aadha": round(sum(m[1] for m in money if m[0] >= middle)),
        })
    st.subheader("Purana vs Naya (rupaye)")
    st.dataframe(pd.DataFrame(compare).set_index("Niyam").T)
    new = compare[1]
    if new["Pehla aadha"] > 0 and new["Doosra aadha"] > 0:
        st.info("Naya niyam dono hisson mein fayde mein raha. Ab paper trading karein.")
    else:
        st.error("Naya niyam dono hisson mein fayde mein nahi raha. Asli paisa na lagayein.")
    sides = []
    for label, found in (("Purana", trades), ("Naya", new_trades)):
        for side, title in (("BUY", "BUY"), ("SELL (short)", "SHORT")):
            chosen = [t for t in found if t["Side"] == side]
            count = len(chosen)
            before = sum(t["Gross %"] for t in chosen) * amount / 100
            after = sum(t["Net %"] for t in chosen) * amount / 100
            sides.append({
                "Niyam": label, "Taraf": title, "Trades": count,
                "Jeet %": round(100 * sum(t["Net %"] > 0 for t in chosen) / count) if count else 0,
                "Kharche se pehle": round(before), "Kharche ke baad": round(after),
                "Har trade (pehle)": round(before / count, 2) if count else 0,
            })
    st.subheader("BUY vs SHORT (rupaye)")
    st.dataframe(pd.DataFrame(sides), hide_index=True)
    st.write("Neeche ki jaankari **naye niyam** ki hai.")
    trades = new_trades
    if not trades:
        st.write("Naye niyam mein koi trade nahi mila.")
        return
    table = pd.DataFrame(trades).sort_values("Date", kind="stable")
    net = (table["Net %"] * amount / 100).sum()
    gross = (table["Gross %"] * amount / 100).sum()
    wins = (table["Net %"] > 0).mean() * 100
    total = table.groupby("Date")["Net %"].sum().mul(amount / 100).cumsum()
    fall = (total - total.cummax().clip(lower=0)).min()

    if net > 0:
        st.success(f"Is samay mein kharche ke baad fayda: Rs {net:,.0f}")
    else:
        st.error(f"Is samay mein kharche ke baad nuksaan: Rs {-net:,.0f}")
    first, second = st.columns(2)
    first.metric("Kul trades", len(table))
    second.metric("Jeetne wale trades", f"{wins:.0f}%")
    first.metric("Kharche se pehle", f"Rs {gross:,.0f}")
    second.metric("Sabse badi girawat", f"Rs {-fall:,.0f}")
    st.caption(f"{table['Date'].min()} se {table['Date'].max()} tak. Din ke hisaab se kul "
               "fayda/nuksaan:")
    st.line_chart(total.rename("Rupaye"))
    with st.expander("Har trade dekhein"):
        st.dataframe(table.round(2), hide_index=True)
    st.caption("Sirf kuch hafton ka test hai. Fayda dikhe to bhi aage fayda hona pakka nahi.")


# ---------------- INVESTMENT TEST ----------------
@st.cache_data(ttl=21600)
def load_long_close(symbol):
    prices = yf.Ticker(symbol).history(period="5y")
    if prices.empty:
        raise ValueError("data nahi mila")
    close = prices["Close"].dropna()
    close.index = pd.DatetimeIndex(close.index.date)
    return close


def monthly_test(close, cost_percent):
    """Each month hold, in equal parts, the shares passing all 4 technical rules.

    Signal: last close of the month. Trade: next day's close (no peeking ahead).
    Returns monthly returns of the rule and of simply holding every share equally.
    """
    signals = pd.DataFrame(False, index=close.index, columns=close.columns)
    ready = pd.DataFrame(False, index=close.index, columns=close.columns)
    for symbol in close.columns:
        price = close[symbol].dropna()
        ma50, ma200 = price.rolling(50).mean(), price.rolling(200).mean()
        strength = rsi(price)
        passed = (price > ma50) & (price > ma200) & (ma50 > ma200) & strength.between(40, 70)
        signals.loc[price.index, symbol] = passed
        ready.loc[price.index, symbol] = ma200.notna()

    month = close.index.to_period("M")
    ends = [i for i in range(len(close) - 1) if month[i] != month[i + 1]]
    ends = [i for i in ends if ready.iloc[i].any()]
    held = pd.Series(0.0, index=close.columns)
    rows = []
    for this, following in zip(ends, ends[1:]):
        start, stop = this + 1, following + 1
        usable = ready.iloc[this] & close.iloc[start].notna() & close.iloc[stop].notna()
        picks = signals.iloc[this] & usable
        weights = picks.astype(float) / picks.sum() if picks.any() else picks.astype(float)
        cost = (weights - held).abs().sum() * cost_percent / 100
        change = (close.iloc[stop] / close.iloc[start]).where(usable, 1.0)
        growth = 1 + (weights * (change - 1)).sum()
        held = weights * change / growth
        rows.append({"Date": close.index[stop], "start": close.index[start],
                     "Hamara niyam": growth * (1 - cost) - 1,
                     "Sabhi 50 barabar": change[usable].mean() - 1,
                     "shares": int(picks.sum())})
    return pd.DataFrame(rows)


def yearly(returns):
    return ((1 + returns).prod() ** (12 / len(returns)) - 1) * 100


def worst_fall(returns):
    value = (1 + returns).cumprod()
    return (value / value.cummax().clip(lower=1) - 1).min() * 100


def show_investment_test():
    st.write("Har mahine technical niyam 4/4 wale Nifty 50 shares rakhne par kya hota? "
             "Fundamental niyam ismein **nahi** hain (purana data free mein nahi milta).")
    cost = st.number_input("Khareedne ya bechne ka kharcha %", value=0.20, min_value=0.0,
                           step=0.05, help="Andaaza. Capital gains tax ismein nahi hai.")
    if not st.button("Investment test chalayein"):
        return
    data, failed = {}, []
    progress = st.progress(0.0, text="5 saal ka data aa raha hai...")
    for count, symbol in enumerate(NIFTY50, 1):
        try:
            data[symbol] = load_long_close(symbol + ".NS")
        except Exception:
            failed.append(symbol)
        progress.progress(count / len(NIFTY50), text=f"{count}/{len(NIFTY50)}: {symbol}")
    progress.empty()
    if failed:
        st.warning("Data nahi mila: " + ", ".join(failed))
    if len(data) < 30:
        st.error("Bahut kam shares ka data mila. Thodi der baad dobara chalayein.")
        return
    result = monthly_test(pd.DataFrame(data).sort_index(), cost)
    if len(result) < 24:
        st.error("Test ke liye data kam hai.")
        return
    names = ["Hamara niyam", "Sabhi 50 barabar"]
    try:
        index = load_long_close("^NSEI")
        result["Nifty 50 index"] = (index.asof(pd.DatetimeIndex(result["Date"])).values /
                                    index.asof(pd.DatetimeIndex(result["start"])).values - 1)
        names.append("Nifty 50 index")
    except Exception:
        st.warning("Nifty index ka data nahi mila.")
    half = len(result) // 2
    table = {name: {
        "Saalana return %": yearly(result[name]),
        "Pehla aadha (saalana %)": yearly(result[name].iloc[:half]),
        "Doosra aadha (saalana %)": yearly(result[name].iloc[half:]),
        "Sabse badi girawat %": worst_fall(result[name]),
        "Rs 1,00,000 ban gaye": 100000 * (1 + result[name]).prod(),
    } for name in names}
    if all(table["Hamara niyam"][k] > table["Sabhi 50 barabar"][k] for k in
           ("Pehla aadha (saalana %)", "Doosra aadha (saalana %)")):
        st.success("Seedhi baat: purane data par price wala niyam kaam aaya. Guarantee nahi hai.")
    else:
        st.error("Seedhi baat: price wala niyam kaam nahi aaya. Ise dekhkar kharidein-bechein nahi.")
    st.caption(f"{result['start'].iloc[0]:%m-%Y} se {result['Date'].iloc[-1]:%m-%Y} tak. "
               f"Har mahine average {result['shares'].mean():.0f} shares.")
    st.dataframe(pd.DataFrame(table).round(1))
    mine, plain = table["Hamara niyam"], table["Sabhi 50 barabar"]
    halves = ("Pehla aadha (saalana %)", "Doosra aadha (saalana %)")
    if all(mine[k] > plain[k] for k in halves):
        st.success("Niyam dono hisson mein, sabhi 50 barabar rakhne se aage raha.")
    else:
        st.error("Niyam dono hisson mein aage nahi raha. Sirf ispar bharosa na karein.")
    st.line_chart((1 + result.set_index("Date")[names]).cumprod() * 100000)
    st.caption("Seema: aaj ki Nifty 50 list par test hai (jo company bahar ho gayi, woh ismein "
               "nahi), isliye return asliyat se zyada dikhte hain. Index mein dividend nahi gina. "
               "Sahi tulna 'Sabhi 50 barabar' se hai.")


# ---------------- IPO ----------------
def ipo_parts(row):
    """Points for each factor: (points or None if blank, maximum)."""
    def value(name):
        number = pd.to_numeric(row.get(name), errors="coerce")
        return None if pd.isna(number) else float(number)

    def points(number, levels):
        if number is None:
            return None
        return next((score for limit, score in levels if number >= limit), 0)

    price, peer = value("IPO P/E"), value("Peer P/E")
    valuation = None
    if price and peer and price > 0 and peer > 0:
        valuation = 20 if price <= peer else 10 if price <= 1.25 * peer else 0
    sale = value("OFS %")
    return {
        "QIB demand": (points(value("QIB (x)"), [(50, 30), (10, 20), (2, 10)]), 30),
        "Total subscription": (points(value("Total (x)"), [(20, 15), (5, 10), (1, 5)]), 15),
        "GMP": (points(value("GMP %"), [(30, 20), (10, 12), (0.01, 5)]), 20),
        "Valuation (P/E)": (valuation, 20),
        "Profit growth": (points(value("Profit growth %"), [(20, 10), (0.01, 5)]), 10),
        "OFS hissa": (None if sale is None else 5 if sale <= 50 else 0, 5),
    }


def ipo_score(row):
    """Score out of 100. A blank field gets 0 points."""
    return sum(p or 0 for p, _ in ipo_parts(row).values())


def ipo_advice(row):
    """Verdict from the score, and a listing gain estimate taken from GMP only."""
    filled = sum(p is not None for p, _ in ipo_parts(row).values())
    score = ipo_score(row)
    if filled < 4:
        verdict = "⚪ Jaankari kam hai, abhi keh nahi sakte"
    elif score >= 70:
        verdict = "🟢 Hamare niyamon par: invest ke layak"
    elif score >= 45:
        verdict = "🟡 Hamare niyamon par: soch-samajh kar"
    else:
        verdict = "🔴 Hamare niyamon par: layak nahi"
    gmp = pd.to_numeric(row.get("GMP %"), errors="coerce")
    gain = ("GMP bharein, tabhi andaaza milega" if pd.isna(gmp) else
            f"lagbhag {gmp:.0f}% (sirf GMP se, pakka nahi; nuksaan bhi ho sakta hai)")
    return verdict, gain


def show_ipo_manual():
    st.write("Ek IPO ki jaankari bharein aur button dabayein. Jo pata na ho, khaali chhod dein.")
    saved = st.session_state.setdefault("ipos", {})
    with st.form("ipo_form", clear_on_submit=True):
        name = st.text_input("IPO ka naam")
        entry = {
            "QIB (x)": st.number_input("QIB subscription (kitne guna)", value=None, min_value=0.0,
                                       help="NSE/BSE par IPO ke aakhri din ka data"),
            "Total (x)": st.number_input("Total subscription (kitne guna)", value=None,
                                         min_value=0.0),
            "GMP %": st.number_input("GMP % (price band ke upar kitna)", value=None,
                                     help="GMP 20 rupaye aur price 100 ho to 20. Yeh unofficial hai."),
            "IPO P/E": st.number_input("IPO ka P/E", value=None, help="Prospectus (RHP) mein"),
            "Peer P/E": st.number_input("Jaisi companies ka average P/E", value=None),
            "Profit growth %": st.number_input("Profit growth % (pichhla saal)", value=None),
            "OFS %": st.number_input("OFS hissa % (purane holders bech rahe)", value=None,
                                     min_value=0.0, max_value=100.0),
        }
        if st.form_submit_button("IPO jodein"):
            if name.strip():
                saved[name.strip()] = entry
            else:
                st.error("IPO ka naam likhein")
    with st.expander("Pehle save ki hui list kholein"):
        upload = st.file_uploader("CSV file", type="csv")
    rows = {}
    if upload:
        for old in pd.read_csv(upload).reindex(columns=IPO_COLUMNS).to_dict("records"):
            if isinstance(old["Name"], str):
                rows[old["Name"]] = old
    rows.update({n: {"Name": n, **e} for n, e in saved.items()})
    if not rows:
        return
    ranked = sorted(rows.values(), key=ipo_score, reverse=True)
    for row in ranked:
        score = ipo_score(row)
        verdict = "Strong" if score >= 70 else "Average" if score >= 45 else "Weak"
        parts = ipo_parts(row)
        blank = [k for k, (p, _) in parts.items() if p is None]
        st.subheader(f"{row['Name']}: {score}/100 ({verdict})")
        advice, gain = ipo_advice(row)
        st.markdown(f"**{advice}**\n\n**Listing gain andaaza:** {gain}")
        st.markdown("\n".join(
            f"- {k}: " + ("data nahi (0)" if p is None else str(p)) + f" / {top}"
            for k, (p, top) in parts.items()))
        if blank:
            st.caption("Khaali jaankari ko 0 point mile hain, isliye score kam dikh sakta hai.")
    st.download_button("List save karein", pd.DataFrame(ranked).to_csv(index=False),
                       "ipo_list.csv")
    if st.button("Bhari hui list saaf karein"):
        saved.clear()
        st.rerun()


# IPO data: haath se jama kiya hua, apne aap update NAHI hota.
# Peer P/E = RHP wali jaisi companies ka beech wala (median) P/E.
IPO_DATA_DATE = "31-12-2026"
IPO_DATA = [
    {"Name": "Shriram Food Industry", "QIB (x)": 23.03, "Total (x)": 12.51, "GMP %": 0.0,
     "IPO P/E": 14.81, "Peer P/E": 11.47, "Profit growth %": -24.3, "OFS %": 19.7,
     "listing": "2027-01-04", "actual": None,
     "note": "Profit ke do saal alag aadhar (standalone / consolidated) par hain."},
    {"Name": "Transline Technologies", "QIB (x)": 1.64, "Total (x)": 12.20, "GMP %": 0.7,
     "IPO P/E": 33.8, "Peer P/E": None, "Profit growth %": 45.4, "OFS %": 100.0,
     "listing": "2027-01-04", "actual": None,
     "note": "Poora issue OFS hai. Peer P/E (16 se 495) tulna layak nahi, isliye nahi gina. "
             "April-June 2026 mein company ko ghata hua."},
    {"Name": "Oswal Cables", "QIB (x)": 1.44, "Total (x)": 5.89, "GMP %": 0.9,
     "IPO P/E": 69.25, "Peer P/E": 38.56, "Profit growth %": -2.8, "OFS %": 31.0,
     "listing": "2027-01-04", "actual": None,
     "note": "April-September 2026 ka profit pichhle poore saal se zyada tha; "
             "score mein yeh nahi gina gaya."},
    {"Name": "Anjali Labtech", "QIB (x)": 226.58, "Total (x)": 103.27, "GMP %": 46.38,
     "IPO P/E": 40.25, "Peer P/E": 24.5, "Profit growth %": 36.9, "OFS %": 15.9,
     "listing": "2026-12-28", "actual": 49.8, "note": ""},
]


def find_ipo(text):
    wanted = "".join(re.findall(r"[a-z0-9]", text.lower()))
    if len(wanted) < 3:
        return []
    return [r for r in IPO_DATA
            if wanted in "".join(re.findall(r"[a-z0-9]", r["Name"].lower()))]


def show_ipo():
    name = st.text_input("IPO ka naam likhiye", placeholder="jaise Oswal", key="ipo_name")
    st.caption(f"List mein ({IPO_DATA_DATE} tak): " + ", ".join(r["Name"] for r in IPO_DATA))
    if name:
        found = find_ipo(name)
        if not found:
            st.warning("Yeh IPO list mein nahi hai. Neeche khud jaankari bhar sakte hain.")
        for row in found:
            advice, gain = ipo_advice(row)
            listing = pd.Timestamp(row["listing"]).date()
            listed = pd.Timestamp.now(tz="Asia/Kolkata").date() >= listing
            st.subheader(f"{row['Name']}: {ipo_score(row)}/100")
            st.markdown(f"**{advice}**")
            if row["actual"] is not None:
                st.markdown(f"**Asli listing gain: {row['actual']}%** ({listing:%d-%m-%Y} "
                            "ko list hua). Ab IPO mein apply nahi kar sakte.")
            elif listed:
                st.info(f"Listing date {listing:%d-%m-%Y} thi. Asli price broker app mein dekhein.")
            else:
                st.markdown(f"**Listing gain andaaza:** {gain}")
                st.caption(f"GMP {IPO_DATA_DATE} ka hai. Listing {listing:%d-%m-%Y} ko; "
                           "tab tak badal sakta hai. Bidding band ho chuki hai.")
            if row["note"]:
                st.caption(row["note"])
    if st.toggle("Khud jaankari bharein (naye IPO ke liye)"):
        show_ipo_manual()


# ---------------- CHAT ----------------
def symbols_in(text):
    words = re.findall(r"[A-Z0-9&\-]+", text.upper())
    return [w for w in words if w not in SKIP and w not in {"INTRADAY", "INVEST", "INVESTMENT",
            "BEST", "KAUN", "SA", "SE", "LIYE", "K", "AAJ", "IPO"}]


@st.cache_data(ttl=3600)
def latest_quarter(symbol):
    """Latest quarter's profit against the same quarter a year ago, or None."""
    try:
        frame = yf.Ticker(symbol + ".NS").quarterly_income_stmt
        profit = frame.loc["Net Income"].dropna().sort_index(ascending=False)
        end = profit.index[0]
        for date, old in profit.iloc[1:].items():
            if 350 <= (end - date).days <= 380 and old > 0:
                return end.date(), (profit.iloc[0] / old - 1) * 100
    except Exception:
        pass
    return None


@st.cache_data(ttl=3600)
def recent_news(symbol):
    try:
        items = yf.Ticker(symbol + ".NS").news or []
    except Exception:
        return []
    found = []
    for item in items:
        content = item.get("content") or item
        link = (content.get("canonicalUrl") or {}).get("url") or content.get("link")
        title = content.get("title")
        if title and str(link).startswith("https://"):
            found.append((title.replace("[", "(").replace("]", ")"), link,
                          str(content.get("pubDate") or "")[:10]))
    return found[:3]


def share_details(symbol):
    """Plain-language summary of one share: price, reasons, latest quarter, news."""
    row, fundamental, technical, prices = rate(symbol)
    close = prices["Close"].dropna()
    values = actual_values(load_daily(symbol)[1], close)
    year = close.tail(250)
    st.markdown(f"**Price:** {close.iloc[-1]:,.2f} &nbsp; **52-week (close):** "
                f"{year.min():,.2f} se {year.max():,.2f} &nbsp; "
                f"**1 saal:** {(close.iloc[-1] / year.iloc[0] - 1) * 100:+.1f}%")
    checks = {**fundamental, **technical}
    for title, wanted in (("Achhi baatein", True), ("Kamzor baatein", False)):
        lines = [f"- {k} (abhi: {values[k]})" for k, v in checks.items() if v is wanted]
        if lines:
            st.markdown(f"**{title}**\n\n" + "\n".join(lines))
    quarter = latest_quarter(symbol)
    if quarter is None:
        st.info("Haal ke quarter ka profit data nahi mila. Company ka result khud dekhein.")
    elif quarter[1] < 0:
        st.warning(f"Savdhani: {quarter[0]:%d-%m-%Y} wale quarter mein profit pichhle saal se "
                   f"{-quarter[1]:.0f}% kam. Score saalana data par hai.")
    else:
        st.success(f"{quarter[0]:%d-%m-%Y} wale quarter mein profit pichhle saal se "
                   f"{quarter[1]:.0f}% zyada.")
    news = recent_news(symbol)
    if news:
        st.markdown("**Haal ki khabrein**\n\n" +
                    "\n".join(f"- [{t}]({u}) {d}" for t, u, d in news))


PLAIN = {
    "Return on equity > 15%": "paise par kamai", "Return on equity > 12%": "paise par kamai",
    "Return on assets > 1%": "sampatti par kamai", "Profit margin > 10%": "munafa margin",
    "Debt/equity < 1": "karz", "Revenue growth > 10%": "bikri ki badhat",
    "Profit growth > 10%": "munafe ki badhat", "P/E 0 se 30 ke beech": "share mehnga hona",
    "P/E 0 se 25 ke beech": "share mehnga hona", "Price/Book 0 se 3 ke beech": "share mehnga hona",
}


def simple_answer(symbol):
    """One colour and one line, from the company figures only (not price charts)."""
    _, fundamental, _, _ = rate(symbol)
    known = sum(v is not None for v in fundamental.values())
    good = sum(v is True for v in fundamental.values())
    weak = list(dict.fromkeys(PLAIN[k] for k, v in fundamental.items() if v is False))
    reason = "Kamzor: " + ", ".join(weak) if weak else "Company ke sabhi jaanche gaye number achhe"
    if known < 4:
        return "⚪ Pata nahi", "Poora data nahi mila", good
    if good <= 2:
        return "🔴 Abhi door rahein", reason, good
    if good == 3:
        return "🟡 Ruko, aur jaanchein", reason, good
    quarter = latest_quarter(symbol)
    if quarter is None:
        return "🟡 Ruko, aur jaanchein", "Haal ke quarter ka data nahi mila", good
    if quarter[1] < 0:
        return "🟡 Ruko, aur jaanchein", f"Haal ke quarter mein munafa {-quarter[1]:.0f}% gira", good
    return "🟢 Study karne layak", reason, good


def show_simple(symbols):
    answers = []
    for symbol in symbols:
        colour, reason, good = simple_answer(symbol)
        answers.append((colour, -good, NAMES.get(symbol, symbol), reason))
    st.markdown("### Seedha jawab")
    for colour in ("🟢 Study karne layak", "🟡 Ruko, aur jaanchein", "🔴 Abhi door rahein",
                   "⚪ Pata nahi"):
        group = sorted(a for a in answers if a[0] == colour)
        if not group:
            continue
        lines = "\n".join(f"- **{name}**: {reason}" for _, _, name, reason in group)
        if colour.startswith("🟢"):
            st.success(f"**{colour} ({len(group)})**\n\n{lines}")
        else:
            with st.expander(f"{colour} ({len(group)})"):
                st.markdown(lines)
    st.caption("Yeh khareedne ya bechne ka order nahi hai. 🔴 wala share aapke paas ho to "
               "sirf is wajah se na bechein, pehle company ke result dekhein.")


def show_investment(symbols):
    if symbols:
        for symbol in symbols[:4]:
            try:
                row, fundamental, technical, prices = rate(symbol)
            except Exception as error:
                st.warning(f"{symbol}: {error}")
                continue
            dot = "🟢" if row["Score %"] >= 70 else "🟡" if row["Score %"] >= 45 else "🔴"
            st.subheader(f"{dot} {symbol}: {row['Score %']}% (data {row['Data']})")
            colour, reason, _ = simple_answer(symbol)
            st.markdown(f"**{NAMES.get(symbol, symbol)}**\n\n### {colour}\n\n{reason}")
            share_details(symbol)
            if all(v is None for v in fundamental.values()):
                st.warning("Fundamental data nahi mila. Yeh score sirf technical hai.")
            values = actual_values(load_daily(symbol)[1], prices["Close"].dropna())
            for title, checks in (("Fundamental", fundamental), ("Technical", technical)):
                marks = {True: "✅", False: "❌", None: "➖ data nahi:"}
                st.markdown(f"**{title}**\n\n" +
                            "\n".join(
                                f"- {marks[v]} {k}" + ("" if v is None else f" (abhi: {values[k]})")
                                for k, v in checks.items()))
            close = prices["Close"]
            st.line_chart(pd.DataFrame({"Price": close, "50-day": close.rolling(50).mean(),
                                        "200-day": close.rolling(200).mean()}).tail(250))
        return
    rows, failed = [], []
    progress = st.progress(0.0, text="Nifty 50 check ho raha hai (pehli baar 2-4 minute)")
    for count, symbol in enumerate(NIFTY50, 1):
        try:
            rows.append(rate(symbol)[0])
        except Exception:
            failed.append(symbol)
        progress.progress(count / len(NIFTY50), text=f"{count}/{len(NIFTY50)}: {symbol}")
    progress.empty()
    if failed:
        st.warning("Data nahi mila (thodi der baad try karein): " + ", ".join(failed))
    if not rows:
        return
    show_simple([r["Share"] for r in rows])
    complete = [r for r in rows if int(r["Data"].split("/")[0]) >= 8]
    if complete:
        ranked = pd.DataFrame(complete).sort_values("Score %", ascending=False, kind="stable")
        st.write(f"Nifty 50 ke top 10 ({len(complete)} shares ka data poora tha):")
        st.dataframe(ranked.head(10), hide_index=True)
        st.markdown("### Top 5 ki jaankari (study ke liye, khareedne ki salah nahi)")
        for symbol in ranked["Share"].head(5):
            label = f"{NAMES.get(symbol, symbol)} ({symbol})"
            with st.expander(label):
                share_details(symbol)
        with st.expander("Poori list dekhein"):
            st.dataframe(ranked, hide_index=True)
    skipped = [r["Share"] for r in rows if r not in complete]
    if skipped:
        st.warning("Adhoora data, ranking mein shamil nahi: " + ", ".join(skipped))
    st.caption("Kisi share ka naam likhein to asli numbers dikhenge. Bank/Finance ke niyam "
               "alag hain; insurance companies (HDFCLIFE, SBILIFE) par yeh niyam theek nahi baithte.")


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


STYLE = """
<style>
.hero {background: linear-gradient(135deg, #4f46e5, #db2777 55%, #f59e0b); color: #fff;
       padding: 22px 18px; border-radius: 20px; text-align: center; margin-bottom: 14px;}
.hero h1 {color: #fff; font-size: 2rem; margin: 0; padding: 0;}
.hero p {color: #fff; margin: 6px 0 0; font-weight: 600;}
div.stButton > button, div.stFormSubmitButton > button, div.stDownloadButton > button {
       border: 0; border-radius: 14px; min-height: 3.2rem; font-weight: 700; color: #fff;
       background: linear-gradient(135deg, #4f46e5, #7c3aed);}
div.stButton > button:hover, div.stFormSubmitButton > button:hover,
div.stDownloadButton > button:hover {color: #fff; filter: brightness(1.12);}
div.stButton > button p {font-size: 1.05rem;}
.st-key-b_invest button {background: linear-gradient(135deg, #047857, #0d9488) !important;}
.st-key-b_intraday button {background: linear-gradient(135deg, #c2410c, #db2777) !important;}
button[data-baseweb="tab"], button[data-testid="stTab"] {font-size: 1.1rem; font-weight: 700;}
</style>
"""
HERO = """
<div class="hero"><h1>📈 RS BOT</h1>
<p>Investment &bull; Intraday &bull; IPO</p></div>
"""


def ask(question):
    st.session_state["question"] = question


def main():
    st.set_page_config(page_title="RS BOT", page_icon="📈")
    st.markdown(STYLE + HERO, unsafe_allow_html=True)
    st.caption("Sirf padhai aur research ke liye. Yeh SEBI-registered salah nahi hai.")
    if not logged_in():
        return
    st.warning("Free data late ho sakta hai. Intraday entry/exit par asli paisa na lagayein.")
    chat, ipo, test = st.tabs(["💬 Chat", "🚀 IPO", "🧪 Backtest"])
    with ipo:
        show_ipo()
    with test:
        kind = st.radio("Kaunsa test?", ["Investment", "Intraday"], horizontal=True)
        if kind == "Investment":
            show_investment_test()
        else:
            show_backtest()
    with chat:
        if st.session_state.get("question"):
            st.button("🏠 Home (wapas)", key="b_home", on_click=ask, args=("",),
                      use_container_width=True)
        left, right = st.columns(2)
        left.button("💰 Kaunsa share dekhein", key="b_invest", on_click=ask, args=("invest",),
                    use_container_width=True)
        right.button("⚡ Intraday", key="b_intraday", on_click=ask, args=("intraday",),
                     use_container_width=True)
        question = st.text_input("🔍 Ya share ka naam likhiye", key="question",
                                 placeholder="jaise TCS, SBIN, ITC")
        if question:
            reply(question)


if __name__ == "__main__":
    main()
