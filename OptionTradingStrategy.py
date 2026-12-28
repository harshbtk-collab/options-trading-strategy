
# %% 1. Imports and settings
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

TICKER = "MSFT"
DATA_START = "2022-06-01"      # extra history so indicators are ready by START
START = "2023-01-01"           # first trading day of the backtest
END = "2025-01-01"             # not included, so the last day is in Dec 2024

INITIAL_CASH = 100_000
RISK_PER_TRADE = 0.05          # share of the account spent on each option trade

MIN_SCORE = 4                  # votes needed to enter (maximum is 5)
MIN_ADX = 20                   # minimum trend strength

DAYS_TO_EXPIRY = 45
EXIT_DAYS_LEFT = 10
TAKE_PROFIT = 0.60
STOP_LOSS = -0.40

RISK_FREE = 0.05               # approximate T-bill rate in 2023-2024
DIV_YIELD = 0.008              # approximate MSFT dividend yield
VOL_WINDOW = 30
IV_MARKUP = 1.10               # implied vol is usually above historical vol
STRIKE_STEP = 5

SLIPPAGE = 0.02                # 2% of the option price, paid on every fill
COMMISSION = 0.65              # dollars per contract, per fill
MULTIPLIER = 100               # one contract covers 100 shares

try:
    FOLDER = os.path.dirname(os.path.abspath(__file__))
except NameError:              # happens when code is pasted into the console
    FOLDER = os.getcwd()
RESULTS = os.path.join(FOLDER, "results")
os.makedirs(RESULTS, exist_ok=True)


# %% 2. Load price data
def load_data():
    """Download daily prices once, then reuse the saved CSV file."""
    path = os.path.join(RESULTS, f"{TICKER}_{DATA_START}_{END}.csv")

    if os.path.exists(path):
        print("Using saved data:", path)
        return pd.read_csv(path, index_col=0, parse_dates=True)

    import yfinance as yf
    print(f"Downloading {TICKER} from Yahoo Finance...")
    data = yf.download(TICKER, start=DATA_START, end=END,
                       auto_adjust=False, progress=False)
    if data.empty:
        raise RuntimeError("No data downloaded. Check your internet, run "
                           "'pip install --upgrade yfinance', and try again.")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].dropna()
    data.to_csv(path)
    return data


# %% 3. Technical indicators
def wilder(series, n):
    """Wilder's smoothing, used by RSI and ADX."""
    return series.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def add_indicators(data):
    df = data.copy()
    high, low, close, volume = df["High"], df["Low"], df["Close"], df["Volume"]

    # SMA: short-term trend against medium-term trend
    df["SMA20"] = close.rolling(20).mean()
    df["SMA50"] = close.rolling(50).mean()

    # RSI (14): size of recent gains against recent losses
    change = close.diff()
    gain = wilder(change.clip(lower=0), 14)
    loss = wilder(-change.clip(upper=0), 14)
    df["RSI"] = 100 * gain / (gain + loss)

    # MACD (12, 26, 9): momentum
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # OBV: adds volume on up days, subtracts it on down days
    df["OBV"] = (np.sign(change).fillna(0) * volume).cumsum()
    df["OBV_SMA20"] = df["OBV"].rolling(20).mean()

    # ADX (14): trend strength, whichever way the trend points
    up, down = high.diff(), -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    prev_close = close.shift()
    true_range = pd.concat([high - low, (high - prev_close).abs(),
                            (low - prev_close).abs()], axis=1).max(axis=1)
    atr = wilder(true_range, 14)
    plus_di = 100 * wilder(plus_dm, 14) / atr
    minus_di = 100 * wilder(minus_dm, 14) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    df["ADX"] = wilder(dx, 14)

    # CMF (20): buying or selling pressure, weighted by volume
    day_range = (high - low).replace(0, np.nan)
    money_flow = (((close - low) - (high - close)) / day_range).fillna(0) * volume
    df["CMF"] = money_flow.rolling(20).sum() / volume.rolling(20).sum()

    # Annualized historical volatility, used by Black-Scholes
    log_return = np.log(close / prev_close)
    df["HV"] = log_return.rolling(VOL_WINDOW).std() * np.sqrt(252)
    return df


# %% 4. Trading signal
def add_signal(data):
    df = data.copy()
    votes = pd.DataFrame({
        "SMA": np.where(df["SMA20"] > df["SMA50"], 1, -1),
        "RSI": np.where(df["RSI"] > 50, 1, -1),
        "MACD": np.where(df["MACD"] > df["MACD_SIGNAL"], 1, -1),
        "OBV": np.where(df["OBV"] > df["OBV_SMA20"], 1, -1),
        "CMF": np.where(df["CMF"] > 0, 1, -1),
    }, index=df.index)
    df["SCORE"] = votes.sum(axis=1)

    trending = df["ADX"] >= MIN_ADX
    df["SIGNAL"] = 0
    df.loc[trending & (df["SCORE"] >= MIN_SCORE), "SIGNAL"] = 1     # buy call
    df.loc[trending & (df["SCORE"] <= -MIN_SCORE), "SIGNAL"] = -1   # buy put
    return df


# %% 5. Black-Scholes pricing
def black_scholes(S, K, T, r, sigma, kind, q=0.0):
    """Price and Greeks of a European option. kind is 'call' or 'put'."""
    sign = 1 if kind == "call" else -1
    if T <= 0:
        return {"price": max(sign * (S - K), 0.0), "delta": 0.0,
                "gamma": 0.0, "theta": 0.0, "vega": 0.0}

    root_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + sigma ** 2 / 2) * T) / (sigma * root_t)
    d2 = d1 - sigma * root_t
    stock_pv = S * np.exp(-q * T)
    strike_pv = K * np.exp(-r * T)

    price = sign * (stock_pv * norm.cdf(sign * d1) - strike_pv * norm.cdf(sign * d2))
    theta = (-stock_pv * norm.pdf(d1) * sigma / (2 * root_t)
             - sign * r * strike_pv * norm.cdf(sign * d2)
             + sign * q * stock_pv * norm.cdf(sign * d1))
    return {
        "price": price,
        "delta": sign * np.exp(-q * T) * norm.cdf(sign * d1),
        "gamma": np.exp(-q * T) * norm.pdf(d1) / (S * sigma * root_t),
        "theta": theta / 365,                        # per calendar day
        "vega": stock_pv * norm.pdf(d1) * root_t / 100,   # per 1 vol point
    }


def check_black_scholes():
    """Test against a textbook value (Hull: S=42, K=40) and put-call parity."""
    call = black_scholes(42, 40, 0.5, 0.10, 0.20, "call")["price"]
    put = black_scholes(42, 40, 0.5, 0.10, 0.20, "put")["price"]
    assert abs(call - 4.76) < 0.01 and abs(put - 0.81) < 0.01
    assert abs((call - put) - (42 - 40 * np.exp(-0.10 * 0.5))) < 1e-9
    print("Black-Scholes checks passed.")


# %% 6. Backtest
def choose_expiry(date):
    """The Friday closest to DAYS_TO_EXPIRY days from now."""
    target = date + pd.Timedelta(days=DAYS_TO_EXPIRY)
    shift = (4 - target.weekday() + 3) % 7 - 3
    return target + pd.Timedelta(days=shift)


def run_backtest(df, iv_markup=IV_MARKUP):
    """Trade one option position at a time. Returns daily equity and trades."""
    first = df.index.searchsorted(pd.Timestamp(START))
    needed = ["SMA50", "RSI", "MACD_SIGNAL", "OBV_SMA20", "ADX", "CMF", "HV"]
    if first == 0 or df.iloc[first - 1:][needed].isna().any().any():
        raise ValueError("Not enough history before START. Use an earlier DATA_START.")

    cash = float(INITIAL_CASH)
    position = None
    exit_reason = None
    trades, equity = [], []

    def option_value(pos, spot, vol, date):
        years = (pos["expiry"] - date).days / 365
        return black_scholes(spot, pos["strike"], years, RISK_FREE, vol,
                             pos["type"], DIV_YIELD)["price"]

    def close_position(pos, mid, date, spot, reason):
        fill = mid * (1 - SLIPPAGE)
        proceeds = pos["contracts"] * (fill * MULTIPLIER - COMMISSION)
        trades.append({
            "Type": pos["type"], "Entry date": pos["date"], "Exit date": date,
            "Expiry": pos["expiry"], "Strike": pos["strike"],
            "Contracts": pos["contracts"],
            "Entry stock": pos["spot"], "Exit stock": spot,
            "Entry option": pos["fill"], "Exit option": fill,
            "Entry vol": pos["vol"], "Delta": pos["delta"], "Theta": pos["theta"],
            "Vega": pos["vega"], "Cost": pos["cost"],
            "P&L": proceeds - pos["cost"],
            "Return": proceeds / pos["cost"] - 1, "Exit reason": reason})
        return proceeds

    for i in range(first, len(df)):
        date, today, yesterday = df.index[i], df.iloc[i], df.iloc[i - 1]
        vol_open = yesterday["HV"] * iv_markup      # known before the open
        spot = today["Open"]

        # --- At the open: act on yesterday's decision ---
        if position and exit_reason:
            mid = option_value(position, spot, vol_open, date)
            cash += close_position(position, mid, date, spot, exit_reason)
            position, exit_reason = None, None

        elif position is None and yesterday["SIGNAL"] != 0:
            kind = "call" if yesterday["SIGNAL"] == 1 else "put"
            strike = STRIKE_STEP * round(spot / STRIKE_STEP)     # at the money
            expiry = choose_expiry(date)
            option = black_scholes(spot, strike, (expiry - date).days / 365,
                                   RISK_FREE, vol_open, kind, DIV_YIELD)
            fill = option["price"] * (1 + SLIPPAGE)
            one_contract = fill * MULTIPLIER + COMMISSION
            contracts = int(cash * RISK_PER_TRADE // one_contract)
            if contracts > 0:
                cost = contracts * one_contract
                cash -= cost
                position = {"type": kind, "direction": yesterday["SIGNAL"],
                            "date": date, "expiry": expiry, "strike": strike,
                            "contracts": contracts, "spot": spot, "fill": fill,
                            "cost": cost, "vol": vol_open, "delta": option["delta"],
                            "theta": option["theta"], "vega": option["vega"]}

        # --- At the close: value the account and decide about tomorrow ---
        value = 0.0
        if position:
            mid = option_value(position, today["Close"], today["HV"] * iv_markup, date)
            value = mid * MULTIPLIER * position["contracts"]
            gain = mid / position["fill"] - 1
            if gain >= TAKE_PROFIT:
                exit_reason = "Take profit"
            elif gain <= STOP_LOSS:
                exit_reason = "Stop loss"
            elif today["SCORE"] * position["direction"] < 0:
                exit_reason = "Signal reversed"
            elif (position["expiry"] - date).days <= EXIT_DAYS_LEFT:
                exit_reason = "Near expiry"

            if i == len(df) - 1:                    # close out on the last day
                cash += close_position(position, mid, date, today["Close"],
                                       "End of backtest")
                position, value = None, 0.0
        equity.append(cash + value)

    equity = pd.Series(equity, index=df.index[first:], name="Strategy")
    return equity, pd.DataFrame(trades)


# %% 7. Performance numbers
def performance(equity):
    """Return, risk and drawdown for a daily account value series."""
    values = np.r_[INITIAL_CASH, equity.to_numpy()]
    daily = values[1:] / values[:-1] - 1
    volatility = daily.std(ddof=1) * np.sqrt(252)
    excess = daily.mean() * 252 - RISK_FREE
    drawdown = values / np.maximum.accumulate(values) - 1
    return {
        "Final value ($)": values[-1],
        "Total return (%)": 100 * (values[-1] / INITIAL_CASH - 1),
        "Annual return (%)": 100 * ((values[-1] / INITIAL_CASH) ** (252 / len(daily)) - 1),
        "Annual volatility (%)": 100 * volatility,
        "Sharpe ratio": excess / volatility if volatility > 0 else np.nan,
        "Max drawdown (%)": 100 * drawdown.min(),
    }


def buy_and_hold(df, index):
    """Put all the money in the stock at the first open, dividends reinvested."""
    adj = df["Adj Close"].loc[index]
    first = df.loc[index[0]]
    first_open_adj = first["Open"] * first["Adj Close"] / first["Close"]
    return (INITIAL_CASH * adj / first_open_adj).rename("Buy and hold")


def trade_summary(trades):
    if trades.empty:
        return pd.Series({"Number of trades": 0})
    wins = trades.loc[trades["P&L"] > 0, "P&L"]
    losses = trades.loc[trades["P&L"] <= 0, "P&L"]
    return pd.Series({
        "Number of trades": len(trades),
        "Calls": (trades["Type"] == "call").sum(),
        "Puts": (trades["Type"] == "put").sum(),
        "Win rate (%)": 100 * len(wins) / len(trades),
        "Average win ($)": wins.mean() if len(wins) else 0,
        "Average loss ($)": losses.mean() if len(losses) else 0,
        "Profit factor": wins.sum() / -losses.sum() if losses.sum() < 0 else np.nan,
        "Average days held": (trades["Exit date"] - trades["Entry date"]).dt.days.mean(),
    })


# %% 8. Charts
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GRAY, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "text.color": INK,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GRAY, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "xtick.color": GRAY, "ytick.color": GRAY,
    "legend.frameon": False})


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, name), dpi=150)
    plt.show()


def plot_trades(df, trades):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df["Close"], color=BLUE, lw=1.8, label="Close")
    ax.plot(df["SMA20"], color=ORANGE, lw=1.2, label="SMA 20")
    ax.plot(df["SMA50"], color=AQUA, lw=1.2, label="SMA 50")
    if not trades.empty:
        for kind, marker in [("call", "^"), ("put", "v")]:
            rows = trades[trades["Type"] == kind]
            ax.scatter(rows["Entry date"], rows["Entry stock"], marker=marker, s=75,
                       color=INK, edgecolor="white", zorder=5, label=f"Buy {kind}")
        ax.scatter(trades["Exit date"], trades["Exit stock"], marker="o", s=40,
                   facecolor="white", edgecolor=INK, zorder=5, label="Exit")
    ax.set_title(f"{TICKER} price and option trades")
    ax.set_ylabel("Stock price ($)")
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    finish(fig, "1_trades.png")


def plot_indicators(df):
    fig, axes = plt.subplots(6, 1, figsize=(11, 13), sharex=True)
    axes[0].plot(df["RSI"], color=BLUE, lw=1.4)
    axes[0].axhline(50, color=GRAY, lw=1, ls="--")
    axes[0].set_title("RSI (bullish above 50)")
    axes[1].plot(df["MACD"], color=BLUE, lw=1.4, label="MACD")
    axes[1].plot(df["MACD_SIGNAL"], color=ORANGE, lw=1.4, label="Signal line")
    axes[1].set_title("MACD (bullish above its signal line)")
    axes[2].plot(df["OBV"] / 1e6, color=BLUE, lw=1.4, label="OBV")
    axes[2].plot(df["OBV_SMA20"] / 1e6, color=ORANGE, lw=1.4, label="20-day average")
    axes[2].set_title("OBV, million shares (bullish above its average)")
    axes[3].plot(df["CMF"], color=BLUE, lw=1.4)
    axes[3].axhline(0, color=GRAY, lw=1, ls="--")
    axes[3].set_title("CMF (bullish above 0)")
    axes[4].plot(df["ADX"], color=BLUE, lw=1.4)
    axes[4].axhline(MIN_ADX, color=GRAY, lw=1, ls="--")
    axes[4].set_title(f"ADX (trade only at {MIN_ADX} or higher)")
    axes[5].step(df.index, df["SCORE"], color=BLUE, lw=1.2, where="post")
    for level in (MIN_SCORE, -MIN_SCORE):
        axes[5].axhline(level, color=GRAY, lw=1, ls="--")
    axes[5].set_title(f"Total score (call at +{MIN_SCORE}, put at -{MIN_SCORE})")
    for ax in axes[1:3]:
        ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 0.98))
    finish(fig, "2_indicators.png")


def plot_equity(equity, benchmark):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    for series, color in [(equity, BLUE), (benchmark, ORANGE)]:
        peak = series.cummax().clip(lower=INITIAL_CASH)
        top.plot(series / 1000, color=color, lw=2, label=series.name)
        bottom.plot(100 * (series / peak - 1), color=color, lw=1.5)
    top.set_title(f"Account value: option strategy vs. holding {TICKER}")
    top.set_ylabel("Thousand $")
    top.legend(loc="upper left")
    bottom.set_title("Drawdown from peak")
    bottom.set_ylabel("%")
    finish(fig, "3_equity.png")


def plot_pnl(trades):
    if trades.empty:
        return
    fig, ax = plt.subplots(figsize=(11, 4.5))
    colors = np.where(trades["Type"] == "call", BLUE, ORANGE)
    ax.bar(range(1, len(trades) + 1), trades["P&L"], color=colors, width=0.7)
    ax.axhline(0, color=GRAY, lw=1)
    for kind, color in [("Call", BLUE), ("Put", ORANGE)]:
        ax.bar(0, 0, color=color, label=kind)
    ax.set_xlim(0.3, len(trades) + 0.7)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="x", visible=False)
    ax.set_title("Profit or loss on each trade, after costs")
    ax.set_xlabel("Trade number")
    ax.set_ylabel("$")
    ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    finish(fig, "4_trade_pnl.png")


# %% 9. Run the project
if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.max_columns", 30)

    check_black_scholes()
    df = add_signal(add_indicators(load_data()))
    equity, trades = run_backtest(df)
    benchmark = buy_and_hold(df, equity.index)

    # Accounting check: trade profits must explain the change in the account
    total_pnl = trades["P&L"].sum() if len(trades) else 0
    assert abs(INITIAL_CASH + total_pnl - equity.iloc[-1]) < 0.01

    summary = pd.DataFrame({"Strategy": performance(equity),
                            "Buy and hold": performance(benchmark)})
    print(f"\nPERFORMANCE  {equity.index[0].date()} to {equity.index[-1].date()}")
    print(summary.round(2).to_string())
    print("\nTRADES")
    print(trade_summary(trades).round(2).to_string())

    if len(trades):
        print("\nRESULT BY EXIT REASON")
        by_reason = trades.groupby("Exit reason")["P&L"].agg(["count", "sum", "mean"])
        print(by_reason.round(0).to_string())

    # Option prices are modeled, so test how much the volatility guess matters
    print("\nSENSITIVITY TO THE VOLATILITY ASSUMPTION")
    rows = []
    for markup in (1.00, 1.10, 1.20, 1.30):
        eq, tr = run_backtest(df, iv_markup=markup)
        stats = performance(eq)
        rows.append({"IV markup": markup, "Trades": len(tr),
                     "Total return (%)": stats["Total return (%)"],
                     "Sharpe ratio": stats["Sharpe ratio"],
                     "Max drawdown (%)": stats["Max drawdown (%)"]})
    sensitivity = pd.DataFrame(rows)
    print(sensitivity.round(2).to_string(index=False))

    summary.to_csv(os.path.join(RESULTS, "performance.csv"))
    trades.to_csv(os.path.join(RESULTS, "trades.csv"), index=False)
    sensitivity.to_csv(os.path.join(RESULTS, "sensitivity.csv"), index=False)

    window = df.loc[equity.index]
    plot_trades(window, trades)
    plot_indicators(window)
    plot_equity(equity, benchmark)
    plot_pnl(trades)
    print("\nFiles saved in:", RESULTS)
