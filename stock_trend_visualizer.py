import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import tkinter as tk
from tkinter import ttk, messagebox, font as tkFont

# ── Guard imports so we get friendly error messages ──────────────────────────
try:
    import yfinance as yf
except ImportError:
    sys.exit("❌  yfinance not found.  Run:  pip install yfinance")

try:
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import r2_score
except ImportError:
    sys.exit("❌  scikit-learn not found.  Run:  pip install scikit-learn")


# ═════════════════════════════════════════════════════════════════════════════
# 1. DATA FETCHING
# ═════════════════════════════════════════════════════════════════════════════

def fetch_data(ticker: str, history_days: int) -> pd.DataFrame:
    """
    Download historical daily closing prices from Yahoo Finance.

    Parameters
    ----------
    ticker       : Stock symbol, e.g. 'AAPL', 'TSLA', 'GOOGL'
    history_days : Number of calendar days to look back

    Returns
    -------
    DataFrame with a 'Close' column indexed by date, or raises on failure.
    """
    end_date   = datetime.today()
    start_date = end_date - timedelta(days=history_days)

    print(f"\n📡  Fetching {ticker.upper()} data "
          f"({start_date.strftime('%Y-%m-%d')} → {end_date.strftime('%Y-%m-%d')}) …")

    try:
        raw = yf.download(
            ticker,
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Network error while fetching data: {exc}") from exc

    # ── Validate we actually got data ────────────────────────────────────────
    if raw is None or raw.empty:
        raise ValueError(
            f"No data returned for '{ticker}'. "
            "Check the ticker symbol and try again."
        )

    # Keep only the closing price; drop any NaN rows
    if isinstance(raw, pd.DataFrame):
        if 'Close' in raw.columns:
            df = raw[['Close']].copy()
        else:
            # Handle multi-level columns from yfinance
            df = raw.iloc[:, raw.columns.get_level_values(-1) == 'Close']
            df.columns = ['Close']
    else:
        df = pd.DataFrame(raw)
    
    df.dropna(inplace=True)

    if len(df) < 10:
        raise ValueError(
            f"Only {len(df)} trading days found — not enough for regression. "
            "Try a larger history window."
        )

    # ── Preview ──────────────────────────────────────────────────────────────
    print(f"\n✅  Retrieved {len(df)} trading days of data.")
    print("\n── First 5 rows ──────────────────────────────")
    print(df.head().to_string())
    print("──────────────────────────────────────────────")

    return df


# ═════════════════════════════════════════════════════════════════════════════
# 2. POLYNOMIAL REGRESSION  +  METRICS
# ═════════════════════════════════════════════════════════════════════════════

def run_regression(df: pd.DataFrame, forecast_days: int) -> dict:
    """
    Fit a Polynomial Regression model on closing prices and forecast ahead.

    X feature  : integer day index (0, 1, 2, …)
    Y target   : closing price

    Returns a dict with:
      - model            : fitted pipeline object
      - X_hist           : historical day indices (2-D array)
      - y_hist           : historical closing prices
      - y_hist_pred      : regression line over history
      - X_future         : future day indices
      - future_dates     : corresponding calendar dates
      - y_future_pred    : forecasted prices
      - std_residual     : residual std-dev (used for confidence band)
      - r2               : R² score
      - current_price    : last known closing price
      - forecast_price   : predicted price at end of forecast
      - pct_change       : expected % change over forecast window
    """
    n = len(df)

    # ── Build feature matrix (sklearn expects 2-D) ───────────────────────────
    X_hist = np.arange(n).reshape(-1, 1)          # shape (n, 1)
    y_hist = np.asarray(df["Close"].values, dtype=np.float64)  # Explicit numpy array

    # ── Fit model (using degree 2 for stability) ─────────────────────────────
    degree = 2
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(X_hist, y_hist)

    # ── Predictions over history ─────────────────────────────────────────────
    y_hist_pred = model.predict(X_hist)

    # ── Residuals → std-dev for confidence band ──────────────────────────────
    residuals     = y_hist - y_hist_pred
    std_residual  = np.std(residuals)

    # ── Forecast future day indices & calendar dates ─────────────────────────
    last_date    = df.index[-1]
    X_future     = np.arange(n, n + forecast_days).reshape(-1, 1)

    # Generate business-day-like dates (skip weekends naively)
    future_dates = pd.bdate_range(
        start=last_date + timedelta(days=1),
        periods=forecast_days
    )

    y_future_pred = model.predict(X_future)

    # ── Scalar metrics ───────────────────────────────────────────────────────
    r2            = r2_score(y_hist, y_hist_pred)  # y_hist already numpy array
    current_price = y_hist[-1].item() if hasattr(y_hist[-1], 'item') else float(y_hist[-1])
    forecast_price = y_future_pred[-1].item() if hasattr(y_future_pred[-1], 'item') else float(y_future_pred[-1])
    pct_change    = (forecast_price - current_price) / current_price * 100

    return {
        "model":          model,
        "X_hist":         X_hist,
        "y_hist":         y_hist,
        "hist_dates":     df.index,
        "y_hist_pred":    y_hist_pred,
        "X_future":       X_future,
        "future_dates":   future_dates,
        "y_future_pred":  y_future_pred,
        "std_residual":   std_residual,
        "r2":             r2,
        "current_price":  current_price,
        "forecast_price": forecast_price,
        "pct_change":     pct_change,
    }


# ═════════════════════════════════════════════════════════════════════════════
# 3. PRINT METRICS
# ═════════════════════════════════════════════════════════════════════════════

def print_metrics(ticker: str, results: dict, forecast_days: int) -> None:
    # 📈 METRICS REPORT: Print formatted analysis metrics and model performance to terminal
    """Pretty-print key regression metrics to the terminal."""
    direction = "📈" if results["pct_change"] >= 0 else "📉"
    r2_bar    = "█" * int(results["r2"] * 20) + "░" * (20 - int(results["r2"] * 20))

    print("\n" + "═" * 52)
    print(f"  RESULTS FOR {ticker.upper()}  ({forecast_days}-day forecast)")
    print("═" * 52)
    print(f"  Current Price     :  ${results['current_price']:>10.2f}")
    print(f"  Forecasted Price  :  ${results['forecast_price']:>10.2f}")
    print(f"  Expected Change   :  {results['pct_change']:>+10.2f}%  {direction}")
    print(f"  R² Score          :  {results['r2']:>10.4f}  [{r2_bar}]")
    print("═" * 52 + "\n")

    # Interpret R²
    if results["r2"] >= 0.90:
        fit_quality = "Excellent fit — trend is very predictable."
    elif results["r2"] >= 0.70:
        fit_quality = "Good fit."
    elif results["r2"] >= 0.40:
        fit_quality = "Fair fit."
    else:
        fit_quality = "Poor fit — price is highly volatile."

    print(f"  ℹ️   Model quality: {fit_quality}")
    print()


# ═════════════════════════════════════════════════════════════════════════════
# 3b. PYTHONTHINKER  —  AI Analysis & Insights
# ═════════════════════════════════════════════════════════════════════════════

def pythonthinker_analyze(ticker: str, results: dict, forecast_days: int) -> dict:
    """
    Generate intelligent insights about the stock using machine learning analysis.
    Returns a dict with AI-generated analysis commentary.
    """
    current_price = results["current_price"]
    forecast_price = results["forecast_price"]
    pct_change = results["pct_change"]
    r2 = results["r2"]
    y_hist = results["y_hist"]
    
    # Ensure y_hist is 1D
    if y_hist.ndim > 1:
        y_hist = y_hist.flatten()
    
    # ── Calculate volatility ────────────────────────────────────────────────
    daily_changes = np.diff(y_hist)
    daily_returns = daily_changes / y_hist[:-1] * 100  # Daily % returns
    volatility = np.std(daily_returns)
    
    # Needs to be adapted since slope is not constant in poly regression
    # Naive check: final prediction vs last historical prediction
    y_hist_pred = results["y_hist_pred"]
    if y_hist_pred.ndim > 1:
        y_hist_pred = y_hist_pred.flatten()
    y_future_pred = results["y_future_pred"]
    if y_future_pred.ndim > 1:
        y_future_pred = y_future_pred.flatten()
    final_trend = y_future_pred[-1] - y_hist_pred[-1]

    # ── Confidence level ────────────────────────────────────────────────────
    if r2 >= 0.9:
        confidence = "VERY HIGH"
        confidence_emoji = "💪"
    elif r2 >= 0.7:
        confidence = "HIGH"
        confidence_emoji = "✅"
    elif r2 >= 0.4:
        confidence = "MODERATE"
        confidence_emoji = "⚠️"
    else:
        confidence = "LOW"
        confidence_emoji = "❌"
    
    # ── Trend direction & momentum – using simple proxy ──────────────────────────────────────────
    if final_trend > (current_price * 0.05):
        trend = "BULLISH 📈"
        momentum = "STRONG"
    elif final_trend > 0:
        trend = "BULLISH 📈"
        momentum = "WEAK"
    elif final_trend < -(current_price * 0.05):
        trend = "BEARISH 📉"
        momentum = "STRONG"
    else:
        trend = "BEARISH 📉"
        momentum = "WEAK"
    
    # ── Risk assessment ────────────────────────────────────────────────────
    if volatility < 1.5:
        risk = "LOW (Stable)"
    elif volatility < 3:
        risk = "MODERATE (Acceptable)"
    else:
        risk = "HIGH (Volatile)"
    
    # ── Generate recommendations ────────────────────────────────────────────
    recommendations = []
    
    if r2 < 0.4:
        recommendations.append("⚠️  Low R² suggests unpredictable movement — use caution with this forecast")
    
    if volatility > 3:
        recommendations.append("🔴  High volatility — consider risk management")
    
    if pct_change > 10:
        recommendations.append(f"🚀  Strong bullish signal — {pct_change:.1f}% upside expected")
    elif pct_change < -10:
        recommendations.append(f"📉  Strong bearish signal — {pct_change:.1f}% downside expected")
    elif -2 <= pct_change <= 2:
        recommendations.append("➡️   Neutral signal — limited movement expected")
    
    if final_trend > 0 and volatility < 2:
        recommendations.append("✨  Steady uptrend with low volatility — favorable setup")
    
    return {
        "confidence": confidence,
        "confidence_emoji": confidence_emoji,
        "trend": trend,
        "momentum": momentum,
        "volatility": volatility,
        "risk": risk,
        "recommendations": recommendations if recommendations else ["📊  Monitor for breakout signals"],
    }


# ═════════════════════════════════════════════════════════════════════════════
# 4. PLOT
# ═════════════════════════════════════════════════════════════════════════════

def plot_results(ticker: str, results: dict, forecast_days: int) -> None:
    """
    Draw a publication-quality chart with:
      • Actual historical closing price  (solid blue)
      • Regression line over history     (dashed red)
      • Forecast line into future        (dashed green)
      • 95% confidence band              (shaded green)
      • Vertical separator at today      (grey dotted)
    """
    hist_dates   = results["hist_dates"]
    y_hist       = results["y_hist"]
    y_hist_pred  = results["y_hist_pred"]
    future_dates = results["future_dates"]
    y_future     = results["y_future_pred"]
    std          = results["std_residual"]

    # Ensure all arrays are 1D
    if y_future.ndim > 1:
        y_future = y_future.flatten()
    if y_hist_pred.ndim > 1:
        y_hist_pred = y_hist_pred.flatten()
    if y_hist.ndim > 1:
        y_hist = y_hist.flatten()

    # 95% confidence interval  ≈  mean ± 1.96 σ  (assuming normal residuals)
    ci_upper = (y_future + 1.96 * std).flatten()
    ci_lower = (y_future - 1.96 * std).flatten()
    
    # Ensure future_dates is a list for plotting
    future_dates_list = list(future_dates) if not isinstance(future_dates, list) else future_dates

    # ── Figure layout ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    # ── Line 1 : Actual historical price ─────────────────────────────────────
    ax.plot(hist_dates, y_hist,
            color="#4da6ff", linewidth=1.6,
            label="Actual Close Price", zorder=3)

    # ── Line 2 : Regression line over history ────────────────────────────────
    ax.plot(hist_dates, y_hist_pred,
            color="#ff5c5c", linewidth=1.4, linestyle="--",
            label="Polynomial Regression (history)", zorder=4)

    # ── Line 3 : Forecast line ────────────────────────────────────────────────
    # Connect the last historical regression point to the forecast
    connect_dates = [hist_dates[-1]] + list(future_dates)
    connect_y     = [y_hist_pred[-1]] + list(y_future)

    ax.plot(connect_dates, connect_y,
            color="#00e676", linewidth=1.4, linestyle="--",
            label=f"{forecast_days}-day Forecast", zorder=4)

    # ── Shaded 95% confidence interval ───────────────────────────────────────
    ax.fill_between(future_dates_list, ci_lower, ci_upper,
                    color="#00e676", alpha=0.12,
                    label="95% Confidence Band")

    # ── Vertical separator ───────────────────────────────────────────────────
    ax.axvline(x=hist_dates[-1],
               color="#888888", linewidth=1.0, linestyle=":",
               label="Today", zorder=2)

    # ── Annotate the forecast end-point ──────────────────────────────────────
    ax.annotate(
        f"  ${results['forecast_price']:.2f}",
        xy=(future_dates_list[-1], y_future[-1]),
        color="#00e676", fontsize=9,
        va="center"
    )

    # ── Axes styling ─────────────────────────────────────────────────────────
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate(rotation=30)

    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")

    ax.tick_params(colors="#aaaaaa", labelsize=9)
    ax.yaxis.label.set_color("#aaaaaa")
    ax.xaxis.label.set_color("#aaaaaa")

    ax.set_ylabel("Price (USD)", fontsize=10)
    ax.set_xlabel("Date",        fontsize=10)
    ax.grid(color="#1e2530", linestyle="--", linewidth=0.6, zorder=0)

    # ── Title & legend ────────────────────────────────────────────────────────
    direction_arrow = "▲" if results["pct_change"] >= 0 else "▼"
    title = (
        f"{ticker.upper()}  —  Polynomial Regression Forecast\n"
        f"R² = {results['r2']:.4f}  |  "
        f"Forecast {direction_arrow} {results['pct_change']:+.2f}%  "
        f"over {forecast_days} days"
    )
    ax.set_title(title, color="#e0e0e0", fontsize=12, pad=14)

    legend = ax.legend(
        facecolor="#1a1f2e", edgecolor="#333333",
        labelcolor="#cccccc", fontsize=9,
        loc="upper left"
    )

    plt.tight_layout()
    # 📊 CHART DISPLAY: Display the matplotlib figure in a window
    plt.show()


# ═════════════════════════════════════════════════════════════════════════════
# 5. UI POPUP  —  Display Analysis Results in GUI
# ═════════════════════════════════════════════════════════════════════════════

def show_analysis_popup(ticker: str, results: dict, ai_analysis: dict, forecast_days: int) -> None:
    # 🖥️  POPUP WINDOW: Display detailed analysis report in an interactive GUI popup with scrollable content
    """
    Display comprehensive analysis results in a professional popup window.
    Shows metrics, AI insights, and recommendations in a formatted GUI.
    """
    root = tk.Tk()
    root.title(f"📊  {ticker.upper()} Stock Analysis Report")
    root.geometry("700x800")
    root.configure(bg="#0d1117")
    
    # ── Style configuration ─────────────────────────────────────────────────
    style = ttk.Style()
    style.theme_use('clam')
    style.configure('TFrame', background='#0d1117')
    style.configure('TLabel', background='#0d1117', foreground='#e0e0e0')
    style.configure('Title.TLabel', background='#0d1117', foreground='#4da6ff', font=('Arial', 14, 'bold'))
    style.configure('Section.TLabel', background='#0d1117', foreground='#00e676', font=('Arial', 11, 'bold'))
    style.configure('Data.TLabel', background='#0d1117', foreground='#cccccc', font=('Courier', 10))
    
    # ── Main canvas with scrollbar ──────────────────────────────────────────
    canvas = tk.Canvas(root, bg='#0d1117', highlightthickness=0)
    scrollbar = ttk.Scrollbar(root, orient="vertical", command=canvas.yview)
    scrollable_frame = ttk.Frame(canvas)
    
    scrollable_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
    )
    
    canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)
    
    # ── Title ───────────────────────────────────────────────────────────────
    title_frame = ttk.Frame(scrollable_frame)
    title_frame.pack(fill='x', padx=20, pady=15)
    
    title_label = ttk.Label(
        title_frame,
        text=f"🔍 {ticker.upper()} Stock Analysis Report",
        style='Title.TLabel'
    )
    title_label.pack(anchor='w')
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    time_label = ttk.Label(
        title_frame,
        text=f"Generated: {timestamp}",
        style='Data.TLabel'
    )
    time_label.pack(anchor='w')
    
    # ── Core Metrics Section ────────────────────────────────────────────────
    metrics_label = ttk.Label(scrollable_frame, text="📈 Core Metrics", style='Section.TLabel')
    metrics_label.pack(anchor='w', padx=20, pady=(15, 5))
    
    metrics_text = (
        f"Current Price         : ${results['current_price']:>10.2f}\n"
        f"Forecasted Price      : ${results['forecast_price']:>10.2f}\n"
        f"Expected Change       : {results['pct_change']:>+10.2f}%\n"
        f"Model R² Score        : {results['r2']:>10.4f}"
    )
    metrics_display = ttk.Label(scrollable_frame, text=metrics_text, style='Data.TLabel', justify='left')
    metrics_display.pack(anchor='w', padx=40, pady=5)
    
    # ── AI Analysis Section ─────────────────────────────────────────────────
    ai_label = ttk.Label(scrollable_frame, text=f"🤖 AI Analysis {ai_analysis['confidence_emoji']}", style='Section.TLabel')
    ai_label.pack(anchor='w', padx=20, pady=(15, 5))
    
    ai_text = (
        f"Confidence Level      : {ai_analysis['confidence']}\n"
        f"Trend Direction       : {ai_analysis['trend']}\n"
        f"Momentum Strength     : {ai_analysis['momentum']}\n"
        f"Volatility (Daily %)  : {ai_analysis['volatility']:>10.2f}%\n"
        f"Risk Assessment       : {ai_analysis['risk']}"
    )
    ai_display = ttk.Label(scrollable_frame, text=ai_text, style='Data.TLabel', justify='left')
    ai_display.pack(anchor='w', padx=40, pady=5)
    
    # ── Recommendations Section ─────────────────────────────────────────────
    rec_label = ttk.Label(scrollable_frame, text="💡 AI Recommendations", style='Section.TLabel')
    rec_label.pack(anchor='w', padx=20, pady=(15, 5))
    
    for rec in ai_analysis['recommendations']:
        rec_display = ttk.Label(scrollable_frame, text=f"  • {rec}", style='Data.TLabel', justify='left')
        rec_display.pack(anchor='w', padx=50, pady=2)
    
    # ── Forecast Summary ────────────────────────────────────────────────────
    summary_label = ttk.Label(scrollable_frame, text=f"📅 {forecast_days}-Day Forecast Summary", style='Section.TLabel')
    summary_label.pack(anchor='w', padx=20, pady=(15, 5))
    
    if results['pct_change'] >= 0:
        forecast_text = f"🚀 Expecting {results['pct_change']:+.2f}% upside over next {forecast_days} days"
        color = '#00e676'
    else:
        forecast_text = f"📉 Expecting {results['pct_change']:+.2f}% downside over next {forecast_days} days"
        color = '#ff5c5c'
    
    summary_display = ttk.Label(scrollable_frame, text=forecast_text, style='Data.TLabel')
    summary_display.pack(anchor='w', padx=40, pady=5)
    
    # ── Footer ──────────────────────────────────────────────────────────────
    footer_label = ttk.Label(
        scrollable_frame,
        text="⚠️  Disclaimer: This analysis is for educational purposes only.\n"
             "Not financial advice. Do your own research before trading.",
        style='Data.TLabel',
        justify='center'
    )
    footer_label.pack(anchor='center', padx=20, pady=(30, 10))
    
    # ── Pack canvas & scrollbar ─────────────────────────────────────────────
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")
    
    # ── Close button ────────────────────────────────────────────────────────
    button_frame = ttk.Frame(root)
    button_frame.pack(fill='x', padx=20, pady=10)
    
    close_btn = ttk.Button(button_frame, text="Close Report", command=root.quit)
    close_btn.pack(side='right', padx=5)
    
    root.mainloop()


# ═════════════════════════════════════════════════════════════════════════════
# 6. MAIN GUI  —  Modern Dark Theme with Responsive Two-Column Layout
# ═════════════════════════════════════════════════════════════════════════════

# Color Palette
COLOR_BG_DARK = "#0A0E1A"
COLOR_BG_CARD = "#111827"
COLOR_BG_INPUT = "#1C2333"
COLOR_BG_HOVER = "#1F2D45"
COLOR_ACCENT_BLUE = "#3B82F6"
COLOR_ACCENT_GREEN = "#10B981"
COLOR_ACCENT_GOLD = "#F59E0B"
COLOR_ACCENT_RED = "#EF4444"
COLOR_TEXT_PRIMARY = "#F1F5F9"
COLOR_TEXT_SECONDARY = "#94A3B8"
COLOR_TEXT_HINT = "#475569"
COLOR_BORDER = "#1E293B"
COLOR_SEPARATOR = "#1E3A5F"

class StockAnalyzerApp:
    """Modern dark-themed GUI with responsive two-column layout."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("📊 Stock Trend Analyzer — AI Powered")
        self.root.configure(bg=COLOR_BG_DARK)
        
        # ── Calculate responsive window size ────────────────────────────────
        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()
        win_w = int(screen_w * 0.60)
        win_h = int(screen_h * 0.85)
        x = (screen_w - win_w) // 2
        y = (screen_h - win_h) // 2
        root.geometry(f"{win_w}x{win_h}+{x}+{y}")
        
        self.root.minsize(900, 700)
        self.root.resizable(True, True)
        
        # ── Store display variables ─────────────────────────────────────────
        self.display_var = tk.StringVar(value="both")
        self.ticker_var = tk.StringVar(value="AAPL")
        self.history_var = tk.IntVar(value=90)
        self.forecast_var = tk.IntVar(value=30)
        self.toggle_cards = []
        
        # ── Build UI ────────────────────────────────────────────────────────
        self.build_ui()
    
    def build_ui(self):
        """Build the complete responsive two-column UI."""
        
        # ── ROOT GRID LAYOUT ────────────────────────────────────────────────
        self.root.rowconfigure(1, weight=1)
        self.root.columnconfigure(0, weight=1)
        
        # ══ HEADER — spans full width at top ════════════════════════════════
        header = tk.Frame(self.root, bg=COLOR_BG_CARD, height=64)
        header.pack(side='top', fill='x')
        header.pack_propagate(False)
        
        # Header left: logo + title
        header_left = tk.Frame(header, bg=COLOR_BG_CARD)
        header_left.pack(side='left', padx=20, pady=10)
        
        title_font = tkFont.Font(family='Segoe UI', size=16, weight='bold')
        title_lbl = tk.Label(
            header_left, text="📈  Stock Trend Analyzer",
            font=title_font, fg=COLOR_ACCENT_BLUE, bg=COLOR_BG_CARD
        )
        title_lbl.pack(side='left')
        
        # Header right: info badge
        header_right = tk.Frame(header, bg=COLOR_BG_CARD)
        header_right.pack(side='right', padx=20, pady=10)
        
        info_font = tkFont.Font(family='Segoe UI', size=9)
        info_lbl = tk.Label(
            header_right, text="⚡ AI Powered  •  PFAI Course  •  v2.0",
            font=info_font, fg=COLOR_TEXT_HINT, bg=COLOR_BG_CARD
        )
        info_lbl.pack()
        
        # Header separator
        sep_top = tk.Frame(self.root, bg=COLOR_SEPARATOR, height=1)
        sep_top.pack(side='top', fill='x')
        
        # ══ BODY — two-column layout ════════════════════════════════════════
        body_frame = tk.Frame(self.root, bg=COLOR_BG_DARK)
        body_frame.pack(fill='both', expand=True)
        body_frame.columnconfigure(0, weight=2)  # Left: 40%
        body_frame.columnconfigure(1, weight=3)  # Right: 60%
        body_frame.rowconfigure(0, weight=1)
        
        # ── LEFT COLUMN (40%) — Input Controls ──────────────────────────────
        left_column = tk.Frame(body_frame, bg=COLOR_BG_DARK)
        left_column.grid(row=0, column=0, sticky='nsew', padx=12, pady=12)
        
        # A. Ticker input card
        ticker_card = self.create_card_frame(left_column)
        
        tick_label = tk.Label(
            ticker_card, text="STOCK TICKER",
            font=('Segoe UI', 9), fg=COLOR_TEXT_SECONDARY, bg=COLOR_BG_CARD
        )
        tick_label.pack(anchor='w', padx=16, pady=(12, 6))
        
        self.ticker_entry = tk.Entry(
            ticker_card, textvariable=self.ticker_var,
            font=('Segoe UI', 12), fg=COLOR_TEXT_PRIMARY, bg=COLOR_BG_INPUT,
            insertbackground=COLOR_ACCENT_BLUE, bd=1, relief='solid',
            highlightthickness=1, highlightbackground=COLOR_BORDER
        )
        self.ticker_entry.pack(fill='x', padx=16, ipady=8, pady=(0, 12))
        self.ticker_entry.bind('<FocusIn>',
                              lambda e: self.ticker_entry.config(highlightbackground=COLOR_ACCENT_BLUE))
        self.ticker_entry.bind('<FocusOut>',
                              lambda e: self.ticker_entry.config(highlightbackground=COLOR_BORDER))
        
        # Ticker pills grid
        pills_frame = tk.Frame(ticker_card, bg=COLOR_BG_CARD)
        pills_frame.pack(fill='x', padx=16, pady=(0, 12))
        
        tickers = ['AAPL', 'TSLA', 'GOOGL', 'MSFT', 'AMZN', 'NVDA']
        for i, ticker in enumerate(tickers):
            pill_btn = tk.Button(
                pills_frame, text=ticker,
                font=('Segoe UI', 9), fg=COLOR_TEXT_PRIMARY, bg=COLOR_BG_INPUT,
                bd=1, relief='solid', highlightthickness=0,
                activeforeground=COLOR_ACCENT_BLUE, activebackground=COLOR_BG_HOVER,
                command=lambda t=ticker: self.ticker_var.set(t)
            )
            pill_btn.grid(row=0, column=i, sticky='ew', padx=2)
        
        for i in range(6):
            pills_frame.columnconfigure(i, weight=1)
        
        # B. History slider card
        hist_card = self.create_card_frame(left_column)
        
        hist_label_frame = tk.Frame(hist_card, bg=COLOR_BG_CARD)
        hist_label_frame.pack(fill='x', padx=16, pady=(12, 6))
        
        hist_left = tk.Label(
            hist_label_frame, text="HISTORICAL DATA",
            font=('Segoe UI', 9), fg=COLOR_TEXT_SECONDARY, bg=COLOR_BG_CARD
        )
        hist_left.pack(side='left')
        
        self.history_display = tk.Label(
            hist_label_frame, text="90 days",
            font=('Segoe UI', 11, 'bold'), fg=COLOR_ACCENT_GREEN, bg=COLOR_BG_CARD
        )
        self.history_display.pack(side='right')
        
        self.history_slider = tk.Scale(
            hist_card, from_=30, to=365, orient='horizontal',
            variable=self.history_var, command=self.update_history_label,
            bg=COLOR_BG_CARD, fg=COLOR_ACCENT_GREEN,
            troughcolor=COLOR_BG_INPUT, highlightthickness=0, bd=0
        )
        self.history_slider.pack(fill='x', padx=16, pady=6)
        
        hint_hist = tk.Label(
            hist_card, text="30 days  ←————————→  365 days",
            font=('Segoe UI', 8), fg=COLOR_TEXT_HINT, bg=COLOR_BG_CARD
        )
        hint_hist.pack(anchor='center', pady=(0, 12))
        
        # C. Forecast slider card
        forecast_card = self.create_card_frame(left_column)
        
        forecast_label_frame = tk.Frame(forecast_card, bg=COLOR_BG_CARD)
        forecast_label_frame.pack(fill='x', padx=16, pady=(12, 6))
        
        forecast_left = tk.Label(
            forecast_label_frame, text="FORECAST PERIOD",
            font=('Segoe UI', 9), fg=COLOR_TEXT_SECONDARY, bg=COLOR_BG_CARD
        )
        forecast_left.pack(side='left')
        
        self.forecast_display = tk.Label(
            forecast_label_frame, text="30 days",
            font=('Segoe UI', 11, 'bold'), fg=COLOR_ACCENT_GREEN, bg=COLOR_BG_CARD
        )
        self.forecast_display.pack(side='right')
        
        self.forecast_slider = tk.Scale(
            forecast_card, from_=7, to=90, orient='horizontal',
            variable=self.forecast_var, command=self.update_forecast_label,
            bg=COLOR_BG_CARD, fg=COLOR_ACCENT_GREEN,
            troughcolor=COLOR_BG_INPUT, highlightthickness=0, bd=0
        )
        self.forecast_slider.pack(fill='x', padx=16, pady=6)
        
        hint_forecast = tk.Label(
            forecast_card, text="7 days  ←————————→  90 days",
            font=('Segoe UI', 8), fg=COLOR_TEXT_HINT, bg=COLOR_BG_CARD
        )
        hint_forecast.pack(anchor='center', pady=(0, 12))
        
        # D. Display mode card
        mode_label = tk.Label(
            left_column, text="DISPLAY MODE",
            font=('Segoe UI', 9), fg=COLOR_TEXT_SECONDARY, bg=COLOR_BG_DARK
        )
        mode_label.pack(anchor='w', pady=(12, 6))
        
        display_options = [
            ("📊", "Report Only", "Metrics & AI insights", "popup"),
            ("📈", "Chart Only", "Visual price trend", "chart"),
            ("📋", "Report + Chart", "Full analysis ⭐", "both"),
        ]
        
        for emoji, title, desc, value in display_options:
            self.create_toggle_card(left_column, emoji, title, desc, value)
        
        # ── RIGHT COLUMN (60%) — Preview & Button ────────────────────────────
        right_column = tk.Frame(body_frame, bg=COLOR_BG_DARK)
        right_column.grid(row=0, column=1, sticky='nsew', padx=12, pady=12)
        right_column.rowconfigure(0, weight=1)
        
        # Preview panel
        preview_panel = tk.Frame(right_column, bg=COLOR_BG_CARD, 
                                highlightthickness=1, highlightbackground=COLOR_BORDER)
        preview_panel.pack(fill='both', expand=True, pady=(0, 12))
        
        # Center content in preview
        preview_inner = tk.Frame(preview_panel, bg=COLOR_BG_CARD)
        preview_inner.pack(fill='both', expand=True)
        
        # Emoji
        emoji_lbl = tk.Label(
            preview_inner, text="📈",
            font=('Segoe UI', 56), bg=COLOR_BG_CARD
        )
        emoji_lbl.pack(pady=(30, 10))
        
        # Title
        ready_title = tk.Label(
            preview_inner, text="Ready to Analyze",
            font=('Segoe UI', 16, 'bold'), fg=COLOR_TEXT_PRIMARY, bg=COLOR_BG_CARD
        )
        ready_title.pack(pady=5)
        
        # Subtitle
        ready_subtitle = tk.Label(
            preview_inner,
            text="Enter a stock ticker on the left\nthen click Analyze Stock below",
            font=('Segoe UI', 11), fg=COLOR_TEXT_SECONDARY, bg=COLOR_BG_CARD,
            justify='center', wraplength=350
        )
        ready_subtitle.pack(pady=(5, 40))
        
        # Metrics row — 4 cards
        metrics_frame = tk.Frame(right_column, bg=COLOR_BG_DARK)
        metrics_frame.pack(fill='x', pady=12)
        metrics_frame.columnconfigure(0, weight=1)
        metrics_frame.columnconfigure(1, weight=1)
        metrics_frame.columnconfigure(2, weight=1)
        metrics_frame.columnconfigure(3, weight=1)
        
        # Metric card 1: Current Price
        self.metric_current = self.create_metric_card(
            metrics_frame, "CURRENT PRICE", "—", "USD", 0
        )
        
        # Metric card 2: Forecast Price
        self.metric_forecast = self.create_metric_card(
            metrics_frame, "FORECAST", "—", "USD", 1
        )
        
        # Metric card 3: Change %
        self.metric_change = self.create_metric_card(
            metrics_frame, "CHANGE", "—", "%", 2
        )
        
        # Metric card 4: R² Score
        self.metric_r2 = self.create_metric_card(
            metrics_frame, "R² SCORE", "—", "Fit", 3
        )
        
        # Analyze button at bottom
        self.analyze_btn = tk.Button(
            right_column, text="🚀   ANALYZE STOCK",
            command=self.run_analysis,
            bg=COLOR_ACCENT_BLUE, fg="white",
            font=('Segoe UI', 13, 'bold'),
            bd=0, cursor="hand2", relief='flat',
            activebackground="#2563EB"
        )
        self.analyze_btn.pack(fill='x', ipady=14)
        self.analyze_btn.bind('<Enter>', 
                             lambda e: self.analyze_btn.config(bg="#2563EB"))
        self.analyze_btn.bind('<Leave>',
                             lambda e: self.analyze_btn.config(bg=COLOR_ACCENT_BLUE))
        
        # ── FOOTER — spans full width ───────────────────────────────────────
        sep_bottom = tk.Frame(self.root, bg=COLOR_SEPARATOR, height=1)
        sep_bottom.pack(side='bottom', fill='x')
        
        footer = tk.Frame(self.root, bg=COLOR_BG_CARD, height=28)
        footer.pack(side='bottom', fill='x')
        footer.pack_propagate(False)
        
        footer_left = tk.Label(
            footer, text="⚠  Educational purposes only. Not financial advice.",
            font=('Segoe UI', 8), fg=COLOR_TEXT_HINT, bg=COLOR_BG_CARD
        )
        footer_left.pack(side='left', padx=20, pady=5)
        
        self.footer_right = tk.Label(
            footer, text=self.get_current_datetime(),
            font=('Segoe UI', 8), fg=COLOR_TEXT_HINT, bg=COLOR_BG_CARD
        )
        self.footer_right.pack(side='right', padx=20, pady=5)
        
        # Update footer time every second
        self.update_footer_time()
    
    def create_card_frame(self, parent, padx=0, pady=8):
        """Helper: Create a styled card panel."""
        card = tk.Frame(parent, bg=COLOR_BG_CARD, highlightthickness=1,
                       highlightbackground=COLOR_BORDER)
        card.pack(fill='x', pady=pady)
        return card
    
    def create_metric_card(self, parent, label, value, unit, column):
        """Helper: Create a metric display card."""
        card = tk.Frame(parent, bg=COLOR_BG_CARD, highlightthickness=1,
                       highlightbackground=COLOR_BORDER)
        card.grid(row=0, column=column, sticky='ew', padx=6, pady=0)
        
        # Top label
        top_lbl = tk.Label(
            card, text=label,
            font=('Segoe UI', 8), fg=COLOR_TEXT_HINT, bg=COLOR_BG_CARD
        )
        top_lbl.pack(pady=(8, 2))
        
        # Value (will be updated)
        value_lbl = tk.Label(
            card, text=value,
            font=('Segoe UI', 18, 'bold'), fg=COLOR_TEXT_PRIMARY, bg=COLOR_BG_CARD
        )
        value_lbl.pack(pady=4)
        
        # Unit label
        unit_lbl = tk.Label(
            card, text=unit,
            font=('Segoe UI', 8), fg=COLOR_TEXT_HINT, bg=COLOR_BG_CARD
        )
        unit_lbl.pack(pady=(2, 8))
        
        # Store reference to value label for updates (dynamic attribute)
        # Use setattr to avoid Pylance type errors with tk.Label
        setattr(value_lbl, 'metric_column', column)
        
        return value_lbl
    
    def create_toggle_card(self, parent, emoji, title, desc, value):
        """Helper: Create a display mode toggle card."""
        card = tk.Frame(parent, bg=COLOR_BG_CARD, highlightthickness=2,
                       highlightbackground=COLOR_BORDER, height=44)
        card.pack(fill='x', pady=4)
        card.pack_propagate(False)
        
        def select_option(e=None):
            self.display_var.set(value)
            self.update_toggle_cards()
        
        # Bind click to frame and all children
        card.bind('<Button-1>', select_option)
        
        content = tk.Frame(card, bg=COLOR_BG_CARD)
        content.pack(fill='both', expand=True, padx=12, pady=8)
        content.bind('<Button-1>', select_option)
        
        # Left: emoji + title
        left = tk.Frame(content, bg=COLOR_BG_CARD)
        left.pack(side='left')
        left.bind('<Button-1>', select_option)
        
        emoji_lbl = tk.Label(left, text=emoji, font=('Segoe UI', 14),
                            bg=COLOR_BG_CARD)
        emoji_lbl.pack(side='left', padx=(0, 10))
        emoji_lbl.bind('<Button-1>', select_option)
        
        title_lbl = tk.Label(left, text=title,
                            font=('Segoe UI', 10, 'bold'),
                            fg=COLOR_TEXT_PRIMARY, bg=COLOR_BG_CARD)
        title_lbl.pack(side='left')
        title_lbl.bind('<Button-1>', select_option)
        
        # Right: description
        desc_lbl = tk.Label(content, text=desc,
                           font=('Segoe UI', 9), fg=COLOR_TEXT_HINT,
                           bg=COLOR_BG_CARD)
        desc_lbl.pack(side='right')
        desc_lbl.bind('<Button-1>', select_option)
        
        # Store for updates
        self.toggle_cards.append((card, value))
        self.update_toggle_cards()
    
    def update_toggle_cards(self):
        """Update toggle card styling based on selection."""
        for card, value in self.toggle_cards:
            if self.display_var.get() == value:
                card.config(bg=COLOR_BG_HOVER, highlightbackground=COLOR_ACCENT_BLUE)
                for widget in card.winfo_children():
                    self.set_widget_bg_recursive(widget, COLOR_BG_HOVER)
            else:
                card.config(bg=COLOR_BG_CARD, highlightbackground=COLOR_BORDER)
                for widget in card.winfo_children():
                    self.set_widget_bg_recursive(widget, COLOR_BG_CARD)
    
    def set_widget_bg_recursive(self, widget, color):
        """Recursively set background color."""
        try:
            widget.config(bg=color)
        except:
            pass
        for child in widget.winfo_children():
            self.set_widget_bg_recursive(child, color)
    
    def update_history_label(self, value):
        """Update history days display."""
        days = int(float(value))
        self.history_display.config(text=f"{days} days")
    
    def update_forecast_label(self, value):
        """Update forecast days display."""
        days = int(float(value))
        self.forecast_display.config(text=f"{days} days")
    
    def get_current_datetime(self):
        """Get formatted current date/time."""
        return datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    
    def update_footer_time(self):
        """Update footer time every second."""
        self.footer_right.config(text=self.get_current_datetime())
        self.root.after(1000, self.update_footer_time)
    
    def update_metric_displays(self, results):
        """Update metric card values after analysis."""
        self.metric_current.config(text=f"${results['current_price']:.2f}")
        self.metric_forecast.config(text=f"${results['forecast_price']:.2f}")
        
        change_color = COLOR_ACCENT_GREEN if results['pct_change'] >= 0 else COLOR_ACCENT_RED
        self.metric_change.config(
            text=f"{results['pct_change']:+.2f}",
            fg=change_color
        )
        
        self.metric_r2.config(text=f"{results['r2']:.3f}")
    
    def run_analysis(self):
        """Run the stock analysis workflow."""
        ticker = self.ticker_var.get().strip().upper()
        history_days = int(self.history_var.get())
        forecast_days = int(self.forecast_var.get())
        display_mode = self.display_var.get()
        
        if not ticker:
            # ⚠️  ERROR POPUP: Show error message if ticker input is empty
            messagebox.showerror("Error", "Please enter a stock ticker symbol.")
            return
        
        # ── Show progress window ────────────────────────────────────────────
        # 🔄 PROGRESS POPUP: Display modal window with animated loading indicator during analysis
        progress_window = tk.Toplevel(self.root)
        progress_window.title("Analyzing...")
        progress_window.geometry("460x200")
        progress_window.configure(bg=COLOR_BG_CARD, highlightthickness=1,
                                 highlightbackground=COLOR_BORDER)
        progress_window.resizable(False, False)
        progress_window.transient(self.root)
        progress_window.grab_set()
        
        # Center on parent
        x = self.root.winfo_x() + (self.root.winfo_width() // 2) - 230
        y = self.root.winfo_y() + (self.root.winfo_height() // 2) - 100
        progress_window.geometry(f"460x200+{x}+{y}")
        
        # Content
        prog_frame = tk.Frame(progress_window, bg=COLOR_BG_CARD)
        prog_frame.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Title
        title_lbl = tk.Label(
            prog_frame, text=f"🔄 Analyzing {ticker}...",
            font=('Segoe UI', 13, 'bold'), fg=COLOR_TEXT_PRIMARY, bg=COLOR_BG_CARD
        )
        title_lbl.pack(pady=10)
        
        # Animated dots label
        self.dots_label = tk.Label(
            prog_frame, text="Fetching data .",
            font=('Segoe UI', 11), fg=COLOR_TEXT_SECONDARY, bg=COLOR_BG_CARD
        )
        self.dots_label.pack(pady=10)
        
        # Progress bar
        self.progress_bar = ttk.Progressbar(
            prog_frame, mode='indeterminate', length=400
        )
        self.progress_bar.pack(pady=20)
        self.progress_bar.start()
        
        # Animate dots
        self.dot_count = 0
        self.animate_dots(self.dots_label)
        
        progress_window.update()
        
        try:
            # Run analysis
            df = fetch_data(ticker, history_days)
            results = run_regression(df, forecast_days)
            ai_insights = pythonthinker_analyze(ticker, results, forecast_days)
            
            progress_window.destroy()
            
            # Update metric displays
            self.update_metric_displays(results)
            
            # Display results based on selection
            # 📊 DISPLAY RESULTS: Show report popup and/or chart based on user's display mode selection
            if display_mode in ["popup", "both"]:
                # 🖥️  SHOW POPUP: Display analysis report in popup window
                show_analysis_popup(ticker, results, ai_insights, forecast_days)
            
            if display_mode in ["chart", "both"]:
                # 📈 SHOW CHART: Display matplotlib price forecast chart
                plot_results(ticker, results, forecast_days)
        
        except (ValueError, RuntimeError) as err:
            progress_window.destroy()
            # ❌ ERROR POPUP: Display analysis error message to user
            messagebox.showerror("Analysis Error", str(err))
        except Exception as err:
            progress_window.destroy()
            # ❌ ERROR POPUP: Display unexpected error message with details
            messagebox.showerror("Unexpected Error", f"An error occurred:\n{str(err)}")
    
    def animate_dots(self, label):
        """Animate dots in progress label."""
        dots = [".", "..", "..."]
        self.dot_count = (self.dot_count + 1) % 3
        label.config(text=f"Fetching data {dots[self.dot_count]}")
        label.after(400, lambda: self.animate_dots(label))


def main() -> None:
    """Launch the responsive modern GUI application."""
    root = tk.Tk()
    app = StockAnalyzerApp(root)
    root.mainloop()
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()