# QuantPy: Comprehensive Codebase Explanation & Tutorial

Welcome to the definitive guide for **QuantPy**, a quantitative finance framework in Python. This document is designed to take you from a basic understanding to an advanced level, covering the file structures, coding patterns, and a step-by-step guide on how to run this framework on *any* data.

---

## 1. High-Level Overview

**QuantPy** provides a set of tools to evaluate financial assets, construct optimized portfolios, profile trading events, and calculate technical indicators.

### Key Capabilities:
- Downloading and structuring daily returns of assets.
- Calculating Alpha, Beta, and Sharpe ratios.
- Portfolio Optimization: Efficient Frontiers and Minimum Variance portfolios.
- Event Profiling: Analyzing how assets react to specific events (e.g., price spikes).
- Technical Indicators: Moving Averages, MACD, and Stochastic Oscillators.

---

## 2. File Information and Coding Structures

The core logic lives in the `quantpy/` directory, while the `examples/` directory shows how to use the framework.

### A. `quantpy/portfolio.py` (The Core Engine)
**Purpose:** Handles data ingestion, basic metric calculations, and portfolio optimization (Markowitz Portfolio Theory).

**Coding Structure:**
- **`class Portfolio`**: The central object. When initialized (`__init__`), it takes a list of stock symbols, a start date, an end date, and a benchmark symbol (defaulting to the S&P 500: `^GSPC`).
- **Data Ingestion (`__init__`)**: Historically, it used `pandas.io.data.DataReader` to fetch data from Yahoo Finance. It stores each asset's data in a dictionary: `self.asset[symbol] = DataFrame`.
- **Metrics Calculation (`__init__`)**: Automatically calculates `Return` (daily difference in Adjusted Close), `Beta` (covariance with the benchmark), `Alpha`, and the `Sharpe` ratio.
- **Utility Methods**:
  - `nplot()`: Plots the normalized price of an asset (starting at 1.0).
  - `returns()`, `betas()`, `cov()`: Helper methods to extract pandas Series/DataFrames of returns, betas, and the covariance matrix across all assets in the portfolio.
- **Optimization Methods (Advanced)**:
  - `get_w()`: Calculates optimal weights for the portfolio (either maximum Sharpe or characteristic). Uses linear algebra (`numpy.linalg.inv`) to invert the covariance matrix.
  - `efficient_frontier()` & `efficient_frontier_plot()`: Calculates and plots the Efficient Frontier, sweeping through different risk profiles to find the maximum return for each level of risk.
  - `min_var_w_ret(ret)`: Finds the minimum variance portfolio weights that yield a specific target return.

### B. `quantpy/event_profiler.py` (Event Studies)
**Purpose:** Analyzes how an asset's price behaves before and after a specific "event".

**Coding Structure:**
- **`event_profiler(asset, truth, periods=5)`**:
  - `asset`: A 1D array or pandas Series of asset prices.
  - `truth`: A binary array (1s and 0s) indicating when an event occurred.
  - The function slices the asset data `periods` days before and `periods` days after the event, normalizing the prices so the event day is exactly 1.0. It returns a matrix of these time slices.
- **`plot_event_profile(events)`**: Calculates the mean and standard deviation across all captured events and plots an errorbar chart showing the average price trajectory.

### C. `quantpy/technical_indicators.py` (Market Signals)
**Purpose:** Pure functional module providing standard technical analysis metrics.

**Coding Structure:**
- **Functional Paradigm**: Unlike `portfolio.py`, this file uses standalone functions. Each function takes a pandas Series or DataFrame (`data`) and returns a transformed Series/DataFrame.
- **Functions included**:
  - `sma()` / `smstd()`: Simple Moving Average and Standard Deviation.
  - `ema()` / `emstd()`: Exponential Moving Average and Standard Deviation.
  - `macd()`: Moving Average Convergence/Divergence. Returns the MACD line, the Signal line, and the Histogram.
  - `full_stochastic()`: Calculates the Stochastic Oscillator (%K and %D), which requires the dataframe to have 'High', 'Low', and 'Close' columns.

### D. `quantpy/fundamental_indicators.py`
**Purpose:** Placeholder for fundamental analysis (e.g., P/E ratios).
**Coding Structure:** Currently contains an empty `peg()` function.

---

## 3. Step-by-Step: How to Run QuantPy on ANY Data

### The "Legacy Data" Problem
QuantPy was written using `pandas.io.data`, a module that was removed from modern versions of Pandas. If you run the code as-is today, it will fail to download Yahoo data.

To use QuantPy on *any* data (whether from modern APIs like `yfinance` or local CSV files), you need to understand the **Data Contract**.

### The Data Contract (Basic Level)
For QuantPy to work, `self.asset[symbol]` must be a pandas DataFrame containing at least:
1. An `'Adj Close'` column (used for calculating returns and normalized plots).
2. For some technical indicators, `'High'`, `'Low'`, and `'Close'` columns.
3. The index of the DataFrame should be a `DatetimeIndex`.

### Advanced Level: Injecting Custom Data

Instead of relying on QuantPy to download data, you can bypass the broken `__init__` method and inject your own DataFrames.

#### Step 1: Create a Custom Portfolio Class Wrapper
You can create a child class or a simple script that overwrites how the data is loaded.

```python
import pandas as pd
import numpy as np
from quantpy.portfolio import Portfolio

# 1. Prepare your custom data (e.g., from a CSV)
# Let's assume you have a CSV with columns: Date, Open, High, Low, Close, Adj Close, Volume
df_apple = pd.read_csv('AAPL_custom_data.csv', index_col='Date', parse_dates=True)
df_benchmark = pd.read_csv('SP500_custom_data.csv', index_col='Date', parse_dates=True)

# 2. Create an empty Portfolio object by bypassing the original __init__
class CustomPortfolio(Portfolio):
    def __init__(self, custom_data_dict, benchmark_df):
        self.asset = {}

        # Load benchmark
        self.benchmark = benchmark_df
        # Calculate Benchmark Return
        self.benchmark['Return'] = self.benchmark['Adj Close'].diff()

        # Load custom assets
        for symbol, df in custom_data_dict.items():
            self.asset[symbol] = df
            # Calculate Return
            self.asset[symbol]['Return'] = self.asset[symbol]['Adj Close'].diff()

            # Calculate Beta
            A = self.asset[symbol]['Return'].fillna(0)
            B = self.benchmark['Return'].fillna(0)
            # Align indices to ensure covariance calculates correctly
            aligned = pd.concat([A, B], axis=1).dropna()
            cov_matrix = np.cov(aligned.iloc[:,0], aligned.iloc[:,1])
            self.asset[symbol]['Beta'] = cov_matrix[0, 1] / cov_matrix[1, 1]

            # Calculate Alpha
            self.asset[symbol]['Alpha'] = self.asset[symbol]['Return'] - (self.asset[symbol]['Beta'] * self.benchmark['Return'])

            # Calculate Sharpe
            tmp = self.asset[symbol]['Return'].fillna(0)
            self.asset[symbol]['Sharpe'] = np.sqrt(len(tmp)) * np.mean(tmp) / np.std(tmp)

# 3. Instantiate and run optimization
data_dict = {'AAPL': df_apple}
my_portfolio = CustomPortfolio(data_dict, df_benchmark)

# Now you can use all of QuantPy's advanced features on your CSV data!
my_portfolio.efficient_frontier_plot()
```

#### Step 2: Running the Event Profiler on Custom Data
The event profiler doesn't care about the `Portfolio` class; it just needs a 1D array of prices and a 1D array of 1s and 0s (the "truth" array).

```python
import quantpy as qp
import pandas as pd
import numpy as np

# Load custom data
df = pd.read_csv('BTC_USD.csv', index_col='Date', parse_dates=True)
prices = df['Adj Close'].values

# Define an event: E.g., when the price drops by more than 5% in a single day
truth = np.zeros(len(prices))
for i in range(1, len(prices)):
    daily_change = (prices[i] - prices[i-1]) / prices[i-1]
    if daily_change < -0.05:
        truth[i] = 1

# Profile the event (look 10 days before and 10 days after)
profiles = qp.event_profiler(prices, truth, periods=10)

# Plot the average behavior of the asset around this 5% drop event
qp.plot_event_profile(profiles, name='Bitcoin Behavior Around 5% Drops')
```

#### Step 3: Running Technical Indicators on Custom Data
Technical indicators simply require a Pandas Series or DataFrame. Modern Pandas (version 1.0+) deprecated `pd.rolling_mean` and `pd.ewma`.

If you are using modern Pandas, the formulas in `quantpy/technical_indicators.py` need a slight adjustment in your mind (or you can edit the file):
- `pd.rolling_mean(data, window)` becomes `data.rolling(window).mean()`
- `pd.ewma(data, span=window)` becomes `data.ewm(span=window).mean()`

**Usage Example on Custom Data:**
```python
import quantpy as qp
import pandas as pd

# Load custom data
df = pd.read_csv('EURUSD.csv', index_col='Date', parse_dates=True)

# Run MACD (assuming you updated the code syntax for modern pandas, or are using an older pandas version < 0.20)
macd_line, signal_line, histogram = qp.macd(df['Adj Close'])

# Plotting the result
import matplotlib.pyplot as plt
plt.plot(macd_line, label='MACD')
plt.plot(signal_line, label='Signal')
plt.bar(histogram.index, histogram.values, label='Histogram')
plt.legend()
plt.show()
```

---

## Conclusion

By understanding the **Data Contract** (that QuantPy fundamentally expects Pandas DataFrames with an `'Adj Close'` column), you can easily bypass the broken Yahoo data downloader and feed any data—crypto, forex, alternative data, or local CSVs—directly into the framework to utilize its powerful mathematical models and event profilers.
