# Can Macro Data Predict Stock Market Drawdowns?

**Predicting 10%+ S&P 500 declines with macroeconomic, financial-market and insider-trading data**

DS 201 Final Project · Lafayette College · Miles Nienstadt

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/miless916/DS201-Final/blob/main/drawdown_tutorial.ipynb)

| | |
|---|---|
| 📓 **Tutorial notebook** | [`drawdown_tutorial.ipynb`](drawdown_tutorial.ipynb) |
| ☁️ **Run it in the cloud** | [Open in Google Colab](https://colab.research.google.com/github/miless916/DS201-Final/blob/main/drawdown_tutorial.ipynb) |
| 🎥 **Tutorial video** | [https://youtu.be/i-vcGxvWxEo?si=9jgeUlLy690d3cA3](#) |
| 🎤 **Presentation video** |[https://youtu.be/77_t-ApU3-8](#) |
| 🌐 **Project page** | [miless916.github.io/DS201-Final](https://miless916.github.io/DS201-Final/) |

---

## The question

Large stock market declines do lasting damage to investors, retirement savers and institutions that must
sell at the bottom. This project asks:

> **Can macroeconomic and financial-market indicators predict whether the S&P 500 will fall 10% or more
> within the next 6 months?**

The decision it supports: *should an investor reduce stock exposure now?* A 6-month horizon was chosen
because a warning is only useful if an investor can act on it.

The notebook is a self-contained tutorial that walks through the full data science process (Business
Understanding, Data Understanding, Data Preparation, EDA, Modeling & Evaluation, and Deployment), with
every dataset downloaded automatically.

## Data

All data are free, public and downloaded by [`download_data.py`](download_data.py) (no API keys):

| Source | Series | Period |
|---|---|---|
| Yahoo Finance | S&P 500 index, daily | 1985– |
| FRED (St. Louis Fed) | Yield curve (10y − 3m), Baa credit spread, unemployment, jobless claims, fed funds rate, CPI, Chicago Fed financial conditions (NFCI), VIX, NBER recessions | 1985– (VIX 1990–) |
| SEC EDGAR | Insider Transactions Data Sets (Form 4 open-market purchases and sales) | 2006– |

The data are combined into **one monthly dataset (1986–2026, 491 months)**. Each month is labeled 1 if the
S&P 500 falls 10%+ below that month's close at any point in the next 6 months. That happened in **21% of
months**, grouped into about **20 separate drawdown episodes**.

![S&P 500, drawdowns from peak, and the months labeled as followed by a 10%+ drawdown](images/drawdowns_timeline.png)

## Key findings

### 1. Over the full history, the warning signs make economic sense

Before drawdowns, financial conditions were tighter, credit spreads wider and volatility higher. The Fed
was cutting rates, unemployment was *low* (late in the business cycle), and the yield curve had been flat
or inverted **a year earlier**. The yield curve gives the longest warning: its value 12–20 months ago is
far more informative than today's.

### 2. Insiders are contrarian: they buy declines, but heavy selling did not predict tops

Corporate insiders' net buying moves strongly against the market's past return (correlation −0.73).
Heavy insider buying happens when the market is already well below its peak (median −16%), but insiders
tend to buy *early* in a decline. Heavy insider selling happens near market highs, but it was **not**
followed by drawdowns more often than usual at the 6-month horizon.

### 3. Out of sample, the models barely beat a coin flip

Models were trained on **1986–2009** and tested on **2010–2026**, years they never saw.

| Model | Test ROC-AUC | Excluding COVID |
|---|---|---|
| Base rate (no skill) | 0.50 | 0.50 |
| Yield-curve rule (inverted 12 months ago) | 0.51 | 0.54 |
| **Logistic regression** | **0.57** | **0.60** |
| Random forest | 0.50 | 0.53 |

*ROC-AUC: 0.5 = random guessing, 1.0 = perfect ranking of risky vs. calm months.*

The models warned before only 3–4 of the 12 drawdown episodes after 2010.

### 4. Why: the relationships changed after 2010

Before 2010, drawdowns came with visible stress, mostly from the long 2000–02 and 2008 bear markets.
After 2010, most declines struck **calm, rising markets** through sudden shocks: the 2011 debt ceiling,
China in 2015, Fed tightening in 2018, COVID, the 2022 inflation shock and the 2025 tariffs. **Seven of
twelve indicators point the opposite way** in the two periods, and the lagged yield curve, the strongest
signal before 2010, carries almost no information after it. This is called *non-stationarity*, and it is
a central challenge in financial prediction.

![Standardized difference of each indicator before drawdowns, training vs. test period](images/relationships_changed.png)

### 5. Following the model lowers risk but costs return

A strategy that moves to cash whenever the model warns (random forest, chosen by cross-validation on the
training data) was compared with buying and holding the S&P 500 over 2010–2026:

| | Buy and hold | Strategy |
|---|---|---|
| Growth of $1 | $6.98 | $5.36 |
| Annual return | 13% | 11% |
| Worst decline | −25% | −17% |
| Sharpe ratio | 0.79 | 0.80 |
| Time in stocks | 100% | 88% |

The strategy cut roughly half of the 2018, 2020 and 2022 losses but missed 2010–11. In its 24 months in
cash, the S&P 500 rose 34%.

![Backtest: growth of $1, buy and hold vs. following the model's warnings](images/backtest.png)

## Recommendation

**These indicators are not a reliable tool for timing short-term drawdowns**, and most investors are better
off staying invested. The model is useful as a **risk gauge**: an investor who cares more about avoiding
deep losses than about maximizing return can use its readings to review or trim stock exposure,
accepting lower returns in exchange for smaller declines.

## Deployment: today's reading

The final logistic regression is refit on all data and saved to [`models/`](models/) with a
[model card](models/model_card.json). Each month it reports an **estimated probability** of a 10%+ drawdown
within 6 months, and a **risk level**:

| Level | Estimated probability |
|---|---|
| Normal | at or below the historical average (≤ 21%) |
| Elevated | above average (> 21%) |
| High | more than 1 standard deviation above average (> 32%) |

**November 2026: 26%, Elevated.** The main drivers are the flat yield curve a year ago and low unemployment.
Narrow credit spreads are the main factor holding the risk down.

![Estimated drawdown probability over the last three years](images/forecast_today.png)

![What drives the latest forecast](images/forecast_drivers.png)

*To update the forecast, rerun the notebook after each month ends. The latest readings are saved in
[`outputs/latest_predictions.csv`](outputs/latest_predictions.csv).*

## Methods at a glance

- **Data preparation:** monthly month-end values. Unemployment and CPI are lagged one month to match their
  release dates (no look-ahead). The October 2025 gap caused by the government shutdown was interpolated.
  The COVID labor-market spike (Mar 2020–Feb 2021) was identified from the data and excluded from training.
- **Models:** logistic regression (L2, balanced class weights) and random forest, compared with two
  baselines.
- **Validation:** time-based train/test split with a 6-month purge gap. Hyperparameters were tuned with
  time-series cross-validation inside the training period. Warning thresholds were chosen by F1.
- **Evaluation:** ROC-AUC, PR-AUC, precision/recall, an episode-level scorecard, results with and without
  COVID, permutation importance, robustness checks (12-month horizon, no lagged yield curve, insider
  extension), and a backtest.

## How to run it

**In the cloud:** click the **Open in Colab** badge above and choose *Runtime → Run all*. The first cell
clones this repository and installs the requirements.

**Locally:**

```bash
git clone https://github.com/miless916/DS201-Final.git
cd DS201-Final
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook drawdown_tutorial.ipynb
```

The first run downloads the SEC insider files (a few minutes). If a data source is unavailable, the notebook
falls back to the copies saved in `data/raw/`.

## Repository structure

```
DS201-Final/
├── drawdown_tutorial.ipynb     # the tutorial: all steps, code and explanations
├── download_data.py            # downloads every dataset (Yahoo Finance, FRED, SEC)
├── requirements.txt
├── data/
│   ├── raw/                    # downloaded data + manifest.csv (source, dates, rows)
│   └── processed/              # monthly modeling dataset
├── models/                     # saved final model + model card
├── outputs/                    # latest forecasts
└── images/                     # figures used in this README
```

## Limitations

Monthly data and a single market (S&P 500 price index, without dividends). Only about 20 drawdown
episodes since 1986. Sudden shocks (1987, COVID) cannot be anticipated by slowly moving indicators. The
backtest ignores trading costs and taxes. The insider analysis covers 2006 onward only.

## References

- Carriero, A., Clark, T. E., Marcellino, M., & Mertens, E. (2022). Addressing COVID-19 outliers in BVARs
  with stochastic volatility. *Review of Economics and Statistics*.
- Lakonishok, J., & Lee, I. (2001). Are insider trades informative? *Review of Financial Studies*, 14(1), 79–111.
- Lenza, M., & Primiceri, G. E. (2022). How to estimate a vector autoregression after March 2020.
  *Journal of Applied Econometrics*, 37(4), 688–699.
- McCracken, M. W., & Ng, S. (2016). FRED-MD: A monthly database for macroeconomic research.
  *Journal of Business & Economic Statistics*, 34(4), 574–589.
- Schorfheide, F., & Song, D. (2021). Real-time forecasting with a (standard) mixed-frequency VAR during a
  pandemic. NBER Working Paper 29535.
- Seyhun, H. N. (1988). The information content of aggregate insider trading. *Journal of Business*, 61(1), 1–24.
