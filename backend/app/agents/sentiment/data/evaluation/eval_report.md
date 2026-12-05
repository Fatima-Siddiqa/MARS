# Sentiment agent: point-in-time evaluation

## in-sample 2021-2023 (2021-01-01 to 2023-12-29)
Ticker-days: 7376 (with own news: 5937)

| Target | Signal | Mean daily IC | NW t | Days | Pooled IC |
|---|---|---|---|---|---|
| react_1d | agent_score | 0.0147 | 1.23 | 739 | 0.0057 |
| react_1d | agent_score_news_days | 0.0186 | 1.35 | 730 | 0.0057 |
| react_1d | baseline_raw_tone | 0.0230 | 1.87 | 739 | 0.0150 |
| react_1d | baseline_momentum_20d | 0.0168 | 1.23 | 739 | 0.0074 |
| trade_1d | agent_score | 0.0085 | 0.69 | 739 | 0.0099 |
| trade_1d | agent_score_news_days | 0.0033 | 0.24 | 730 | 0.0055 |
| trade_1d | baseline_raw_tone | 0.0292 | 2.27 | 739 | 0.0259 |
| trade_1d | baseline_momentum_20d | 0.0289 | 2.08 | 739 | 0.0249 |
| trade_5d | agent_score | -0.0267 | -1.24 | 739 | -0.0188 |
| trade_5d | agent_score_news_days | -0.0359 | -1.54 | 730 | -0.0293 |
| trade_5d | baseline_raw_tone | 0.0064 | 0.29 | 739 | 0.0098 |
| trade_5d | baseline_momentum_20d | 0.0221 | 0.94 | 739 | 0.0266 |

| Target | Base rate up | Bullish n / hit / edge / mean bp | Bearish n / hit / edge / mean bp | Neutral mean bp |
|---|---|---|---|---|
| react_1d | 0.4563 | 516 / 0.4806 / 0.0243 / 6.2 | 339 / 0.5782 / 0.0345 / -2.3 | 0.9 |
| trade_1d | 0.471 | 516 / 0.4864 / 0.0154 / 2.7 | 339 / 0.5634 / 0.035 / -4.9 | 0.0 |
| trade_5d | 0.4601 | 516 / 0.4826 / 0.0224 / 23.6 | 339 / 0.5251 / -0.0148 / 16.8 | -2.7 |

## test 2024+ (2024-01-01 to 2026-10-07)
Ticker-days: 6755 (with own news: 5226)

| Target | Signal | Mean daily IC | NW t | Days | Pooled IC |
|---|---|---|---|---|---|
| react_1d | agent_score | 0.0015 | 0.11 | 675 | -0.0015 |
| react_1d | agent_score_news_days | -0.0024 | -0.15 | 643 | -0.0109 |
| react_1d | baseline_raw_tone | 0.0044 | 0.33 | 675 | 0.0009 |
| react_1d | baseline_momentum_20d | -0.0082 | -0.57 | 675 | -0.0171 |
| trade_1d | agent_score | -0.0055 | -0.41 | 675 | 0.0055 |
| trade_1d | agent_score_news_days | 0.0001 | 0.01 | 643 | -0.0027 |
| trade_1d | baseline_raw_tone | 0.0012 | 0.09 | 675 | -0.0013 |
| trade_1d | baseline_momentum_20d | -0.0098 | -0.66 | 675 | -0.0251 |
| trade_5d | agent_score | -0.0395 | -1.79 | 671 | -0.0131 |
| trade_5d | agent_score_news_days | -0.0360 | -1.38 | 639 | -0.0166 |
| trade_5d | baseline_raw_tone | -0.0094 | -0.42 | 671 | -0.0074 |
| trade_5d | baseline_momentum_20d | -0.0151 | -0.62 | 671 | -0.0406 |

| Target | Base rate up | Bullish n / hit / edge / mean bp | Bearish n / hit / edge / mean bp | Neutral mean bp |
|---|---|---|---|---|
| react_1d | 0.4431 | 745 / 0.4376 / -0.0056 / -0.8 | 442 / 0.5294 / -0.0274 / 3.3 | 3.1 |
| trade_1d | 0.4608 | 745 / 0.455 / -0.0058 / -4.6 | 442 / 0.5249 / -0.0128 / 1.3 | 0.5 |
| trade_5d | 0.4564 | 744 / 0.4382 / -0.0182 / -21.9 | 437 / 0.4989 / -0.0448 / 21.7 | 1.2 |
