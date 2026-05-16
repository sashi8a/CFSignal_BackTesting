# Finance Research Guide

This project is designed to help you think like a careful researcher instead of jumping straight from a forecast to a trade.

## Strategy design checklist

For every new strategy idea, write down:

1. Economic intuition: why should this signal plausibly matter for the assets?
2. Observable rule: what exact forecast threshold, rank, or mapping changes the portfolio?
3. Timing: when is the signal known, and when can the portfolio trade on it?
4. Risk story: when would this intuition fail?
5. Benchmark: what simple baseline must this beat?
6. Rejection condition: what evidence would make you discard the idea?

## Good beginner workflow

1. Start with a simple baseline forecast and simple baseline allocation.
2. Prove the data pipeline and no-leakage assumptions first.
3. Add one signal-driven strategy.
4. Compare to equal-weight and buy-and-hold.
5. Add transaction costs and rebalance lag.
6. Only then test more complex models or multi-signal ideas.

## Common mistakes to avoid

- Using revised or future information by accident.
- Comparing a complex strategy only against weak benchmarks.
- Optimizing too many parameters on the same period.
- Confusing predictive accuracy with investment usefulness.
- Ignoring turnover and trading friction.
- Over-interpreting one lucky backtest window.
