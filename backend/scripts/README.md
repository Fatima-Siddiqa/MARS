# scripts/
One-off helper scripts (data backfills, seeding, manual agent runs).
Run from `backend/`, e.g. `python -m scripts.seed_tickers`.

Technical agent:
- `train_technical_model` - walk-forward evidence + production artifact and model card (retrain
  after pulling: the card now carries per-regime reliability and the argmax decision rule).
- `rule_vs_model_walkforward` - rule score vs trained Random Forest on identical folds.
- `walk_forward_compare` / `train_compare_models` - model-family comparison.

FX Impact agent:
- `fx_walkforward` - walk-forward reliability of the FX agent per FX regime -> `data/processed/fx/fx_card.json`
  (run after pulling and whenever prices, FX data or profiles change; the agent's confidence is 0 without it).
