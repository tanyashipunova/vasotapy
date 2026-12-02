# ML Contest Recommendations Ranking
_November 2026_

## Metrics
The primary metric for this competition is **NDCG**.

## Data Zipped Structure

```text
competition/
├── readme.md
├── sample_submission.parquet
└──{{train, val, test}}/
    ├── impressions/
    │   ├── part-*.parquet
    │   └── _SUCCESS
    └── item_embeddings/
        ├── data.memmap
        └── data.meta
```

## Baseline
- catboost_baseline.py
- neural_baseline.py

## My Results

### Tech Stack
- **Iron:** PC on CPU with 16 GB RAM
- **Language:** Python
- **Data Manipulation:** Polars, Pandas, Numpy
- **Machine Learning:** CatBoost, Torch, LightGBM

### Solution with LightGBM
- due to iron limits val was splitted into new train and new val
- committed to `lgb` (steps: `features` -> `train` -> `predict`)
- NDCG ~ 0,34791978  (+23,56%)

### Blending
- basic blend
    - lgb + nn (`weight_val_preds` -> `blend_predictions_basic`)
    - NDCG ~ 0,35125194 (+24,74%)
- advanced blend
    - lgb + nn
    - run `submit_parquet_report` and show statistics to LLM
    - LLM advice to improve metric -> `blend_predictions_advanced`
    - NDCG ~ 0,35318601 (+25,43%)

