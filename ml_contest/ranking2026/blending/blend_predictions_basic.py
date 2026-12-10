# [details] Подробности на вики-странице ai-agents-costs/wiki/ML-Contest-Ranking

import polars as pl
import numpy as np

def blend_predictions(df_cb: pl.DataFrame, df_nn: pl.DataFrame, weight_cb: float) -> pl.DataFrame:
    # [join] Объединяем предсказания двух моделей по ключам
    df = df_cb.rename({"score": "score_cb"}).join(
        df_nn.rename({"score": "score_nn"}),
        on=["feed_id", "item_id"],
        how="inner"
    )
    
    # [normalize] Нормализуем оценки внутри каждого feed_id (метод Z-score)
    df = df.with_columns([
        ((pl.col("score_cb") - pl.col("score_cb").mean().over("feed_id")) / 
         (pl.col("score_cb").std().over("feed_id") + 1e-8)).alias("norm_cb"),
        ((pl.col("score_nn") - pl.col("score_nn").mean().over("feed_id")) / 
         (pl.col("score_nn").std().over("feed_id") + 1e-8)).alias("norm_nn"),
    ])
    
    # [blend] Смешиваем с подобранным весом
    df = df.with_columns(
        (weight_cb * pl.col("norm_cb") + (1.0 - weight_cb) * pl.col("norm_nn"))
        .cast(pl.Float32)
        .alias("score")
    )
    
    return df.select(["feed_id", "item_id", "score"])
