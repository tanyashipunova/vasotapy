import polars as pl


def blend_advanced(
    df_lgb: pl.DataFrame,
    df_nn: pl.DataFrame,
    w_lgb: float = 0.5,
    method: str = "zscore",  # "zscore", "rank", "power_rank", "softmax"
    temp: float = 1.0,
    power: float = 2.0,
) -> pl.DataFrame:
  df = df_lgb.join(df_nn, on=["feed_id", "item_id"], suffix="_nn")
  w_nn = 1.0 - w_lgb

  if method == "zscore":
    df = df.with_columns([
        (
            (pl.col("score") - pl.col("score").mean().over("feed_id"))
            / (pl.col("score").std().over("feed_id") + 1e-8)
        ).alias("s_lgb"),
        (
            (pl.col("score_nn") - pl.col("score_nn").mean().over("feed_id"))
            / (pl.col("score_nn").std().over("feed_id") + 1e-8)
        ).alias("s_nn"),
    ])

  elif method == "rank":
    df = df.with_columns([
        (
            pl.col("score").rank().over("feed_id")
            / pl.col("score").count().over("feed_id")
        ).alias("s_lgb"),
        (
            pl.col("score_nn").rank().over("feed_id")
            / pl.col("score_nn").count().over("feed_id")
        ).alias("s_nn"),
    ])

  elif method == "power_rank":
    df = df.with_columns([
        (
            (
                pl.col("score").rank().over("feed_id")
                / pl.col("score").count().over("feed_id")
            )
            ** power
        ).alias("s_lgb"),
        (
            (
                pl.col("score_nn").rank().over("feed_id")
                / pl.col("score_nn").count().over("feed_id")
            )
            ** power
        ).alias("s_nn"),
    ])

  elif method == "softmax":
    # Вычитаем max для численной стабильности перед exp
    df = df.with_columns([
        ((pl.col("score") - pl.col("score").max().over("feed_id")) / temp)
        .exp()
        .alias("exp_lgb"),
        ((pl.col("score_nn") - pl.col("score_nn").max().over("feed_id")) / temp)
        .exp()
        .alias("exp_nn"),
    ]).with_columns([
        (pl.col("exp_lgb") / pl.col("exp_lgb").sum().over("feed_id")).alias(
            "s_lgb"
        ),
        (pl.col("exp_nn") / pl.col("exp_nn").sum().over("feed_id")).alias(
            "s_nn"
        ),
    ])

  return df.select([
      "feed_id",
      "item_id",
      (w_lgb * pl.col("s_lgb") + w_nn * pl.col("s_nn")).alias("score"),
  ])
