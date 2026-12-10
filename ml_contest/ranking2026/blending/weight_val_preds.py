import numpy as np
import polars as pl


def load_val_targets(val_impressions_glob: str) -> pl.DataFrame:
    """[reading val] Читает истинные метки из val-выборки и разворачивает списки в плоскую таблицу."""
    return (
        pl.scan_parquet(val_impressions_glob)
        .select(["feed_id", "item_id", "target"])
        .explode(["item_id", "target"])
        .with_columns([
            pl.col("feed_id").cast(pl.Int32),
            pl.col("item_id").cast(pl.Int32),
            pl.col("target").cast(pl.Int8),
        ])
        .collect()
    )


def compute_ndcg(df_targets: pl.DataFrame, df_preds: pl.DataFrame) -> float:
    """[computing ndcg] Считает средний NDCG по всем лентам feed_id по эталонным правилам."""
    df = df_targets.join(df_preds, on=["feed_id", "item_id"], how="left")
    
    # [checking null preds] Проверка на пропущенные предсказания
    if df["score"].null_count() > 0:
        raise ValueError("[error] В предсказаниях есть пропуски для пар (feed_id, item_id) из val.")

    # [sorting] Сортируем: по убыванию score, а при равном score — по возрастанию target (0 перед 1)
    df = df.sort(
        by=["feed_id", "score", "target"],
        descending=[False, True, False]
    )

    # [ranking] Присваиваем позиции i = 1, 2, ... внутри каждой ленты
    df = df.with_columns(
        (pl.int_range(0, pl.len()).over("feed_id") + 1).alias("rank")
    )

    # [computing dcg] Считаем DCG для каждой строки: target / log2(rank + 1)
    df = df.with_columns(
        (pl.col("target") / (pl.col("rank") + 1).log(base=2)).alias("dcg_term")
    )

    # [sum dcg and pos] Агрегируем фактический DCG и число положительных примеров по лентам
    feed_stats = df.group_by("feed_id").agg([
        pl.col("dcg_term").sum().alias("dcg"),
        pl.col("target").sum().alias("pos_count"),
    ])

    # [computing idcg] Считаем IDCG: при идеальном порядке все pos_count единиц стоят на позициях 1..pos_count
    pos_counts = feed_stats["pos_count"].to_numpy()
    dcgs = feed_stats["dcg"].to_numpy()
    
    max_pos = int(pos_counts.max()) if len(pos_counts) > 0 else 0
    if max_pos > 0:
        # [cum sum for idcg] Предвычисляем кумулятивную сумму 1 / log2(i + 1) для быстрого расчёта IDCG
        discounts = 1.0 / np.log2(np.arange(1, max_pos + 1) + 1)
        cum_idcg = np.concatenate([[0.0], np.cumsum(discounts)])
        idcgs = cum_idcg[pos_counts]
    else:
        idcgs = np.zeros_like(dcgs)

    # [1 if no pos] Если положительных примеров нет (pos_count == 0), NDCG = 1.0
    ndcgs = np.where(pos_counts > 0, dcgs / np.maximum(idcgs, 1e-12), 1.0)
    
    return float(np.mean(ndcgs))


# --- [example] Пример использования для подбора весов блендинга ---
if __name__ == "__main__":
    # 1. [loading val targets] Загружаем истинные ответы из val
    val_targets = load_val_targets("competition/val/impressions/part-*.parquet")

    # 2. [loading val preds] Загружаем предсказания моделей на val (должны содержать колонки feed_id, item_id, score)
    cb_val = pl.read_parquet("runs/catboost-01/val_preds.parquet")
    nn_val = pl.read_parquet("runs/neural-01/val_preds.parquet")

    # [computing ndcg] Считаем одиночные скоры для ориентира
    print(f"CatBoost NDCG:    {compute_ndcg(val_targets, cb_val):.5f}")
    print(f"Transformer NDCG: {compute_ndcg(val_targets, nn_val):.5f}")

    # 3. [merging and norming scores] Объединяем и нормализуем оценки внутри каждого feed_id (Z-score)
    merged = cb_val.rename({"score": "s_cb"}).join(
        nn_val.rename({"score": "s_nn"}), on=["feed_id", "item_id"]
    ).with_columns([
        ((pl.col("s_cb") - pl.col("s_cb").mean().over("feed_id")) / 
         (pl.col("s_cb").std().over("feed_id") + 1e-8)).alias("n_cb"),
        ((pl.col("s_nn") - pl.col("s_nn").mean().over("feed_id")) / 
         (pl.col("s_nn").std().over("feed_id") + 1e-8)).alias("n_nn"),
    ])

    # 4. [finding weight] Перебираем веса от 0.0 до 1.0 с шагом 0.05
    best_w, best_score = 0.0, -1.0
    for w in np.linspace(0.0, 1.0, 21):
        blend_df = merged.select([
            "feed_id",
            "item_id",
            (w * pl.col("n_cb") + (1.0 - w) * pl.col("n_nn")).cast(pl.Float32).alias("score")
        ])
        score = compute_ndcg(val_targets, blend_df)
        print(f"Weight CB = {w:.2f} | Blend NDCG = {score:.5f}")
        
        if score > best_score:
            best_score = score
            best_w = w

    print(f"\nЛучший вес CatBoost: {best_w:.2f} (NDCG: {best_score:.5f})")
