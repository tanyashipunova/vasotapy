from pathlib import Path
import joblib
import numpy as np
import polars as pl

from features import build_flat_dataset


def make_submission(
    test_impressions_path: str,
    test_emb_dir: Path,
    sample_sub_path: Path,
    model_path: Path,
    output_sub_path: Path,
):
    print("1. [loading model] Загрузка сохранённой модели...")
    artifact = joblib.load(model_path)
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]
    cat_cols = artifact["cat_cols"]
    objective = artifact["objective"]

    print("2. [preparing features for test] Подготовка признаков для test...")
    df_test = build_flat_dataset(test_impressions_path, test_emb_dir, is_train_or_val=False)

    X_test = df_test.select(feature_cols).to_pandas()
    for col in cat_cols:
        X_test[col] = X_test[col].astype("category")

    print("3. [predcting] Предсказание оценок (score)...")
    if objective == "lambdarank":
        scores = model.predict(X_test)
    elif objective == "binary":
        scores = model.predict_proba(X_test)[:, 1]
    else:
        raise ValueError(f"[error] Неизвестный objective: {objective}")

    # [making table with predictions] Собираем таблицу предсказаний
    preds_df = df_test.select(["feed_id", "item_id"]).with_columns(
        pl.Series("score", scores.astype(np.float32))
    )

    # [average score to avoid duplicates in raw data] На случай дубликатов (feed_id, item_id) в сырых данных усредняем score
    preds_df = preds_df.group_by(["feed_id", "item_id"]).agg(
        pl.col("score").mean().cast(pl.Float32)
    )

    print("4. [checking by submission rules] Сверка с sample_submission.parquet...")
    sample_sub = pl.read_parquet(sample_sub_path).select(["feed_id", "item_id"])

    sub = sample_sub.join(preds_df, on=["feed_id", "item_id"], how="left")

    # [checking integrity] Проверки целостности
    assert len(sub) == len(sample_sub), f"[length error] Ошибка длины: {len(sub)} != {len(sample_sub)}"
    
    null_count = sub["score"].null_count()
    if null_count > 0:
        print(f"[filling nulls] Внимание: найдено {null_count} пропусков, заполняем нулями.")
        sub = sub.with_columns(pl.col("score").fill_null(0.0).cast(pl.Float32))

    # Защита от NaN и inf
    sub = sub.with_columns(
        pl.when(pl.col("score").is_nan() | pl.col("score").is_infinite())
        .then(0.0)
        .otherwise(pl.col("score"))
        .cast(pl.Float32)
        .alias("score")
    )

    output_sub_path.parent.mkdir(parents=True, exist_ok=True)
    sub.write_parquet(output_sub_path)
    print(f"[submit is ready] Готово! Сабмит сохранён в: {output_sub_path}")
    print(sub.head(5))


if __name__ == "__main__":
    # [type actual path to data] Укажите ваши актуальные пути
    TEST_PATH = r"your\path\to\competition\test\impressions\*.parquet"

    TEST_EMB_DIR = Path(r"your\path\to\competition\test\item_embeddings")

    SAMPLE_SUB = Path(r"your\path\to\competition\sample_submission.parquet")

    MODEL_PATH = Path(r"your\path\to\runs\lgb\lgb_lambdarank.joblib")

    OUT_SUB = Path(r"your\path\to\runs\lgb\submission_lgb.parquet")

    make_submission(TEST_PATH, TEST_EMB_DIR, SAMPLE_SUB, MODEL_PATH, OUT_SUB)
