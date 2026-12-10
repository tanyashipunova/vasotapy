from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import polars as pl

# [import features.py] Импортируем функцию подготовки данных из Шага 1
from features import build_flat_dataset


def compute_competition_ndcg(df_val: pl.DataFrame, scores: np.ndarray, k: int | None = None) -> float:
    """
    [computing ndcg according to competition rules]
    Точный расчёт среднего NDCG по лентам по правилам соревнования:
    - при равных score отрицательные примеры (target=0) идут ПЕРЕД положительными (target=1);
    - если положительных в ленте нет, NDCG = 1.0;
    - k=None считает полный NDCG, k=10 или k=30 — NDCG@k.
    """
    eval_df = pl.DataFrame({
        "feed_id": df_val["feed_id"],
        "target": df_val["target"],
        "score": scores,
    })

    # [sorting] Сортируем по feed_id, затем по убыванию score, затем по возрастанию target (tie-breaking)
    eval_df = eval_df.sort(
        by=["feed_id", "score", "target"],
        descending=[False, True, False]
    )

    feed_ids = eval_df["feed_id"].to_numpy()
    targets = eval_df["target"].to_numpy()

    # [finding a feed limit] Находим границы каждой ленты
    _, idx_start, counts = np.unique(feed_ids, return_index=True, return_counts=True)

    ndcg_list = []
    for start, count in zip(idx_start, counts):
        t = targets[start : start + count]
        n_pos = int(t.sum())
        if n_pos == 0:
            ndcg_list.append(1.0)
            continue

        limit = count if k is None else min(count, k)
        
        # [discounts] Дисконты 1 / log2(i + 1), где i = 1..limit
        discounts = 1.0 / np.log2(np.arange(2, limit + 2, dtype=np.float64))
        
        dcg = float(np.sum(t[:limit] * discounts))
        
        # [ideal order] Идеальный порядок: все единицы сверху
        ideal_ones = min(n_pos, limit)
        idcg = float(np.sum(discounts[:ideal_ones]))
        
        ndcg_list.append(dcg / idcg)

    return float(np.mean(ndcg_list))


def train_and_evaluate(
    train_path,
    val_path,
    emb_dir: Path,
    output_dir: Path,
    objective: str = "lambdarank",  # "lambdarank" или "binary"
):
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. [preparing flat tables] Готовим плоские таблицы
    df_train = build_flat_dataset(train_path, emb_dir, is_train_or_val=True)
    df_val = build_flat_dataset(val_path, emb_dir, is_train_or_val=True)

    # [defining features] Определяем признаки (исключаем служебные ID, время и таргет)
    drop_cols = {"feed_id", "user_id", "timestamp", "target"} # previous
    drop_cols = {"feed_id", "user_id", "item_id", "timestamp", "target"} # new

    feature_cols = [c for c in df_train.columns if c not in drop_cols]
    cat_cols = ["category_id"]

    print(f"[number] Количество признаков: {len(feature_cols)}")
    print(f"[features] Признаки: {feature_cols}")

    # [split] Переводим в pandas / numpy для LightGBM (с сохранением категориального типа)
    X_train = df_train.select(feature_cols).to_pandas()
    y_train = df_train["target"].to_numpy()

    X_val = df_val.select(feature_cols).to_pandas()
    y_val = df_val["target"].to_numpy()

    for col in cat_cols:
        X_train[col] = X_train[col].astype("category")
        X_val[col] = X_val[col].astype("category")

    # 2. [training on cpu] Обучение модели на CPU
    if objective == "lambdarank":
        # [groups size] Размеры групп (число кандидатов в каждой ленте; данные уже отсортированы по feed_id)
        train_groups = df_train.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()
        val_groups = df_val.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()

        model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            ndcg_eval_at=[10, 30],
            n_estimators=1500,
            learning_rate=0.05,
            num_leaves=63,
            subsample_for_bin=50000,
            subsample_freq=1,
            min_child_samples=50,
            n_jobs=-1,  # [use full cpu] Используем все ядра CPU
            random_state=42,
            cat_smooth=20.0,
            min_data_per_group=50,
            colsample_bytree=0.7,
            subsample=0.8,
        )
        
        print("[training] Обучение LGBMRanker...")
        model.fit(
            X_train,
            y_train,
            group=train_groups,
            eval_set=[(X_val, y_val)],
            eval_group=[val_groups],
            categorical_feature=cat_cols,
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=True),
                lgb.log_evaluation(period=50),
            ],
        )
        val_preds = model.predict(X_val)

    elif objective == "binary":
        model = lgb.LGBMClassifier(
            objective="binary",
            metric="binary_logloss",
            n_estimators=1500,
            learning_rate=0.05,
            num_leaves=63,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=50,
            n_jobs=-1,
            random_state=42,
        )

        print("[training] Обучение LGBMClassifier (binary)...")
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            categorical_feature=cat_cols,
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=True),
                lgb.log_evaluation(period=50),
            ],
        )
        val_preds = model.predict_proba(X_val)[:, 1]
    else:
        raise ValueError("[error] objective должен быть 'lambdarank' или 'binary'")

    # 3. [metrics] Оценка по эталонной метрике соревнования
    print("\n--- [local val results] Результаты на локальной валидации (new_val) ---")
    ndcg_full = compute_competition_ndcg(df_val, val_preds, k=None)
    ndcg_10 = compute_competition_ndcg(df_val, val_preds, k=10)
    ndcg_30 = compute_competition_ndcg(df_val, val_preds, k=30)

    print(f"NDCG (основная): {ndcg_full:.6f}")
    print(f"NDCG@10:         {ndcg_10:.6f}")
    print(f"NDCG@30:         {ndcg_30:.6f}")

    # 4. [top features] Топ-15 самых важных признаков
    importances = sorted(zip(feature_cols, model.feature_importances_), key=lambda x: x[1], reverse=True)
    print("\n--- [top features] Топ-15 важных признаков ---")
    for name, imp in importances[:15]:
        print(f"{name:25s}: {imp}")

    # 5. [saving mpodel] Сохраняем модель и список признаков для Шага 3 (инференс на test)
    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "objective": objective,
    }
    model_path = output_dir / f"lgb_{objective}.joblib"
    joblib.dump(artifact, model_path)
    print(f"\n[model saved] Модель сохранена в: {model_path}")

    # [saving val predictions for blending] Сохраняем предсказания на val (пригодится для блендинга с CatBoost)
    df_val.select(["feed_id", "item_id", "target"]).with_columns(
        pl.Series("score", val_preds.astype(np.float32))
    ).write_parquet(output_dir / f"val_preds_{objective}.parquet")


if __name__ == "__main__":
    # [type actual path to data] Укажите ваши актуальные пути
    NEW_TRAIN_PATH = r"your\path\to\competition\train\impressions\*.parquet"

    NEW_VAL_PATH = r"your\path\to\competition\val\impressions\*.parquet"

    EMB_DIR = Path(r"your\path\to\competition\val\item_embeddings")  # общая таблица эмбеддингов для сплита val

    OUT_DIR = Path(r"your\path\to\runs\lgb")

    # [run] Запускаем сначала lambdarank (затем можно поменять на "binary" и сравнить NDCG)
    train_and_evaluate(NEW_TRAIN_PATH, NEW_VAL_PATH, EMB_DIR, OUT_DIR, objective="lambdarank")
