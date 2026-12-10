import json
from pathlib import Path
import numpy as np
import polars as pl


def load_embeddings(embedding_dir: Path) -> np.ndarray:
    meta = json.loads((embedding_dir / "data.meta").read_text())
    return np.memmap(
        embedding_dir / "data.memmap",
        dtype=meta["dtype"],
        mode="r",
        shape=tuple(meta["shape"]),
        order=meta["order"],
    )


def compute_feed_features(df: pl.DataFrame, embeddings: np.ndarray) -> pl.DataFrame:
    n_feeds = len(df)

    cand_idxs_list = df["item_id__embedding_idx"].to_list()
    hist_idxs_list = df["history__item_id__embedding_idx"].to_list()
    cand_cats_list = df["category_id"].to_list()
    hist_cats_list = df["history__category_id"].to_list()
    hist_events_list = df["history__event_type"].to_list()
    cand_items_list = df["item_id"].to_list()
    hist_items_list = df["history__item_id"].to_list()
    user_embs = np.asarray(df["user_embedding"].to_list(), dtype=np.float32)

    user_norms = np.linalg.norm(user_embs, axis=1, keepdims=True)
    user_norms_safe = np.where(user_norms == 0, 1.0, user_norms)

    dot_user_cand = []
    cos_user_cand = []
    cand_norms_list = []

    cos_hist_mean_cand = []
    cos_hist_last_cand = []
    cos_hist_top3_cand = []
    cos_hist_decay_cand = []
    cos_hist_max_cand = []
    hist_len_valid = []

    cat_in_hist_list = []
    item_in_hist_list = []
    cat_hist_count_list = []
    cat_hist_share_list = []
    cat_last_pos_list = []
    cat_decay_score_list = []

    # [decay weights] Предварительно считаем веса затухания для длины до 256
    decay_weights_full = (0.9 ** np.arange(256, dtype=np.float32))

    for i in range(n_feeds):
        c_idx = np.asarray(cand_idxs_list[i], dtype=np.int64)
        m = len(c_idx)

        # 1. [candidates embeddings] Эмбеддинги кандидатов
        c_vecs = np.zeros((m, 128), dtype=np.float32)
        valid_c = c_idx >= 0
        if np.any(valid_c):
            c_vecs[valid_c] = embeddings[c_idx[valid_c]].astype(np.float32)

        c_norms = np.linalg.norm(c_vecs, axis=1)
        c_norms_safe = np.where(c_norms == 0, 1.0, c_norms)

        u_vec = user_embs[i]
        u_norm = user_norms_safe[i, 0]
        dots = c_vecs @ u_vec
        cos_u = dots / (c_norms_safe * u_norm)

        dot_user_cand.append(dots.astype(np.float32))
        cos_user_cand.append(cos_u.astype(np.float32))
        cand_norms_list.append(c_norms.astype(np.float32))

        # 2. [history embeddings] Эмбеддинги истории
        h_idx = np.asarray(hist_idxs_list[i], dtype=np.int64)
        valid_mask = h_idx >= 0
        valid_h = h_idx[valid_mask]
        hist_len_valid.append(len(valid_h))

        if len(valid_h) > 0:
            h_vecs = embeddings[valid_h].astype(np.float32)

            # [history average] Среднее по всей истории
            h_mean = h_vecs.mean(axis=0)
            h_mean_norm = np.linalg.norm(h_mean)
            cos_hm = (c_vecs @ h_mean) / (c_norms_safe * h_mean_norm) if h_mean_norm > 0 else np.zeros(m, dtype=np.float32)

            # [last event] Самое последнее событие (индекс 0)
            h_last = h_vecs[0]
            h_last_norm = np.linalg.norm(h_last)
            cos_hl = (c_vecs @ h_last) / (c_norms_safe * h_last_norm) if h_last_norm > 0 else np.zeros(m, dtype=np.float32)

            # [top 3 fresh events average] Среднее по топ-3 самым свежим событиям
            h_top3 = h_vecs[:3].mean(axis=0)
            h_top3_norm = np.linalg.norm(h_top3)
            cos_ht3 = (c_vecs @ h_top3) / (c_norms_safe * h_top3_norm) if h_top3_norm > 0 else np.zeros(m, dtype=np.float32)

            # [decay by history] Взвешенное с затуханием по времени (свежие события имеют больший вес)
            w = decay_weights_full[:len(valid_h)]
            h_decay = (h_vecs * w[:, None]).sum(axis=0) / w.sum()
            h_decay_norm = np.linalg.norm(h_decay)
            cos_hd = (c_vecs @ h_decay) / (c_norms_safe * h_decay_norm) if h_decay_norm > 0 else np.zeros(m, dtype=np.float32)

            # [max cosinus similarity in history] Максимальное косинусное сходство среди всех товаров истории
            h_norms = np.linalg.norm(h_vecs, axis=1)
            h_norms_safe = np.where(h_norms == 0, 1.0, h_norms)
            sim_matrix = (c_vecs @ h_vecs.T) / (c_norms_safe[:, None] * h_norms_safe[None, :])
            cos_hmax = sim_matrix.max(axis=1)
        else:
            cos_hm = np.zeros(m, dtype=np.float32)
            cos_hl = np.zeros(m, dtype=np.float32)
            cos_ht3 = np.zeros(m, dtype=np.float32)
            cos_hd = np.zeros(m, dtype=np.float32)
            cos_hmax = np.zeros(m, dtype=np.float32)

        cos_hist_mean_cand.append(cos_hm.astype(np.float32))
        cos_hist_last_cand.append(cos_hl.astype(np.float32))
        cos_hist_top3_cand.append(cos_ht3.astype(np.float32))
        cos_hist_decay_cand.append(cos_hd.astype(np.float32))
        cos_hist_max_cand.append(cos_hmax.astype(np.float32))

        # 3. [category and items intersection with history] Пересечения категорий и товаров с историей
        c_cats = np.asarray(cand_cats_list[i], dtype=np.int16)
        h_cats = np.asarray(hist_cats_list[i], dtype=np.int16)
        c_items = np.asarray(cand_items_list[i], dtype=np.int32)
        h_items = np.asarray(hist_items_list[i], dtype=np.int32)

        h_len = len(h_cats)
        if h_len > 0:
            cat_matches = (c_cats[:, None] == h_cats[None, :])
            cat_counts = cat_matches.sum(axis=1).astype(np.int16)
            cat_in = (cat_counts > 0).astype(np.int8)
            cat_share = (cat_counts / float(h_len)).astype(np.float32)

            first_match = np.argmax(cat_matches, axis=1).astype(np.int16)
            cat_last_pos = np.where(cat_counts > 0, first_match, -1).astype(np.int16)

            # [weighted category in history] Взвешенная частота категории в истории (недавние совпадения весят больше)
            w_cat = decay_weights_full[:h_len]
            cat_decay = (cat_matches @ w_cat).astype(np.float32)
        else:
            cat_counts = np.zeros(m, dtype=np.int16)
            cat_in = np.zeros(m, dtype=np.int8)
            cat_share = np.zeros(m, dtype=np.float32)
            cat_last_pos = np.full(m, -1, dtype=np.int16)
            cat_decay = np.zeros(m, dtype=np.float32)

        if len(h_items) > 0:
            item_in = np.isin(c_items, h_items).astype(np.int8)
        else:
            item_in = np.zeros(m, dtype=np.int8)

        cat_in_hist_list.append(cat_in)
        item_in_hist_list.append(item_in)
        cat_hist_count_list.append(cat_counts)
        cat_hist_share_list.append(cat_share)
        cat_last_pos_list.append(cat_last_pos)
        cat_decay_score_list.append(cat_decay)

    return df.with_columns([
        pl.Series("user_emb_norm", user_norms.flatten().astype(np.float32)),
        pl.Series("hist_valid_emb_len", np.array(hist_len_valid, dtype=np.int16)),
        pl.Series("dot_user_cand", dot_user_cand),
        pl.Series("cos_user_cand", cos_user_cand),
        pl.Series("cand_emb_norm", cand_norms_list),
        pl.Series("cos_hist_mean_cand", cos_hist_mean_cand),
        pl.Series("cos_hist_last_cand", cos_hist_last_cand),
        pl.Series("cos_hist_top3_cand", cos_hist_top3_cand),
        pl.Series("cos_hist_decay_cand", cos_hist_decay_cand),
        pl.Series("cos_hist_max_cand", cos_hist_max_cand),
        pl.Series("cat_in_hist", cat_in_hist_list),
        pl.Series("item_in_hist", item_in_hist_list),
        pl.Series("cat_hist_count", cat_hist_count_list),
        pl.Series("cat_hist_share", cat_hist_share_list),
        pl.Series("cat_last_pos", cat_last_pos_list),
        pl.Series("cat_decay_score", cat_decay_score_list),
    ])


def build_flat_dataset(parquet_source, embedding_dir: Path, is_train_or_val: bool = True) -> pl.DataFrame:
    print(f"[reading data] Чтение данных из {parquet_source}...")
    df = pl.read_parquet(parquet_source)
    embeddings = load_embeddings(embedding_dir)

    print("[computing feed features] Расчет признаков по эмбеддингам и истории...")
    df = compute_feed_features(df, embeddings)

    df = df.with_columns([
        pl.col("item_id").list.len().cast(pl.Int16).alias("feed_size"),
        pl.col("history__item_id").list.len().cast(pl.Int16).alias("hist_len"),
        pl.col("history__category_id").list.n_unique().cast(pl.Int16).alias("hist_unique_cats"),
        pl.col("history__event_type").list.n_unique().cast(pl.Int16).alias("hist_unique_events"),
    ])

    explode_cols = [
        "item_id", "category_id", "f1", "f2", "f3", "f4", "f5",
        "dot_user_cand", "cos_user_cand", "cand_emb_norm",
        "cos_hist_mean_cand", "cos_hist_last_cand", "cos_hist_top3_cand",
        "cos_hist_decay_cand", "cos_hist_max_cand",
        "cat_in_hist", "item_in_hist", "cat_hist_count", "cat_hist_share",
        "cat_last_pos", "cat_decay_score"
    ]
    if is_train_or_val and "target" in df.columns:
        explode_cols.append("target")

    keep_cols = [
        "feed_id", "user_id", "timestamp",
        "feed_size", "hist_len", "hist_unique_cats", "hist_unique_events",
        "user_emb_norm", "hist_valid_emb_len",
    ] + explode_cols

    print("[exploding feeds] Разворачивание лент...")
    flat = df.select(keep_cols).explode(explode_cols)

    print("[ranking features] Расчет относительных признаков внутри ленты...")
    rank_features = [
        "f1", "f2", "f3", "f4", "f5",
        "cand_emb_norm", "cos_user_cand",
        "cos_hist_mean_cand", "cos_hist_last_cand",
        "cos_hist_top3_cand", "cos_hist_decay_cand", "cos_hist_max_cand"
    ]

    rel_exprs = []
    for col in rank_features:
        rel_exprs.append(
            (pl.col(col) - pl.col(col).mean().over("feed_id")).cast(pl.Float32).alias(f"{col}_diff_mean")
        )
        rel_exprs.append(
            pl.col(col).rank(descending=True).over("feed_id").cast(pl.Int16).alias(f"{col}_rank")
        )

    flat = flat.with_columns(rel_exprs)
    flat = flat.sort("feed_id")

    print(f"[done] Готово! Размер таблицы: {flat.shape}")
    return flat

if __name__ == "__main__":
    # [test on a file or folder] Тестовый запуск на одном файле или папке
    # [type actual path to data] Укажите актуальные пути до ваших разбитых папок
    val_emb = r"your\path\to\competition\val\item_embeddings"
    val_emb_dir = Path(val_emb)
    
    # [example] Пример: передаем путь к файлам нового train
    new_train = r"your\path\to\competition\train\impressions\*.parquet"
    df_train = build_flat_dataset(new_train, val_emb_dir, is_train_or_val=True)
    
    print(df_train.head(5))
    