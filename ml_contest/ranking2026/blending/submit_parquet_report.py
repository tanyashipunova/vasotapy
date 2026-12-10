import os
import polars as pl

def generate_parquet_report(file_path):
    if not os.path.exists(file_path):
        print(f"[error] Ошибка: файл {file_path} не найден.")
        return
    
    try:
        df = pl.read_parquet(file_path)
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        mem_size_mb = df.estimated_size("mb")
        
        print("=" * 60)
        print("[a file report] ОТЧЕТ ПО ФАЙЛУ PARQUET")
        print("=" * 60)
        
        # 1. [basic info] Основная информация и память
        print(f"[file] Файл: {file_path} ({file_size_mb:.2f} МБ на диске, ~{mem_size_mb:.2f} МБ в RAM)")
        print(f"[rows] Количество строк: {df.height}")
        print(f"[columns] Количество столбцов: {df.width}")
        print(f"[duplicates] Полных дубликатов строк: {df.is_duplicated().sum()}")
        
        print("\n[data types] Типы данных:")
        for col, dtype in df.schema.items():
            print(f"  {col}: {dtype}")
            
        # 2. [data head] Пример данных
        print("\n[first 3 rows] Первые 3 строки данных:")
        print(df.head(3))
        
        # 3. [total unique] Уникальные значения
        print("\n[unique series] Уникальные значения (первые 10 в каждом столбце):")
        for col in df.columns:
            unique_series = df[col].unique()
            total_unique = len(unique_series)
            unique_vals = unique_series.head(10).to_list()
            
            if total_unique > 10:
                print(f"  {col}: {unique_vals}... ([total unique] всего {total_unique} уникальных)")
            else:
                print(f"  {col}: {unique_vals} ([total unique] всего {total_unique})")
        
        # 4. [numeric columns stat] Статистика числовых столбцов
        numeric_cols = [col for col, dtype in df.schema.items() if dtype.is_numeric()]
        if numeric_cols:
            print("\n[numeric columns stat] Статистика числовых столбцов:")
            print(df.select(numeric_cols).describe())
        
        # 5. [category columns stat] Категориальные и строковые столбцы
        cat_cols = [col for col, dtype in df.schema.items() if dtype in (pl.Categorical, pl.String)]
        if cat_cols:
            print(f"\n[category columns stat] Строковые и категориальные столбцы: {cat_cols}")
        
        # 6. [null counts] Детальные пропущенные значения
        null_counts = df.null_count()
        total_nulls = null_counts.sum_horizontal().item()
        print(f"\nВсего пропущенных значений (null): {total_nulls}")
        if total_nulls > 0:
            for col in df.columns:
                n_null = null_counts[col].item()
                if n_null > 0:
                    pct = (n_null / df.height) * 100
                    print(f"  {col}: {n_null} ({pct:.1f}%)")
                    
        # 7. [checking NaN] Проверка на NaN во float-столбцах (в Polars NaN != null)
        float_cols = [col for col, dtype in df.schema.items() if dtype.is_float()]
        if float_cols:
            nan_counts = {col: df[col].is_nan().sum() for col in float_cols if df[col].is_nan().sum() > 0}
            if nan_counts:
                print(f"\nЗначения NaN (не путать с null): {nan_counts}")
                
        print("=" * 60)
        
    except Exception as e:
        print(f"[error] Ошибка при обработке файла: {str(e)}")

if __name__ == "__main__":
    # give a name to your submit
    file_path = "submission_test_blend_v03.parquet"
    generate_parquet_report(file_path)
