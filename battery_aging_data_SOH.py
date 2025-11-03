import polars as pl
import pandas as pd
import gzip
import glob
import os
from collections import defaultdict
import datetime
import re
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
import matplotlib.pyplot as plt
import multiprocessing
from pathlib import Path
from typing import Union, Dict, List


max_workers = multiprocessing.cpu_count()


# configure if you have known “bad state” tokens that sometimes leak into numeric columns
KNOWN_BAD_STATES = {"CHARGE", "ERROR", "INIT", "DISCHARGE", "STANDBY", "ERR_XMS_INVALID_TRANSITION_ATTEMPT"}

_NUMERIC_LIKE_REGEX = r"^-?\d+(?:[.,]\d+)?$"  # 123  -12  3,14  3.14

TIMESTAMP_COLS = {"timestamp", "timestamp_15m"}
def _coerce_to_float_expr(expr: pl.Expr) -> pl.Expr:
    """Coerce Utf8/numeric expr to Float64; bad tokens -> null, decimal comma -> dot."""
    return (
        pl.when(expr.cast(pl.Utf8, strict=False).is_in(list(KNOWN_BAD_STATES)))
         .then(None)
         .otherwise(
             pl.when(expr.cast(pl.Utf8, strict=False).str.strip_chars().str.contains(_NUMERIC_LIKE_REGEX, literal=False))
               .then(expr.cast(pl.Utf8, strict=False).str.strip_chars().str.replace_all(",", ".").cast(pl.Float64, strict=False))
               .otherwise(expr.cast(pl.Float64, strict=False))  # if wasn’t Utf8 to begin with, this is a safe coerce
         )
    )

def _coerce_to_int_expr(expr: pl.Expr) -> pl.Expr:
    """Coerce expr to Int64; if floats or strings are present, non-integers become null."""
    expr_utf8 = expr.cast(pl.Utf8, strict=False)
    bad = expr_utf8.is_in(list(KNOWN_BAD_STATES))
    cleaned = expr_utf8.str.strip_chars().str.replace_all(",", ".")
    numeric_like = expr_utf8.str.strip_chars().str.contains(_NUMERIC_LIKE_REGEX, literal=False)

    # Try parsing from string when it looks numeric; otherwise fall back to numeric cast.
    from_string = (
        pl.when(numeric_like)
        .then(cleaned.cast(pl.Float64, strict=False).cast(pl.Int64, strict=False))
        .otherwise(None)
    )

    return (
        pl.when(bad).then(None)
        .otherwise(
            pl.coalesce([
                from_string,  # prefer cleaned-from-string parse
                expr.cast(pl.Int64, strict=False)  # else try direct numeric coerce
            ])
        )
    )

def _coerce_to_utf8_expr(expr: pl.Expr) -> pl.Expr:
    return expr.cast(pl.Utf8, strict=False)

def _coerce_to_datetime_expr(expr: pl.Expr) -> pl.Expr:
    # If already datetime, keep it
    already_dt = expr.cast(pl.Datetime("ns"), strict=True)

    # Try parsing from your two known string formats
    s = expr.cast(pl.Utf8, strict=False).str.strip_chars()
    parsed1 = s.str.strptime(pl.Datetime, "%Y-%m-%d_%H-%M-%S", strict=False)
    parsed2 = s.str.strptime(pl.Datetime, "%Y.%m.%d %H:%M:%S", strict=False)

    return pl.coalesce([
        already_dt,  # only works if it's already a Datetime
        parsed1,
        parsed2,
    ])


def enforce_schema(df: pl.DataFrame, target_schema: dict[str, pl.DataType]) -> pl.DataFrame:
    """Return df with columns coerced to the dtypes of target_schema. Adds missing columns as nulls."""
    updates: list[pl.Expr] = []

    for col, exp_dtype in target_schema.items():
        if col in df.columns:
            col_expr = pl.col(col)
            if exp_dtype == pl.Float64:
                updates.append(_coerce_to_float_expr(col_expr).alias(col))
            elif exp_dtype == pl.Int64:
                updates.append(_coerce_to_int_expr(col_expr).alias(col))
            elif str(exp_dtype).startswith("Datetime"):
                updates.append(_coerce_to_datetime_expr(col_expr).alias(col))
            elif exp_dtype == pl.Utf8:
                updates.append(_coerce_to_utf8_expr(col_expr).alias(col))
            else:
                # default: try a safe cast
                updates.append(col_expr.cast(exp_dtype, strict=False).alias(col))
        else:
            # column missing → add nulls with the right dtype
            updates.append(pl.lit(None, dtype=exp_dtype).alias(col))

    # Apply updates and return only the target columns in a stable order
    out = df.with_columns(updates)[list(target_schema.keys())]
    return out


# Clean numeric columns, setting invalid strings to None and casting properly
def clean_non_numeric_values(df: pl.DataFrame) -> pl.DataFrame:
    try:
        updates: List[pl.Expr] = []

        for col, dtype in df.schema.items():
            if col in TIMESTAMP_COLS:
                continue
            # 1) If column is already Float64 or Int64, just coerce with strict=False.
            if dtype == pl.Float64:
                updates.append(
                    pl.col(col)
                    .cast(pl.Float64, strict=False)  # non-convertible -> null
                    .alias(col)
                )
            elif dtype == pl.Int64:
                # If any non-integers are present, Int64 strict cast will null them out.
                # If you prefer to keep fractional numbers, cast to Float64 instead.
                updates.append(
                    pl.col(col)
                    .cast(pl.Int64, strict=False)
                    .alias(col)
                )

            # 2) If column is Utf8, try converting values that look numeric.
            elif dtype == pl.Utf8:
                # Normalize (strip, decimal commas -> dots) and try float-cast.
                # Only apply the conversion where the strings *look* numeric.
                numeric_like = pl.col(col).str.strip_chars().str.contains(r"^-?\d+(?:[.,]\d+)?$")
                normalized = (
                    pl.col(col)
                    .str.strip_chars()
                    .str.replace_all(",", ".")
                )

                updates.append(
                    pl.when(numeric_like)
                    .then(normalized.cast(pl.Float64, strict=False))  # -> Float64 with nulls for bad cells
                    .otherwise(pl.col(col))                           # keep non-numeric strings as-is
                    .alias(col)
                )

            # 3) Other dtypes (Datetime, Boolean, etc.) left untouched.

        if updates:
            df = df.with_columns(updates)

        return df

    except Exception as e:
        print(f"Error in clean_non_numeric_values: {e}")
        return df


def process_batch(file_batch, target_schema):
    dfs = []
    for file in file_batch:
        try:
            print(f"Reading {file}")
            if file.suffix == ".parquet":
                df = pl.read_parquet(file)
                print(f"✅ Read Parquet: {file}")
            else:
                # Decode compressed CSV
                decoded_content = None
                for encoding in ['utf-8', 'latin-1', 'windows-1252']:
                    try:
                        with gzip.open(file, 'rt', encoding=encoding) as f:
                            decoded_content = f.read()
                        print(f"✅ Decoded {file} with encoding: {encoding}")
                        break
                    except UnicodeDecodeError:
                        print(f"⚠️ Failed decoding {file} with encoding: {encoding}, trying next...")
                else:
                    print(f"❌ Failed to decode {file} with any known encoding.")
                    return None

                if decoded_content is not None:
                    decoded_content = decoded_content.replace('\r\n', '\n')
                    decoded_content = re.sub(r'(?<=\d),(?=\d)', '.', decoded_content)

                if not decoded_content.strip():
                    print(f"⚠️ Skipping {file}: file content is empty after decompression and decoding.")
                    return None

                file_like = io.StringIO(decoded_content)
                df = pl.read_csv(
                    file_like,
                    separator=';',
                    skip_rows=6,
                    has_header=True,
                    infer_schema_length=1000,
                    ignore_errors=True,
                )

            # Clean column names
            df = df.rename({col: col.lstrip('#').strip().replace(',', '') for col in df.columns})

            # Clean numeric columns once here
            df = clean_non_numeric_values(df)

            # Cast specific columns if they exist
            cols_to_cast = [
                "batteryStackProcImage.availableDischargeCurrent_A",
                "batteryStackProcImage-2.availableDischargeCurrent_A",
                "batteryStackProcImage-2.batteryModules.mod1.pack1.temperature0_C",
                "batteryStackProcImage-2.batteryModules.mod1.pack1.temperature1_C",
                "batteryStackProcImage-2.batteryModules.mod1.pack2.temperature0_C",
                "batteryStackProcImage-2.batteryModules.mod1.pack2.temperature1_C",
                "batteryStackProcImage-2.batteryModules.mod2.pack1.temperature0_C",
                "batteryStackProcImage-2.batteryModules.mod2.pack1.temperature1_C",
                "batteryStackProcImage-2.batteryModules.mod2.pack2.temperature0_C",
                "batteryStackProcImage-2.batteryModules.mod2.pack2.temperature1_C",
                "batteryStackProcImage-2.batteryModules.mod3.pack1.temperature0_C",
                "batteryStackProcImage-2.batteryModules.mod3.pack1.temperature1_C",
                "batteryStackProcImage-2.batteryModules.mod3.pack2.temperature0_C",
                "batteryStackProcImage-2.batteryModules.mod3.pack2.temperature1_C"
            ]
            df = df.with_columns([
                pl.col(col).cast(pl.Float64).alias(col)
                for col in cols_to_cast if col in df.columns and df.schema[col] != pl.Utf8
            ])

            # Replace known bad states with None in non-string columns
            known_bad_states = {"CHARGE", "ERROR", "INIT", "DISCHARGE", "STANDBY", "ERR_XMS_INVALID_TRANSITION_ATTEMPT"}
            df = df.with_columns([
                pl.when(pl.col(col).cast(pl.Utf8, strict=False).is_in(known_bad_states))
                .then(None)
                .otherwise(pl.col(col))
                .cast(pl.Float64, strict=False)
                .alias(col)
                for col in df.columns if df.schema[col] != pl.Utf8 and col not in TIMESTAMP_COLS
            ])

            # enforce against a pre-learned schema
            df = enforce_schema(df, target_schema)

            dfs.append(df)

        except Exception as e:
            print(f"❌ Error in process_batch for {file}: {e}")
            print(f"❌ Dropping entire batch due to error in file {file}")
            return None  # Drop whole batch if any file fails

    return pl.concat(dfs) if dfs else None


def split_batches(files, batch_size):
    return [files[i:i + batch_size] for i in range(0, len(files), batch_size)]

def learn_target_schema(clean_file: Union[str, Path]) -> Dict[str, pl.DataType]:
    """
    Reads one known-clean file (Parquet or CSV) and returns its column→dtype mapping.
    Used to enforce consistent schema on all later files.
    """
    clean_file = Path(clean_file)

    if clean_file.suffix == ".parquet":
        df = pl.read_parquet(clean_file)
    elif clean_file.suffix in (".csv", ".gz"):
        df = pl.read_csv(clean_file, infer_schema_length=5000)
    else:
        raise ValueError(f"Unsupported file type for schema learning: {clean_file.suffix}")

    return dict(df.schema)

def read_and_clean_parallel(files, batch_size=6, target_schema = None):
    file_batches = split_batches(files, batch_size)
    dfs = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_batch, batch, target_schema) for batch in file_batches]
        for future in as_completed(futures):
            result = future.result()
            if result is not None and not result.is_empty():
                dfs.append(result)
            else:
                print(f"⚠️ Batch skipped due to errors in one or more files.")
    if dfs:
        return pl.concat(dfs)
    else:
        print("⚠️ No batches successfully processed.")
        return None


def extract_date_from_filename(filepath):
    basename = os.path.basename(filepath)
    # Adjust this to your filename format!
    # Example: "data_2024-12-31.csv.gz" -> extract "2024-12-31"
    parts = basename.split('_')
    if len(parts) > 1:
        date_str = parts[1].split('.')[0]
        try:
            return datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            pass
    return None


def convert_csv_to_parquet(csv_file, parquet_folder):
    try:
        base_name = Path(csv_file).name.replace('.csv.gz', '.parquet')
        parquet_path = Path(parquet_folder) / base_name

        if os.path.exists(parquet_path):
            print(f"Parquet already exists: {parquet_path}")
            return parquet_path

        with gzip.open(csv_file, 'rt', encoding='utf-8') as f:
            content = f.read()

        if not content.strip():
            print(f"⚠️ File is empty: {csv_file}. Deleting it.")
            os.remove(csv_file)
            return None

        # Wrap content in StringIO for Polars to read
        csv_buffer = io.StringIO(content)
        df = pl.read_csv(csv_buffer, separator=';', skip_rows=6, infer_schema_length=20000, ignore_errors=True)

        if df.height == 0:
            print(f"⚠️ No data rows found after reading: {csv_file}. Deleting it.")
            os.remove(csv_file)
            return None

        df = df.rename({col: col.lstrip('#').strip().replace(',', '') for col in df.columns})

        if 'timestamp' not in df.columns:
            print('⚠️ No "timestamp" column found in the file, skipping it.')
            return None

        # Standardize the 'timestamp' column to the default Polars timestamp format (nanoseconds)
        df = df.with_columns([
            pl.when(pl.col("timestamp").str.strip_chars().str.len_chars() > 0)  # Strip and check for non-empty values
            .then(
                pl.coalesce([
                    pl.col("timestamp").str.strptime(pl.Datetime(), "%Y-%m-%d_%H-%M-%S", strict=False),
                    pl.col("timestamp").str.strptime(pl.Datetime(), "%Y.%m.%d %H:%M:%S", strict=False),
                ])
                  )
            .otherwise(None)  # Set invalid entries as None
            .alias("timestamp")
        ])

        # Check if the 'timestamp' column was successfully parsed
        if df.schema['timestamp'] != pl.Datetime():
            print("❌ Failed to standardize 'timestamp' column correctly.")
            # Remove the file if there is an issue with the timestamp column
            try:
                print(f"⚠️ Deleting problematic file due to 'timestamp' issues: {csv_file}")
                os.remove(csv_file)
            except Exception as delete_error:
                print(f"❌ Failed to delete problematic file: {delete_error}")
            return None

        # Optionally, clean non-numeric values (if needed)
        df = clean_non_numeric_values(df)

        # Ensure the output folder exists before writing
        os.makedirs(parquet_folder, exist_ok=True)

        # Write the dataframe to Parquet
        df.write_parquet(parquet_path)
        print(f"✅ Converted CSV to Parquet: {parquet_path}")
        return parquet_path

    except Exception as e:
        print(f"❌ Failed to convert {csv_file} to Parquet: {e}")
        return None


def process_files_for_date(date, files, parquet_folder, target_schema):
    print(f"📅 Processing date: {date} with {len(files)} files")
    parquet_files = []

    for file in files:
        if file.endswith(".csv.gz"):
            parquet_path = convert_csv_to_parquet(file, parquet_folder)
            if parquet_path:
                parquet_files.append(parquet_path)
        elif file.endswith(".parquet"):
            parquet_files.append(file)

    if not parquet_files:
        print(f"⚠️ No parquet files found or created for date {date}")
        return None

    df = read_and_clean_parallel(parquet_files, batch_size=6, target_schema = target_schema)
    if df is None or df.is_empty():
        print(f"⚠️ No valid data for date {date}")
        return None

    selected_columns = [
        "timestamp",
        "batteryStackProcImage.bmsTemperatureMax_C",
        "batteryStackProcImage.cellVoltageMax_V",
        "batteryStackProcImage.endOfChargeVoltage_V",
        "batteryStackProcImage.endOfDischargeVoltage_V",
        "batteryStackProcImage.soc_pct",
        "batteryStackProcImage.soh_pct",
        "procImg.energyCapacity_Wh",
        "procImg.maxChargePower_W",
        "procImg.maxDischargePower_W"
    ]

    existing_cols = [col for col in selected_columns if col in df.columns]
    df = df.select(existing_cols)

    df_lazy = df.lazy()

    df_resampled = df_lazy.with_columns(
        pl.col("timestamp").dt.truncate("15m").alias("timestamp_15m")
    ).group_by("timestamp_15m")\
     .agg(pl.all().first()
          )
    return [df_resampled]


use_file = r"C:\Users\nar14830\My_Programs\Battery_test_SOH\Aging_date_Fieldtest"
parquet_folder = r"C:\Users\nar14830\My_Programs\Battery_test_SOH\Parquet_files"
csv_files = glob.glob(os.path.join(use_file, '*.csv.gz'))


def main():
    os.makedirs(parquet_folder, exist_ok=True)
    # learn once, outside your loops — point this to your known-good file
    TARGET_SCHEMA = learn_target_schema(
        r"C:\Users\nar14830\My_Programs\Battery_test_SOH\Parquet_files\hvbDatalog_2024-07-15_05-03-05.parquet")
    # Group files by date
    files_by_date = defaultdict(list)
    for file in csv_files:
        date = extract_date_from_filename(file)
        if date:
            files_by_date[date].append(file)

    all_resampled_dfs = []

    with ThreadPoolExecutor(max_workers=max_workers) as date_executor:
        future_to_date = {date_executor.submit(process_files_for_date, date, files, parquet_folder, TARGET_SCHEMA): date
                          for date, files in files_by_date.items()}
        for future in as_completed(future_to_date):
            date = future_to_date[future]
            try:
                resampled_dfs = future.result()
                if resampled_dfs:
                    all_resampled_dfs.extend(resampled_dfs)
            except Exception as e:
                print(f"Error processing files for date {date}: {e}")

    if not all_resampled_dfs:
        print("No data processed successfully.")
        return

    df_all_resampled = pl.concat(all_resampled_dfs).collect()
    df_all_resampled = df_all_resampled.sort("timestamp_15m")

    df_all_resampled_pd = df_all_resampled.to_pandas()
    df_all_resampled_pd["timestamp"] = pd.to_datetime(df_all_resampled_pd["timestamp_15m"])

    # Rename the columns to be added in the csv
    df_all_resampled_pd.rename(columns = {
        'batteryStackProcImage.bmsTemperatureMax_C' : 'TemperatureMax_C',
        'batteryStackProcImage.cellVoltageMax_V' : 'cellVoltageMax_V',
        'batteryStackProcImage.endOfChargeVoltage_V' : 'endOfChargeVoltage_V',
        'batteryStackProcImage.endOfDischargeVoltage_V' : 'endOfDischargeVoltage_V',
        'batteryStackProcImage.soc_pct' : 'SoC_battery',
        'batteryStackProcImage.soh_pct' : 'SoH_battery',
        'procImg.energyCapacity_Wh' : 'EnergyCapacity_Wh',
        'procImg.maxChargePower_W' : 'MaxChargePower_W',
        'procImg.maxDischargePower_W' : 'MayDischargePower_W'
    }, inplace= True)

    # Remove the unnecessary timestamp colummn
    df_all_resampled_pd.drop(columns=['timestamp'], inplace=True)

    if 'Unnamed: 0' in df_all_resampled_pd.columns:
        df_all_resampled_pd.drop(columns=['Unnamed: 0'], inplace=True)


    # Choose your save path
    output_csv_path = r"C:\Users\nar14830\My_Programs\Battery_test_SOH\resampled_data.csv"

    # Safely overwrite if file exists
    if os.path.exists(output_csv_path):
        os.remove(output_csv_path)

    # Save as CSV
    df_all_resampled_pd.to_csv(output_csv_path, index=False, encoding="utf-8")

    print(f"✅ Resampled data saved as CSV successfully at: {output_csv_path}")

    if os.path.exists('resampled_data.csv'):
        os.remove('resampled_data.csv')  # Be careful: deletes existing file

    df_all_resampled_pd.to_csv('resampled_data.csv', index=True)

    print("Saved resampled_data.csv")

    plt.figure(figsize=(12, 6))
    plt.plot(df_all_resampled_pd["timestamp_15m"], df_all_resampled_pd.get("SoH_battery", []),
             label="SOH")


    plt.xlabel("Timestamp")
    plt.ylabel("SOH Values")
    plt.legend()
    plt.title(f"SOH over Time for {os.path.basename(use_file)}")
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.savefig('resampled_plot.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


if __name__ == '__main__':
    main()
