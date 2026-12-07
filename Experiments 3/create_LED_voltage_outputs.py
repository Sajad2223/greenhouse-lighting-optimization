"""
Create daily LED voltage CSV files from Experiment1_Prediction_Peak430
and Experiment1_Peak11 folders.

How to use:
1. Place this script inside your main folder, or set main_folder_path below.
2. Edit start_date and end_date in the CONFIG section.
3. Run the script in VS Code.
4. Output CSV files will be written to the LED_voltage folder.
"""

from pathlib import Path
import pandas as pd

# =============================================================================
# CONFIG SECTION - edit these values as needed
# =============================================================================

# Date range to process. The script creates one CSV per day, inclusive.
start_date = "2026-02-19"
end_date = "2026-04-15"

# Main folder that contains:
#   Experiment1_Prediction_Peak430
#   Experiment1_Peak11
# Default: the folder where this script is located.
main_folder_path = Path(__file__).resolve().parent

# Output folder. Use "LED_voltage" to create it inside main_folder_path.
# You may also use a full path, for example: r"C:\Users\YourName\LED_voltage"
output_folder_path = "LED_voltage"

# Maximum LED PPFD and maximum LED voltage.
MAX_PPFD = 261.29
MAX_LED_VOLTAGE = 10.0

# Prediction and heuristic PPFD values are scaled by this factor first.
# After scaling, their PPFD values are capped at MAX_PPFD.
PREDICTION_HEURISTIC_PPFD_SCALE = 261.29 / 251.29

# Always-on treatment window for each folder date.
ALWAYS_ON_START_TIME = "04:30"  # 4:30 AM
ALWAYS_ON_END_TIME = "20:30"    # 8:30 PM

# Set to False if you want fewer messages while the script runs.
VERBOSE = True

# =============================================================================
# END CONFIG SECTION
# =============================================================================

PREDICTION_FOLDER_NAME = "Experiment1_Prediction_Peak430"
PEAK11_FOLDER_NAME = "Experiment1_Peak11"

OUTPUT_COLUMNS = [
    "timestamp",
    "led_ppfd_prediction",
    "led_voltage_prediction",
    "led_ppfd_heuristic",
    "led_voltage_heuristic",
    "led_ppfd_alpha_other_peak430",
    "led_voltage_alpha_other_peak430",
    "led_ppfd_alpha_other_peak11",
    "led_voltage_alpha_other_peak11",
    "ppfd_sun_real",
    "always_on_ppfd",
    "always_on_led_voltage",
    "always_off_ppfd",
    "always_off_led_voltage",
]

# LED treatment PPFD columns that should never exceed MAX_PPFD.
# ppfd_sun_real is measured sunlight, so it is not capped here.
LED_TREATMENT_PPFD_COLUMNS = [
    "led_ppfd_prediction",
    "led_ppfd_heuristic",
    "led_ppfd_alpha_other_peak430",
    "led_ppfd_alpha_other_peak11",
    "always_on_ppfd",
    "always_off_ppfd",
]

# Voltage columns are recalculated from their matching capped PPFD columns.
VOLTAGE_SOURCE_COLUMNS = {
    "led_voltage_prediction": "led_ppfd_prediction",
    "led_voltage_heuristic": "led_ppfd_heuristic",
    "led_voltage_alpha_other_peak430": "led_ppfd_alpha_other_peak430",
    "led_voltage_alpha_other_peak11": "led_ppfd_alpha_other_peak11",
    "always_on_led_voltage": "always_on_ppfd",
    "always_off_led_voltage": "always_off_ppfd",
}


def log(message: str) -> None:
    """Print a message only when VERBOSE is enabled."""
    if VERBOSE:
        print(message)


def resolve_path(path_value, base_folder: Path) -> Path:
    """Resolve a string or Path. Relative paths are interpreted from base_folder."""
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = base_folder / path
    return path.resolve()


def get_csv_columns(csv_path: Path):
    """Return the column names in a CSV file, or None if the file cannot be read."""
    try:
        return list(pd.read_csv(csv_path, nrows=0).columns)
    except Exception as exc:
        log(f"  Warning: could not read header from {csv_path}: {exc}")
        return None


def find_best_csv(folder: Path, desired_columns, preferred_name_tokens=None, label="input"):
    """
    Find the most likely CSV file in a folder.

    The search is flexible:
    - It does not require an exact file name.
    - It searches recursively inside the folder.
    - It scores files by whether they contain the desired columns.
    - It gives a small bonus for useful words in the file name.
    """
    preferred_name_tokens = preferred_name_tokens or []

    if not folder.exists():
        log(f"  Warning: missing {label} folder: {folder}")
        return None

    csv_files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".csv"]
    if not csv_files:
        log(f"  Warning: no CSV files found for {label}: {folder}")
        return None

    scored_candidates = []
    desired_set = set(desired_columns)

    for csv_path in csv_files:
        columns = get_csv_columns(csv_path)
        if not columns:
            continue

        column_set = set(columns)

        # A timestamp column is required for merging time series safely.
        if "timestamp" not in column_set:
            continue

        matched_columns = len(desired_set.intersection(column_set))
        missing_columns = len(desired_set.difference(column_set))

        name_lower = csv_path.name.lower()
        name_bonus = sum(1 for token in preferred_name_tokens if token.lower() in name_lower)

        # Column matches matter much more than the file name.
        score = matched_columns * 100 - missing_columns * 10 + name_bonus
        scored_candidates.append((score, csv_path, columns))

    if not scored_candidates:
        log(f"  Warning: no usable CSV with a timestamp column found for {label}: {folder}")
        return None

    scored_candidates.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
    best_score, best_path, best_columns = scored_candidates[0]

    missing = [col for col in desired_columns if col not in best_columns]
    if missing:
        log(f"  Warning: selected {best_path.name} for {label}, but it is missing columns: {missing}")
    else:
        log(f"  Using {best_path.name} for {label}")

    return best_path


def read_requested_columns(csv_path: Path, requested_columns, label="input") -> pd.DataFrame:
    """
    Read timestamp plus requested data columns from a CSV.

    Missing data columns are added as blank columns so the script does not crash.
    If timestamp is missing or cannot be parsed, an empty DataFrame is returned.
    """
    columns = get_csv_columns(csv_path)
    if not columns:
        return pd.DataFrame(columns=["timestamp", *requested_columns])

    if "timestamp" not in columns:
        log(f"  Warning: {csv_path.name} for {label} has no timestamp column. Skipping it.")
        return pd.DataFrame(columns=["timestamp", *requested_columns])

    available_requested = [col for col in requested_columns if col in columns]
    use_columns = ["timestamp", *available_requested]

    try:
        df = pd.read_csv(csv_path, usecols=use_columns)
    except Exception as exc:
        log(f"  Warning: could not read {csv_path} for {label}: {exc}")
        return pd.DataFrame(columns=["timestamp", *requested_columns])

    # Add any missing columns as blank values.
    for col in requested_columns:
        if col not in df.columns:
            log(f"  Warning: missing column '{col}' in {csv_path.name}; filling with blank values.")
            df[col] = pd.NA

    # Parse timestamps and drop rows with invalid timestamps.
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_count = int(df["timestamp"].isna().sum())
    if invalid_count:
        log(f"  Warning: dropped {invalid_count} rows with invalid timestamps from {csv_path.name}")
    df = df.dropna(subset=["timestamp"])

    if df.empty:
        return pd.DataFrame(columns=["timestamp", *requested_columns])

    # Convert data columns to numeric where possible.
    for col in requested_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # One value per timestamp keeps the later merge clean.
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")

    return df[["timestamp", *requested_columns]]


def cap_ppfd(ppfd_series: pd.Series) -> pd.Series:
    """Cap LED treatment PPFD values at MAX_PPFD while preserving blanks as NaN."""
    return pd.to_numeric(ppfd_series, errors="coerce").clip(upper=MAX_PPFD)


def ppfd_to_voltage(ppfd_series: pd.Series) -> pd.Series:
    """Convert capped PPFD to LED voltage using led_voltage = PPFD * 10 / 261.29."""
    capped_ppfd = cap_ppfd(ppfd_series)
    return capped_ppfd * MAX_LED_VOLTAGE / MAX_PPFD


def load_daily_prediction_data(day_folder: Path) -> pd.DataFrame:
    """Load led_ppfd_prediction and led_ppfd_heuristic for one day."""
    desired_columns = ["led_ppfd_prediction", "led_ppfd_heuristic"]
    csv_path = find_best_csv(
        day_folder,
        desired_columns=desired_columns,
        preferred_name_tokens=["compare", "sunrise", "prediction", "0430"],
        label="daily prediction data",
    )
    if csv_path is None:
        return pd.DataFrame(columns=[
            "timestamp",
            "led_ppfd_prediction",
            "led_voltage_prediction",
            "led_ppfd_heuristic",
            "led_voltage_heuristic",
        ])

    df = read_requested_columns(csv_path, desired_columns, label="daily prediction data")
    if df.empty:
        return pd.DataFrame(columns=[
            "timestamp",
            "led_ppfd_prediction",
            "led_voltage_prediction",
            "led_ppfd_heuristic",
            "led_voltage_heuristic",
        ])

    # Scale only prediction and heuristic PPFD by 261.29 / 251.29.
    # Then cap their maximum PPFD at 261.29 before computing voltage.
    df["led_ppfd_prediction"] = cap_ppfd(
        df["led_ppfd_prediction"] * PREDICTION_HEURISTIC_PPFD_SCALE
    )
    df["led_ppfd_heuristic"] = cap_ppfd(
        df["led_ppfd_heuristic"] * PREDICTION_HEURISTIC_PPFD_SCALE
    )

    df["led_voltage_prediction"] = ppfd_to_voltage(df["led_ppfd_prediction"])
    df["led_voltage_heuristic"] = ppfd_to_voltage(df["led_ppfd_heuristic"])

    return df[[
        "timestamp",
        "led_ppfd_prediction",
        "led_voltage_prediction",
        "led_ppfd_heuristic",
        "led_voltage_heuristic",
    ]]


def load_peak430_data(peak_folder: Path) -> pd.DataFrame:
    """Load led_ppfd_alpha_other from the Peak 4:30 file for one day."""
    input_col = "led_ppfd_alpha_other"
    csv_path = find_best_csv(
        peak_folder,
        desired_columns=[input_col],
        preferred_name_tokens=["peak", "photo0430", "0430", "alpha"],
        label="peak 4:30 data",
    )
    if csv_path is None:
        return pd.DataFrame(columns=[
            "timestamp",
            "led_ppfd_alpha_other_peak430",
            "led_voltage_alpha_other_peak430",
        ])

    df = read_requested_columns(csv_path, [input_col], label="peak 4:30 data")
    if df.empty:
        return pd.DataFrame(columns=[
            "timestamp",
            "led_ppfd_alpha_other_peak430",
            "led_voltage_alpha_other_peak430",
        ])

    df = df.rename(columns={input_col: "led_ppfd_alpha_other_peak430"})
    df["led_ppfd_alpha_other_peak430"] = cap_ppfd(df["led_ppfd_alpha_other_peak430"])
    df["led_voltage_alpha_other_peak430"] = ppfd_to_voltage(df["led_ppfd_alpha_other_peak430"])

    return df[[
        "timestamp",
        "led_ppfd_alpha_other_peak430",
        "led_voltage_alpha_other_peak430",
    ]]


def load_peak11_data(peak_folder: Path) -> pd.DataFrame:
    """Load led_ppfd_alpha_other and ppfd_sun_real from the Peak 11:00 file for one day."""
    desired_columns = ["led_ppfd_alpha_other", "ppfd_sun_real"]
    csv_path = find_best_csv(
        peak_folder,
        desired_columns=desired_columns,
        preferred_name_tokens=["peak", "photo1100", "1100", "alpha"],
        label="peak 11:00 data",
    )
    if csv_path is None:
        return pd.DataFrame(columns=[
            "timestamp",
            "led_ppfd_alpha_other_peak11",
            "led_voltage_alpha_other_peak11",
            "ppfd_sun_real",
        ])

    df = read_requested_columns(csv_path, desired_columns, label="peak 11:00 data")
    if df.empty:
        return pd.DataFrame(columns=[
            "timestamp",
            "led_ppfd_alpha_other_peak11",
            "led_voltage_alpha_other_peak11",
            "ppfd_sun_real",
        ])

    df = df.rename(columns={"led_ppfd_alpha_other": "led_ppfd_alpha_other_peak11"})
    df["led_ppfd_alpha_other_peak11"] = cap_ppfd(df["led_ppfd_alpha_other_peak11"])
    df["led_voltage_alpha_other_peak11"] = ppfd_to_voltage(df["led_ppfd_alpha_other_peak11"])

    return df[[
        "timestamp",
        "led_ppfd_alpha_other_peak11",
        "led_voltage_alpha_other_peak11",
        "ppfd_sun_real",
    ]]


def merge_dataframes_on_timestamp(dataframes) -> pd.DataFrame:
    """Outer-merge all non-empty DataFrames on timestamp."""
    non_empty = [df for df in dataframes if df is not None and not df.empty]

    if not non_empty:
        return pd.DataFrame(columns=["timestamp"])

    merged = non_empty[0]
    for df in non_empty[1:]:
        merged = merged.merge(df, on="timestamp", how="outer")

    merged = merged.sort_values("timestamp").reset_index(drop=True)
    return merged


def add_always_on_off_columns(df: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Add always-on and always-off treatment columns."""
    # Always-off is zero for every timestamp.
    df["always_off_ppfd"] = 0.0
    df["always_off_led_voltage"] = 0.0

    # Always-on is active only inside the 4:30 AM to 8:30 PM window
    # for the folder date being processed. Timestamps outside this window get zero.
    df["always_on_ppfd"] = 0.0
    df["always_on_led_voltage"] = 0.0

    if df.empty:
        return df

    start_time = pd.to_datetime(ALWAYS_ON_START_TIME).time()
    end_time = pd.to_datetime(ALWAYS_ON_END_TIME).time()

    window_start = pd.Timestamp.combine(day.date(), start_time)
    window_end = pd.Timestamp.combine(day.date(), end_time)

    in_always_on_window = (df["timestamp"] >= window_start) & (df["timestamp"] <= window_end)
    df.loc[in_always_on_window, "always_on_ppfd"] = MAX_PPFD
    df.loc[in_always_on_window, "always_on_led_voltage"] = MAX_LED_VOLTAGE

    return df


def finalize_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure expected output columns exist, cap PPFD treatments, and order columns."""
    for col in OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    # Final safety cap for every LED treatment PPFD column.
    for col in LED_TREATMENT_PPFD_COLUMNS:
        if col in df.columns:
            df[col] = cap_ppfd(df[col])

    # Recalculate voltage columns from capped PPFD values.
    # This also caps all LED treatment voltages at 10 V.
    for voltage_col, ppfd_col in VOLTAGE_SOURCE_COLUMNS.items():
        if ppfd_col in df.columns:
            df[voltage_col] = ppfd_to_voltage(df[ppfd_col])

    df = df[OUTPUT_COLUMNS]

    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")

    return df


def process_one_day(day: pd.Timestamp, main_folder: Path, output_folder: Path) -> Path:
    """Process one day and write one output CSV."""
    day_string = day.strftime("%Y-%m-%d")
    log(f"\nProcessing {day_string}")

    prediction_root = main_folder / PREDICTION_FOLDER_NAME
    peak11_root = main_folder / PEAK11_FOLDER_NAME

    daily_prediction_folder = prediction_root / day_string
    peak430_folder = prediction_root / f"{day_string}_peak"
    peak11_folder = peak11_root / f"{day_string}_peak"

    daily_df = load_daily_prediction_data(daily_prediction_folder)
    peak430_df = load_peak430_data(peak430_folder)
    peak11_df = load_peak11_data(peak11_folder)

    merged = merge_dataframes_on_timestamp([daily_df, peak430_df, peak11_df])
    merged = add_always_on_off_columns(merged, day)
    merged = finalize_output_columns(merged)

    output_path = output_folder / f"{day_string}.csv"
    merged.to_csv(output_path, index=False)

    log(f"  Wrote {output_path} with {len(merged)} rows")
    return output_path


def main() -> None:
    """Run the full date range."""
    main_folder = Path(main_folder_path).expanduser().resolve()
    output_folder = resolve_path(output_folder_path, main_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    if pd.isna(start) or pd.isna(end):
        raise ValueError("start_date and end_date must be valid dates, for example '2026-02-20'.")
    if end < start:
        raise ValueError("end_date must be the same as or later than start_date.")

    log(f"Main folder:   {main_folder}")
    log(f"Output folder: {output_folder}")
    log(f"Date range:    {start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}")

    written_files = []
    for day in pd.date_range(start=start, end=end, freq="D"):
        written_files.append(process_one_day(day, main_folder, output_folder))

    print(f"\nDone. Created {len(written_files)} CSV file(s) in: {output_folder}")


if __name__ == "__main__":
    main()
