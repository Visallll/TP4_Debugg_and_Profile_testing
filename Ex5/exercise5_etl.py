import os
import io
import time
import timeit
import numpy as np
import pandas as pd
import cProfile, pstats, tempfile

OUTPUT_DIR = "./output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BUGGY_CSV = os.path.join(OUTPUT_DIR, "buggy_dataset.csv")
ORIG_AGG_OUT = os.path.join(OUTPUT_DIR, "original_agg.csv")
CLEAN_OUT = os.path.join(OUTPUT_DIR, "final_clean_dataset.csv")
OPT_AGG_OUT = os.path.join(OUTPUT_DIR, "optimized_agg.csv")
PROFILE_OUT = os.path.join(OUTPUT_DIR, "optimized_etl_profile.txt")

# -----------------------------
# 1) Create synthetic buggy dataset
# -----------------------------
def create_buggy_dataset(path, n=20000, seed=0):
    np.random.seed(seed)
    df = pd.DataFrame({
        # Key columns, some with wrong names, wrong types, or whitespace
        " user_id ": np.random.randint(1000, 2000, size=n),  # column name has spaces
        "order_id": np.arange(1, n+1).astype(str),  # as strings (should be int)
        "amt": np.round(np.random.randn(n) * 100 + 500, 2),  # 'amt' instead of 'amount'
        "category": np.random.choice(["A", "B", "C", None], size=n, p=[0.45,0.45,0.08,0.02]),
        "date": pd.to_datetime("2023-01-01") + pd.to_timedelta(np.random.randint(0, 365, size=n), unit='d')
    })

    # Inject a few intentional issues
    mask_nan = np.random.rand(n) < 0.01
    df.loc[mask_nan, "amt"] = np.nan
    df.loc[np.random.rand(n) < 0.005, " user_id "] = None

    # Add messy string entries in amt
    idx_str = np.random.choice(n, size=50, replace=False)
    df.loc[idx_str, "amt"] = df.loc[idx_str, "amt"].astype(str) + " USD"

    # Duplicate rows
    dups = df.sample(100, random_state=1)
    df = pd.concat([df, dups], ignore_index=True)

    # Extra noisy columns
    df["notes"] = np.where(np.random.rand(len(df)) < 0.02, "special", "")
    df["cat"] = df["category"]  # duplicate column to confuse groupby logic sometimes

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(path, index=False)
    return path

# -----------------------------
# 2) ORIGINAL (buggy & slow) ETL
# -----------------------------
def etl_original(path, out_path=ORIG_AGG_OUT):
    """
    Purposefully flawed ETL to simulate common bugs and slowness:
     - wrong column renames
     - per-row Python loops for cleaning/aggregation
     - wrong column drops and integer division bug
    """
    df = pd.read_csv(path)

    # naive rename (no-op)
    try:
        df.rename(columns={"amount": "amount"}, inplace=True)
    except Exception as e:
        print("Rename failed:", e)

    # 1) Fill missing user_id using slow loops (inefficient)
    for i in range(len(df)):
        if pd.isna(df.loc[i, " user_id "]):
            j = i - 1
            while j >= 0 and pd.isna(df.loc[j, " user_id "]):
                j -= 1
            if j >= 0:
                df.loc[i, " user_id "] = df.loc[j, " user_id "]
            else:
                df.loc[i, " user_id "] = 9999

    # 2) Coerce amount but using wrong column name first; fallback uses slow loop/string cleaning
    if "amount" not in df.columns:
        if "amt" in df.columns:
            df["amount"] = np.nan
            for i in range(len(df)):
                val = df.loc[i, "amt"]
                try:
                    if isinstance(val, str):
                        cleaned = ''.join(ch for ch in val if (ch.isdigit() or ch in ".-"))
                        df.loc[i, "amount"] = float(cleaned) if cleaned != "" else np.nan
                    else:
                        df.loc[i, "amount"] = float(val)
                except Exception:
                    df.loc[i, "amount"] = np.nan
        else:
            raise KeyError("No amount or amt column found")

    # 3) Bug: drop the real 'category' column (accidental)
    try:
        df.drop(columns=["category"], inplace=True)
    except Exception as e:
        print("Drop failed:", e)

    # 4) Aggregation using per-row iteration into dict (inefficient + logical bug)
    grouped = {}
    for _, row in df.iterrows():
        key = row.get("cat", "UNKNOWN")
        val = row.get("amount", np.nan)
        if pd.isna(val):
            continue
        if key not in grouped:
            grouped[key] = {"sum": 0.0, "count": 0}
        grouped[key]["sum"] += val
        grouped[key]["count"] += 1

    agg_rows = []
    for k, v in grouped.items():
        # BUG: integer floor division used by mistake
        avg = v["sum"] // v["count"] if v["count"] > 0 else np.nan
        agg_rows.append({"category": k, "avg_amount": avg, "total": v["sum"], "count": v["count"]})

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(out_path, index=False)
    return {"cleaned": df, "aggregated": agg_df, "out_path": out_path}

# -----------------------------
# 3) DEBUGGED & OPTIMIZED ETL
# -----------------------------
def etl_optimized(path, clean_out=CLEAN_OUT, agg_out=OPT_AGG_OUT):
    """
    Fixes:
     - column name canonicalization
     - dtype coercion via vectorized pandas ops
     - vectorized cleaning (regex), fillna via ffill/bfill or mean
     - correct aggregation with groupby().agg()
     - deduplication and tidy output files
    """
    df = pd.read_csv(path)

    # 1) Normalize column names (strip whitespace)
    df.columns = [c.strip() for c in df.columns]

    # 2) Canonicalize keys / rename inconsistent columns
    rename_map = {}
    if "amt" in df.columns:
        rename_map["amt"] = "amount"
    if "cat" in df.columns and "category" not in df.columns:
        rename_map["cat"] = "category"
    df.rename(columns=rename_map, inplace=True)

    # 3) Ensure expected columns exist (create with NaNs if missing)
    expected = ["user_id", "order_id", "amount", "category", "date"]
    for col in expected:
        if col not in df.columns:
            df[col] = np.nan

    # 4) Efficient dtype conversions
    # order_id -> numeric integer (coerce errors)
    df["order_id"] = pd.to_numeric(df["order_id"], errors="coerce").astype("Int64")
    # user_id -> numeric
    df["user_id"] = pd.to_numeric(df["user_id"], errors="coerce").astype("Int64")

    # amount: remove non-numeric characters vectorized and coerce
    df["amount"] = df["amount"].astype(str).str.replace(r"[^0-9\.\-]", "", regex=True)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").astype(float)

    # date: parse safely
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # category: clean strings and standardize missing
    df["category"] = df["category"].astype(str).str.strip()
    df.loc[df["category"].isin(["nan", "None", "NoneType", ""]), "category"] = np.nan

    # 5) Fill missing user_id vectorized (ffill then bfill, then default)
    df["user_id"] = df["user_id"].fillna(method="ffill").fillna(method="bfill").fillna(9999).astype(int)

    # 6) Fill missing amount with column mean (vectorized)
    mean_amount = df["amount"].mean(skipna=True)
    df["amount"] = df["amount"].fillna(mean_amount)

    # 7) Remove duplicate orders (keep first)
    if "order_id" in df.columns:
        df = df.drop_duplicates(subset=["order_id"], keep="first")
    else:
        df = df.drop_duplicates()

    # 8) Replace missing category with 'UNKNOWN' before aggregation
    df["category"] = df["category"].fillna("UNKNOWN")

    # 9) Correct aggregation using groupby + vectorized agg (floating mean)
    agg = (
        df.groupby("category", observed=True)
          .agg(avg_amount=("amount", "mean"),
               total=("amount", "sum"),
               count=("amount", "count"))
          .reset_index()
    )

    # 10) Save cleaned and aggregated outputs
    df.to_csv(clean_out, index=False)
    agg.to_csv(agg_out, index=False)

    return {"cleaned": df, "aggregated": agg, "clean_out": clean_out, "agg_out": agg_out}

# -----------------------------
# 4) Run both pipelines, time them, and profile optimized ETL
# -----------------------------
def main():
    print("Creating buggy dataset...")
    create_buggy_dataset(BUGGY_CSV)

    # Run original ETL (wrapped to capture exceptions)
    orig_result = None
    orig_time = None
    orig_error = None
    try:
        t0 = time.time()
        orig_result = etl_original(BUGGY_CSV, out_path=ORIG_AGG_OUT)
        orig_time = time.time() - t0
        print(f"Original ETL completed in {orig_time:.3f}s")
    except Exception as e:
        orig_error = str(e)
        print("Original ETL raised exception:", orig_error)

    # Run optimized ETL and time it
    t0 = time.time()
    opt_result = etl_optimized(BUGGY_CSV, clean_out=CLEAN_OUT, agg_out=OPT_AGG_OUT)
    opt_time = time.time() - t0
    print(f"Optimized ETL completed in {opt_time:.3f}s")

    # Profile optimized ETL (single run) and save top lines to a file
    pr = cProfile.Profile()
    pr.enable()
    _ = etl_optimized(BUGGY_CSV, clean_out=CLEAN_OUT, agg_out=OPT_AGG_OUT)
    pr.disable()

    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumtime")
    ps.print_stats(20)
    profile_text = s.getvalue()
    with open(PROFILE_OUT, "w") as f:
        f.write(profile_text)

    # Prepare comparison table
    improvement = None
    if orig_time:
        improvement = (orig_time - opt_time) / orig_time * 100

    comp_df = pd.DataFrame({
        "Task": ["Full ETL Pipeline"],
        "Original Time (s)": [orig_time if orig_time is not None else np.nan],
        "Optimized Time (s)": [opt_time],
        "Improvement %": [improvement if improvement is not None else np.nan]
    })

    print("\n--- Comparison ---")
    print(comp_df.to_string(index=False, float_format='{:0.4f}'.format))

    print("\nOriginal ETL error (if any):", orig_error)
    print("\nFiles produced:")
    print(" - Buggy CSV:      ", BUGGY_CSV)
    print(" - Original agg:   ", ORIG_AGG_OUT)
    print(" - Final cleaned:  ", CLEAN_OUT)
    print(" - Optimized agg:  ", OPT_AGG_OUT)
    print(" - Profile output: ", PROFILE_OUT)

    # Print small previews
    if orig_result is not None and "aggregated" in orig_result:
        print("\nOriginal aggregated preview (top 5):")
        print(orig_result["aggregated"].head().to_string(index=False))

    print("\nOptimized aggregated preview (top 5):")
    print(opt_result["aggregated"].head().to_string(index=False))

    print("\nDone.")

if __name__ == "__main__":
    main()
