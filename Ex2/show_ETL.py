import pandas as pd
import numpy as np
import time
import cProfile
import pstats

CSV_FILE = "cars_100k.csv"


# -------------------------------------------------------------------
# 1. SLOW WORKFLOW (intentionally inefficient)
# -------------------------------------------------------------------
def slow_workflow():

    # ❌ Re-read the file many times (very slow)
    df = pd.read_csv(CSV_FILE)

    # ❌ apply using Python loops (slow)
    df["PriceCategory"] = df["Price"].apply(lambda x: "Cheap" if x < 20000 else "Expensive")

    # ❌ inefficient mileage conversion using apply
    df["MileageKM"] = df["Mileage"].apply(lambda x: x * 1.60934)

    # ❌ repeated merge (VERY SLOW)
    cond_df = pd.DataFrame({
        "Brand": ["Toyota", "Honda", "Ford", "BMW", "Audi", "Nissan", "Mazda", "Hyundai"],
        "BrandScore": [1, 2, 3, 5, 6, 2, 1, 1]
    })
    df = df.merge(cond_df, on="Brand", how="left")

    # ❌ loop to calculate depreciation
    dep = []
    for i in range(len(df)):
        years_old = 2024 - df.iloc[i]["Year"]
        dep.append(years_old * 0.05)
    df["Depreciation"] = dep

    return df



# -------------------------------------------------------------------
# 2. OPTIMIZED WORKFLOW
# -------------------------------------------------------------------
def optimized_workflow():

    # ✔ Load file once
    df = pd.read_csv(CSV_FILE)

    # ✔ vectorized price category
    df["PriceCategory"] = np.where(df["Price"] < 20000, "Cheap", "Expensive")

    # ✔ vectorized mileage conversion
    df["MileageKM"] = df["Mileage"] * 1.60934

    # ✔ efficient map instead of merge
    brand_score_map = {
        "Toyota": 1,
        "Honda": 2,
        "Ford": 3,
        "BMW": 5,
        "Audi": 6,
        "Nissan": 2,
        "Mazda": 1,
        "Hyundai": 1
    }
    df["BrandScore"] = df["Brand"].map(brand_score_map)

    # ✔ vectorized depreciation
    df["Depreciation"] = (2024 - df["Year"]) * 0.05

    return df



# -------------------------------------------------------------------
# 3. PROFILE SLOW WORKFLOW
# -------------------------------------------------------------------
def profile_slow():
    print("\n🔵 Profiling slow workflow...")
    profiler = cProfile.Profile()
    profiler.enable()

    df = slow_workflow()

    profiler.disable()
    stats = pstats.Stats(profiler).sort_stats(pstats.SortKey.TIME)
    stats.print_stats(20)

    return df



# -------------------------------------------------------------------
# 4. TIME COMPARISON
# -------------------------------------------------------------------
def run_timing():
    print("\n⏱ Running performance comparison...\n")

    # Slow execution time
    start = time.perf_counter()
    slow_workflow()
    slow_time = time.perf_counter() - start

    # Optimized execution time
    start = time.perf_counter()
    optimized_workflow()
    opt_time = time.perf_counter() - start

    improvement = (slow_time - opt_time) / slow_time * 100

    print("----------------------------------------------------")
    print("Performance Comparison (100k rows)")
    print("----------------------------------------------------")
    print(f"Slow Version:       {slow_time:.4f} sec")
    print(f"Optimized Version:  {opt_time:.4f} sec")
    print(f"Improvement:        {improvement:.2f}%")
    print("----------------------------------------------------")

    return slow_time, opt_time, improvement



# -------------------------------------------------------------------
# 5. MAIN
# -------------------------------------------------------------------
if __name__ == "__main__":

    # Step 1 — profile slow workflow
    slow_df = profile_slow()

    # Step 2 — run optimized workflow
    optimized_df = optimized_workflow()

    # Step 3 — show timing improvement
    run_timing()

    # Step 4 — save optimized output
    optimized_df.to_csv("cars_optimized_output.csv", index=False)
    print("\n✔ Saved optimized output: cars_optimized_output.csv")
