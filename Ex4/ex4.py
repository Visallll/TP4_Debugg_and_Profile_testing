import numpy as np
import timeit
import pandas as pd

np.random.seed(0) # Generate Data
raw = np.random.randn(5000, 200)
raw[np.random.rand(*raw.shape) < 0.05] = np.nan  # 5% missing values


# 2. ORIGINAL SLOW ETL (loop-based)
def etl_original(data):
    data = data.copy()
    rows, cols = data.shape

    
    for c in range(cols): #Clean NaN values
        col = data[:, c]
        mean_val = np.nanmean(col)
        for r in range(rows):
            if np.isnan(data[r, c]):
                data[r, c] = mean_val

    for c in range(cols): #Normalize each column
        col = data[:, c]
        mn = col.mean()
        sd = col.std()
        for r in range(rows):
            data[r, c] = (data[r, c] - mn) / sd

    stats = []
    for r in range(rows): #row statistics
        row = data[r, :]
        stats.append([row.mean(), row.std()])

    return np.array(stats)


# 3. OPTIMIZED using vectorized NumPy
def etl_optimized(data): 

    col_means = np.nanmean(data, axis=0) #replea NaN with means
    clean = np.where(np.isnan(data), col_means, data)

    mn = clean.mean(axis=0) # Calculate column means
    sd = clean.std(axis=0) # Calculate column std devs
    clean = (clean - mn) / sd # Normalize

    row_mean = clean.mean(axis=1) # Calculate row means
    row_std = clean.std(axis=1) # Calculate row std devs

    stats = np.column_stack((row_mean, row_std)) # Combine into final stats array
    return stats


# 4. PROFILE SPEED USING TIMEIT

original_time = timeit.timeit(lambda: etl_original(raw), number=1) # 1 run 

optimized_time = timeit.timeit(lambda: etl_optimized(raw), number=5) / 5 # average over 5 runs

improvement = (original_time - optimized_time) / original_time * 100 # % improvement


# 5. SAVE RESULTS TO DISK (CSV)

stats = etl_optimized(raw) # Get stats from optimized ETL
np.savetxt("etl_output.csv", stats, delimiter=",") # Save to CSV

#compare results
comparison = pd.DataFrame({
    "Task": ["ETL Pipeline"],
    "Original Time (s)": [original_time],
    "Optimized Time (s)": [optimized_time],
    "Improvement %": [improvement]
}) #

print(comparison)
print("\nSaved vectorized ETL output to etl_output.csv")
