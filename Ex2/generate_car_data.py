import pandas as pd
import numpy as np

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------
N = 100_000  # number of rows to generate
OUTPUT_FILE = "cars_100k.csv"

brands = ["Toyota", "Honda", "Ford", "BMW", "Audi", "Nissan", "Mazda", "Hyundai"]
models = ["Model A", "Model B", "Model C", "Model D"]
years = np.arange(1995, 2024)

# ---------------------------------------------------------
# GENERATE DATA
# ---------------------------------------------------------
np.random.seed(42)

data = {
    "Brand": np.random.choice(brands, size=N),
    "Model": np.random.choice(models, size=N),
    "Year": np.random.choice(years, size=N),
    "Mileage": np.random.randint(5_000, 250_000, size=N),
    "Price": np.random.randint(5_000, 80_000, size=N)
}

df = pd.DataFrame(data)

# ---------------------------------------------------------
# SAVE FILE
# ---------------------------------------------------------
df.to_csv(OUTPUT_FILE, index=False)

print(f"✔ Generated dataset with {N:,} rows")
print(f"✔ Saved to: {OUTPUT_FILE}")
print(df.head())
