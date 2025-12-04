import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# --------------------------------------------------------
# 1) Load Data
# --------------------------------------------------------
df = pd.read_csv("heart.csv")   # Ensure this file exists in your working directory

# --------------------------------------------------------
# 2) Encode Categorical Features
# --------------------------------------------------------
# Identify categorical columns (non-numeric)
categorical_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]

# Apply LabelEncoder to each categorical column
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# --------------------------------------------------------
# 3) Encode Target Column Correctly
# --------------------------------------------------------
target_col = "HeartDisease"
if df[target_col].dtype == "object":
    le_target = LabelEncoder()
    df[target_col] = le_target.fit_transform(df[target_col])

# --------------------------------------------------------
# 4) Separate Features and Labels
# --------------------------------------------------------
X = df.drop(columns=[target_col])
y = df[target_col]

# --------------------------------------------------------
# 5) Train–Test Split BEFORE Scaling
# --------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------------------------------------------
# 6) Proper Scaling (Fit on train ONLY)
# --------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --------------------------------------------------------
# 7) Fit Logistic Regression
# --------------------------------------------------------
model = LogisticRegression(max_iter=1000, solver="lbfgs")
model.fit(X_train_scaled, y_train)

# --------------------------------------------------------
# 8) Evaluate
# --------------------------------------------------------
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print("Final Accuracy:", accuracy)
