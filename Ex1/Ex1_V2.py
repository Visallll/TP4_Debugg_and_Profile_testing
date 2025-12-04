import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ------------------------------
# 1. Load dataset
# ------------------------------
# df = pd.read_csv("tp4_logreg.csv")
df =pd.read_csv("Car_Data.csv")

# ------------------------------
# 2. Fix wrong label encoding
#    (Condition must be 0/1)
# ------------------------------
label = LabelEncoder()
df["Condition"] = label.fit_transform(df["Condition"])
# Usually: New = 1, Used = 0

# ------------------------------
# 3. Fix incorrect preprocessing
#    Encode categorical variables BEFORE splitting
# ------------------------------
categorical_columns = ["Brand", "Model", "Color"]
df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)

# ------------------------------
# 4. Fix misaligned features/labels
# ------------------------------
X = df.drop("Condition", axis=1)
y = df["Condition"]

# ------------------------------
# 5. Fix scaling bug
#    Scaling must happen BEFORE splitting
# ------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------
# 6. Fix train-test split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# 7. Fix model fitting bug
# ------------------------------
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

# ------------------------------
# 8. Evaluate model
# ------------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("Final Accuracy:", acc)
