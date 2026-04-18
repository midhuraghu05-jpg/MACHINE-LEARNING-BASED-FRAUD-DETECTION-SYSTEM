import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# =========================
# STEP 1: LOAD DATASET
# =========================
df = pd.read_csv(
    r'C:\Users\midhu\Downloads\archive (1)\final_fraud_dataset.csv',
    nrows=50000,
    low_memory=False
)

print("\n✅ DATASET LOADED (50,000 RECORDS)")
print("\nDataset Preview:\n", df.head())
print("\nDataset Shape:", df.shape)
print("\nColumns:\n", df.columns)

# =========================
# MEMORY OPTIMIZATION
# =========================
for col in df.select_dtypes(include=['int64']):
    df[col] = df[col].astype('int32')

for col in df.select_dtypes(include=['float64']):
    df[col] = df[col].astype('float32')

print("\n✅ Memory optimized")

# =========================
# HANDLE MISSING VALUES
# =========================
df.fillna(df.median(numeric_only=True), inplace=True)

# =========================
# ENCODING
# =========================
df = pd.get_dummies(df, drop_first=True)
print("\n✅ Encoding completed")

# =========================
# TARGET SPLIT
# =========================
X = df.drop('isFraud', axis=1)
y = df['isFraud']

print("\nOriginal Features:", X.shape[1])

var_selector = VarianceThreshold(threshold=0)
X = var_selector.fit_transform(X)

print("✅ After removing constant features:", X.shape[1])

selector = SelectKBest(score_func=f_classif, k=50)
X = selector.fit_transform(X, y)

print("✅ Reduced Features:", X.shape[1])
print("Total Records:", len(df))


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Data:", len(X_train))
print("Testing Data:", len(X_test))

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# PLOT FUNCTION
# =========================
def plot_cm(cm, title, filename):
    plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.colorbar()

    for i in range(len(cm)):
        for j in range(len(cm)):
            plt.text(j, i, cm[i][j], ha='center', va='center')

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(filename)

# ==========================================================
# RANDOM FOREST
# ==========================================================
print("\n==============================")
print("RANDOM FOREST MODEL")
print("==============================")

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
rf_acc = accuracy_score(y_test, y_pred_rf)

print("Accuracy:", rf_acc)
print(classification_report(y_test, y_pred_rf))
print(confusion_matrix(y_test, y_pred_rf))

plot_cm(confusion_matrix(y_test, y_pred_rf), "Random Forest", "rf.png")

# ==========================================================
# DECISION TREE
# ==========================================================
print("\n==============================")
print("DECISION TREE MODEL")
print("==============================")

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)
dt_acc = accuracy_score(y_test, y_pred_dt)

print("Accuracy:", dt_acc)
print(classification_report(y_test, y_pred_dt))
print(confusion_matrix(y_test, y_pred_dt))

plot_cm(confusion_matrix(y_test, y_pred_dt), "Decision Tree", "dt.png")

# ==========================================================
# LOGISTIC REGRESSION
# ==========================================================
print("\n==============================")
print("LOGISTIC REGRESSION MODEL")
print("==============================")

lr = LogisticRegression(max_iter=300)
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)
lr_acc = accuracy_score(y_test, y_pred_lr)

print("Accuracy:", lr_acc)
print(classification_report(y_test, y_pred_lr))
print(confusion_matrix(y_test, y_pred_lr))

plot_cm(confusion_matrix(y_test, y_pred_lr), "Logistic Regression", "lr.png")

# ==========================================================
# KNN
# ==========================================================
print("\n==============================")
print("KNN MODEL")
print("==============================")

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

y_pred_knn = knn.predict(X_test)
knn_acc = accuracy_score(y_test, y_pred_knn)

print("Accuracy:", knn_acc)
print(classification_report(y_test, y_pred_knn))
print(confusion_matrix(y_test, y_pred_knn))

plot_cm(confusion_matrix(y_test, y_pred_knn), "KNN", "knn.png")

# =========================
# MODEL COMPARISON
# =========================
print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

print("Random Forest Accuracy:", rf_acc)
print("Decision Tree Accuracy:", dt_acc)
print("Logistic Regression Accuracy:", lr_acc)
print("KNN Accuracy:", knn_acc)

plt.figure()
models = ['RF', 'DT', 'LR', 'KNN']
accuracies = [rf_acc, dt_acc, lr_acc, knn_acc]

plt.bar(models, accuracies)
plt.title("Model Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.savefig("comparison.png")

# =========================
# FRAUD %
# =========================
fraud_percent = (y.sum() / len(y)) * 100
print(f"\nFraud Percentage: {fraud_percent:.2f}%")

# =========================
# SHOW ALL CHARTS
# =========================
plt.show()
