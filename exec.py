# Databricks notebook source
pip install xgboost

# COMMAND ----------

# Imports 
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, RocCurveDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_score
import xgboost as xgb

# COMMAND ----------

# read data 
dict_var = pd.read_csv("data/diccionario_variables.csv")
train = pd.read_csv("data/train_CAIO.csv")
test = pd.read_csv("data/test_CAIO.csv")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Exploratory Data Analysis

# COMMAND ----------

dict_var

# COMMAND ----------

train.head()

# COMMAND ----------

# Cuento de valores nulos por columna
train.isna().sum()

# COMMAND ----------

# Correlación entre variables para averiguar la mejor manera de imputar valores nulos
num_cols = test.select_dtypes(include=['float64', 'int64']).columns
train[num_cols].corr()
sns.heatmap(train[num_cols].corr(), annot=True, cmap="coolwarm")
plt.show()

# COMMAND ----------

# Para todas las variables, crear un indicador de valores nulos
for col in train.columns:
    if train[col].isnull().sum() == 0:
        continue
    train[col + "_missing"] = train[col].isnull().astype(int)

# COMMAND ----------

# Correlación entre indicadores de valores nulos
missing_cols = [col for col in train.columns if col.endswith("_missing")]
missing_corr = train[missing_cols].corr()
missing_corr
sns.heatmap(missing_corr, annot=True, cmap="coolwarm")
plt.show()

# COMMAND ----------

# Drop missing val columns 
train = train.drop(columns=[col for col in train.columns if col.endswith("_missing")])

# COMMAND ----------

# BAD balance 
train["BAD"].value_counts(normalize=True) * 100

# COMMAND ----------

# Impacto de valores nulos en la variable BAD
eda_null = []
for col in train.columns:
    if train[col].isnull().sum() > 0:
        pct_nulos = train[col].isnull().mean() * 100
        tasa_bad_nulo = train.loc[train[col].isnull(), "BAD"].mean() * 100
        tasa_bad_presente = train.loc[train[col].notnull(), "BAD"].mean() * 100
        eda_null.append({
            "Variable": col,
            "% Nulos": round(pct_nulos, 2),
            "% BAD (si es NaN)": round(tasa_bad_nulo, 2),
            "% BAD (si tiene dato)": round(tasa_bad_presente, 2)
        })

print(pd.DataFrame(eda_null).sort_values(by="% BAD (si es NaN)", ascending=False))

# COMMAND ----------

# Resumen estadístico de la variable BAD
print(train.describe(percentiles=[0.01, 0.5, 0.95, 0.99]).T[["count", "mean", "50%", "95%", "99%", "max"]])

# COMMAND ----------

for cat in ["JOB", "REASON"]:
    print(f"Riesgo por {cat}:")
    print(train.groupby(cat, dropna=False)["BAD"].agg(["count", "mean"]))

# COMMAND ----------

# Distribucón de variables X BAD
num_cols = [col for col in train if train[col].dtype in ["int64", "float64"]]

fig, axes = plt.subplots(4, 3, figsize=(18, 10))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    sns.histplot(
        data=train,
        x=col,
        hue="BAD",
        kde=True,
        stat="density",
        common_norm=False,
        palette={0: "#2b8cbe", 1: "#e34a33"},
        alpha=0.45,
        ax=axes[i]
    )
    axes[i].set_title(f"Distribución de {col} según Impago (BAD)", fontsize=11, fontweight="bold")
    axes[i].set_xlabel(col)
    axes[i].set_ylabel("Densidad")

plt.tight_layout()
plt.show()

# COMMAND ----------

# Detección de outliers 
fig, axes = plt.subplots(4, 3, figsize=(18, 10))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    sns.boxplot(
        data=train,
        x="BAD",
        y=col,
        hue="BAD",
        palette={0: "#2b8cbe", 1: "#e34a33"},
        # legend=False,
        ax=axes[i]
    )
    axes[i].set_title(f"Boxplot de {col} vs BAD", fontsize=11, fontweight="bold")
    axes[i].set_xlabel("BAD")

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Preparar dataset 
# MAGIC El modelo que seleccionamos para el reto fue XGBoost, ya que es un modelo usado ampliamente para aplicaciones crediticias. 
# MAGIC
# MAGIC XGBoost (por naturaleza) es bueno lidiando con valores faltantes (nulos) y valores extremos (outliers), por lo tanto la preparacón de los datos aplicada en este ejercicio no es amplia. 
# MAGIC
# MAGIC https://francis-press.com/uploads/papers/DjOUbMAdSDF1T5WSjKTCVYV7qTmIqoQBDq8gIsMc.pdf 

# COMMAND ----------

def feature_engineering(df):
    df_fe = df.copy()
    df_fe["TOTAL_MISSING"] = df_fe.isnull().sum(axis=1)
    df_fe["EQUITY"] = df_fe["VALUE"] - df_fe["MORTDUE"]
    df_fe["LTV"] = (df_fe["MORTDUE"] / df_fe["VALUE"]) * 100

    # Los valores nulos se convierten a -1 dentro de pandas, no es necesario hacer one-hot encoding para estas variables categóricas para XGBoost
    for col in ["REASON", "JOB"]:
        df_fe[col] = df_fe[col].astype("category")
        df_fe[col] = df_fe[col].astype("category")
    return df_fe

# COMMAND ----------

train_fe = feature_engineering(train)
train_fe.head(10)

# COMMAND ----------

train_fe = train_fe.drop('ID_CAIO', axis=1)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Modelar 

# COMMAND ----------

X_train = train_fe.drop("BAD", axis=1)
y_train = train_fe["BAD"]

# COMMAND ----------

ratio = sum(y_train == 0) / sum(y_train == 1)

# COMMAND ----------

# DBTITLE 1,Regresion logistica como modelo baseline
X_train_lr = pd.get_dummies(X_train, columns=["REASON", "JOB"], dummy_na=True)
X_train_lr = X_train_lr.fillna(X_train_lr.median(numeric_only=True))

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_lr, y_train)

# COMMAND ----------

# DBTITLE 1,XGBoost como modelo challenger
xgboost = xgb.XGBClassifier(
    missing=-1,
    enable_categorical=True,
    scale_pos_weight=ratio,
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    random_state=42, 
)

xgboost.fit(X_train, y_train)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Validar

# COMMAND ----------

# cross-validation para validar el performance de ambos modelos 
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Logistic Regression
scores_lr_auc = cross_val_score(lr, X_train_lr, y_train, cv=cv, scoring="roc_auc")
scores_lr_f1 = cross_val_score(lr, X_train_lr, y_train, cv=cv, scoring="f1")
scores_lr_acc = cross_val_score(lr, X_train_lr, y_train, cv=cv, scoring="accuracy")

# XGBoost
scores_xgb_auc = cross_val_score(xgboost, X_train, y_train, cv=cv, scoring="roc_auc")
scores_xgb_f1 = cross_val_score(xgboost, X_train, y_train, cv=cv, scoring="f1")
scores_xgb_acc = cross_val_score(xgboost, X_train, y_train, cv=cv, scoring="accuracy")

# COMMAND ----------

# Resumen
results = pd.DataFrame({
    "Modelo": ["Logistic Regression", "XGBoost"],
    "AUC (mean ± std)": [
        f"{scores_lr_auc.mean():.4f} ± {scores_lr_auc.std():.4f}",
        f"{scores_xgb_auc.mean():.4f} ± {scores_xgb_auc.std():.4f}",
    ],
    "F1 (mean ± std)": [
        f"{scores_lr_f1.mean():.4f} ± {scores_lr_f1.std():.4f}",
        f"{scores_xgb_f1.mean():.4f} ± {scores_xgb_f1.std():.4f}",
    ],
    "Accuracy (mean ± std)": [
        f"{scores_lr_acc.mean():.4f} ± {scores_lr_acc.std():.4f}",
        f"{scores_xgb_acc.mean():.4f} ± {scores_xgb_acc.std():.4f}",
    ],
})

print(results.to_string(index=False))

# COMMAND ----------

# ROC Curves
fig, ax = plt.subplots(figsize=(8, 6))
RocCurveDisplay.from_estimator(lr, X_train_lr, y_train, name="Logistic Regression", ax=ax, color="#2b8cbe")
RocCurveDisplay.from_estimator(xgboost, X_train, y_train, name="XGBoost", ax=ax, color="#e34a33")
ax.set_title("Curva ROC: Logistic Regression vs XGBoost", fontsize=13, fontweight="bold")
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Predecir
# MAGIC #### Aplicar el mismo feature engineering al test set 

# COMMAND ----------

test_fe = feature_engineering(test)
test_fe.head(10)

# COMMAND ----------

test_fe = test_fe.drop('ID_CAIO', axis=1)

# COMMAND ----------

xgb_prob = xgboost.predict_proba(test_fe)[:, 1]

# COMMAND ----------

# Leer plantilla y escribir predicciones
plantilla = pd.read_csv("data/plantilla_predicciones.csv")
plantilla["PROB_DEFAULT"] = xgb_prob
plantilla.to_csv("data/plantilla_predicciones.csv", index=False)
plantilla.head(10)