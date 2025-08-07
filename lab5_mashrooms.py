import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

# 1. Загрузка данных
data = pd.read_csv("mushrooms.csv")

# 2. Предварительный анализ данных
print(data.head())
print(data.info())
print(data.describe())

# Преобразование категориальных признаков в числовые
label_encoders = {}
for column in data.columns:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])
    label_encoders[column] = le

# 3. Классификация съедобности грибов
X_class = data.drop("class", axis=1)
y_class = data["class"]
X_train, X_test, y_train, y_test = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

def train_and_evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"Model: {model.__class__.__name__}")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("-----------------------------")

models = [
    LogisticRegression(),
    DecisionTreeClassifier(),
    RandomForestClassifier(),
    GradientBoostingClassifier(),
    GaussianNB(),
    KNeighborsClassifier()
]

for model in models:
    train_and_evaluate_model(model, X_train, X_test, y_train, y_test)

# Визуализация дерева решений
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)
plt.figure(figsize=(15, 10))
plot_tree(dt_model, filled=True, feature_names=X_class.columns, class_names=["Edible", "Poisonous"])
plt.show()

# 4. Предсказание местообитания грибов
X_habitat = data.drop("habitat", axis=1)
y_habitat = data["habitat"]
X_train_hab, X_test_hab, y_train_hab, y_test_hab = train_test_split(X_habitat, y_habitat, test_size=0.2, random_state=42)

for model in models:
    train_and_evaluate_model(model, X_train_hab, X_test_hab, y_train_hab, y_test_hab)

# 5. Предсказание структуры пластинок
features_gill = data.drop(columns=["gill-attachment", "gill-spacing", "gill-size"])

y_gill_attachment = data["gill-attachment"]
y_gill_spacing = data["gill-spacing"]
y_gill_size = data["gill-size"]

for target, name in zip([y_gill_attachment, y_gill_spacing, y_gill_size], ["Gill-attachment", "Gill-spacing", "Gill-size"]):
    X_train_gill, X_test_gill, y_train_gill, y_test_gill = train_test_split(features_gill, target, test_size=0.2, random_state=42)
    print(f"Predicting {name}")
    for model in models:
        train_and_evaluate_model(model, X_train_gill, X_test_gill, y_train_gill, y_test_gill)
