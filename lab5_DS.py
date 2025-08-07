# Импорт необходимых библиотек
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve, auc)
import warnings
warnings.filterwarnings('ignore')

# Загрузка данных
df = pd.read_csv('mushrooms.csv')

# Предварительный анализ данных
print("="*50)
print("Предварительный анализ данных")
print("="*50)

# Основная информация о данных
print("\nПервые 5 строк данных:")
print(df.head())
print("\nИнформация о данных:")
print(df.info())
print("\nОписательная статистика:")
print(df.describe(include='all'))
print("\nПропущенные значения:")
print(df.isnull().sum())

# Удаление константного признака
df = df.drop('veil-type', axis=1)

# Визуализация распределений
plt.figure(figsize=(15, 6))

plt.subplot(1, 2, 1)
sns.countplot(x='class', data=df)
plt.title('Распределение классов съедобности')

plt.subplot(1, 2, 2)
sns.countplot(x='habitat', data=df)
plt.title('Распределение местообитаний')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Анализ корреляций
print("\nМатрица корреляций:")
df_encoded = pd.get_dummies(df.drop(['class', 'habitat'], axis=1))
plt.figure(figsize=(20, 15))
sns.heatmap(df_encoded.corr(), cmap='coolwarm')
plt.title('Матрица корреляций между признаками')
plt.show()

# Функция для оценки моделей
def evaluate_model(model, X_test, y_test, model_name, task_type='binary'):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    
    print(f"\nРезультаты для модели {model_name}:")
    print(classification_report(y_test, y_pred))
    
    if task_type == 'binary':
        print(f"AUC-ROC: {roc_auc_score(y_test, y_proba[:,1]):.3f}")
    else:
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    
    # Матрица ошибок
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Матрица ошибок - {model_name}')
    plt.xlabel('Предсказанные')
    plt.ylabel('Истинные')
    plt.show()
    
    # ROC-кривая для бинарной классификации
    if task_type == 'binary' and y_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_proba[:,1])
        roc_auc = auc(fpr, tpr)
        
        plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                 label=f'ROC кривая (площадь = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC-кривая - {model_name}')
        plt.legend(loc="lower right")
        plt.show()

# Задача 1: Классификация съедобности
print("\n" + "="*50)
print("Задача 1: Классификация съедобности")
print("="*50)

X = df.drop(['class', 'habitat'], axis=1)
y = df['class']

# Препроцессинг
preprocessor = ColumnTransformer(
    transformers=[('onehot', OneHotEncoder(), X.columns)],
    remainder='passthrough'
)

X_encoded = preprocessor.fit_transform(X)
y_encoded = LabelEncoder().fit_transform(y)  # e=0, p=1

# Разделение данных
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)

# Модели
models = {
    'Логистическая регрессия': LogisticRegression(max_iter=1000),
    'Дерево решений': DecisionTreeClassifier(max_depth=3),
    'Случайный лес': RandomForestClassifier(n_estimators=100)
}

# Обучение и оценка
for name, model in models.items():
    model.fit(X_train, y_train)
    evaluate_model(model, X_test, y_test, name, 'binary')
    
    # Визуализация дерева
    if name == 'Дерево решений':
        plt.figure(figsize=(20,10))
        plot_tree(model, filled=True, 
                 feature_names=preprocessor.get_feature_names_out(),
                 class_names=['Edible', 'Poisonous'])
        plt.title(f'Дерево решений - {name}')
        plt.show()

# Важность признаков
feature_names = preprocessor.get_feature_names_out()
importances = models['Случайный лес'].feature_importances_
indices = np.argsort(importances)[-10:]  # Топ-10 признаков

plt.figure(figsize=(10,6))
plt.title('Важность признаков (Случайный лес)')
plt.barh(range(len(indices)), importances[indices], color='b', align='center')
plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
plt.show()

# Задача 2: Классификация местообитания
print("\n" + "="*50)
print("Задача 2: Классификация местообитания")
print("="*50)

X = df.drop('habitat', axis=1)
y = df['habitat']

# Препроцессинг
preprocessor = ColumnTransformer(
    transformers=[('onehot', OneHotEncoder(), X.columns)],
    remainder='passthrough'
)

X_encoded = preprocessor.fit_transform(X)
y_encoded = LabelEncoder().fit_transform(y)

# Разделение данных
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)

# Модели
models_multi = {
    'Логистическая регрессия': LogisticRegression(multi_class='multinomial', max_iter=1000),
    'Дерево решений': DecisionTreeClassifier(max_depth=5),
    'Случайный лес': RandomForestClassifier(n_estimators=100),
    'Градиентный бустинг': GradientBoostingClassifier(),
    'Наивный Байес': GaussianNB()
}

# Обучение и оценка
for name, model in models_multi.items():
    model.fit(X_train, y_train)
    evaluate_model(model, X_test, y_test, name, 'multiclass')

# Задача 3: Классификация характеристик пластинок
def train_gill_task(target_col, task_type='binary'):
    print("\n" + "="*50)
    print(f"Задача 3: Классификация {target_col}")
    print("="*50)
    
    X = df.drop(['gill-attachment', 'gill-spacing', 'gill-size'], axis=1)
    y = df[target_col]
    
    # Препроцессинг
    preprocessor = ColumnTransformer(
        transformers=[('onehot', OneHotEncoder(), X.columns)],
        remainder='passthrough'
    )
    
    X_encoded = preprocessor.fit_transform(X)
    y_encoded = LabelEncoder().fit_transform(y)
    
    # Разделение данных
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
    )
    
    # Модели
    models = {
        'Логистическая регрессия': LogisticRegression(max_iter=1000),
        'Дерево решений': DecisionTreeClassifier(max_depth=3),
        'Случайный лес': RandomForestClassifier(),
        'KNN': KNeighborsClassifier(),
        'Градиентный бустинг': GradientBoostingClassifier()
    }
    
    # Обучение и оценка
    for name, model in models.items():
        model.fit(X_train, y_train)
        evaluate_model(model, X_test, y_test, name, task_type)
        
        # Визуализация дерева
        if name == 'Дерево решений':
            plt.figure(figsize=(20,10))
            plot_tree(model, filled=True, 
                     feature_names=preprocessor.get_feature_names_out(),
                     class_names=np.unique(df[target_col]))
            plt.title(f'Дерево решений - {target_col}')
            plt.show()

# Выполнение задач для всех характеристик
train_gill_task('gill-size', 'binary')
train_gill_task('gill-attachment', 'multiclass')
train_gill_task('gill-spacing', 'multiclass')

# Дополнительная задача: объединенная классификация
print("\n" + "="*50)
print("Задача 3: Объединенная классификация характеристик пластинок")
print("="*50)

X = df.drop(['gill-attachment', 'gill-spacing', 'gill-size'], axis=1)
y = df[['gill-attachment', 'gill-spacing', 'gill-size']].apply(
    lambda x: f"{x[0]}_{x[1]}_{x[2]}", axis=1)

# Препроцессинг
preprocessor = ColumnTransformer(
    transformers=[('onehot', OneHotEncoder(), X.columns)],
    remainder='passthrough'
)

X_encoded = preprocessor.fit_transform(X)
y_encoded = LabelEncoder().fit_transform(y)

# Разделение данных
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)

# Обучение и оценка
model = RandomForestClassifier()
model.fit(X_train, y_train)
evaluate_model(model, X_test, y_test, 'Случайный лес (объединенная задача)', 'multiclass')

# Кросс-валидация и настройка гиперпараметров
print("\nКросс-валидация для объединенной задачи:")
scores = cross_val_score(RandomForestClassifier(), X_encoded, y_encoded, cv=5)
print(f"Средняя точность: {np.mean(scores):.3f} (±{np.std(scores):.3f})")

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10]
}

grid_search = GridSearchCV(RandomForestClassifier(), param_grid, cv=3)
grid_search.fit(X_train, y_train)
print(f"\nЛучшие параметры: {grid_search.best_params_}")
print(f"Лучшая точность: {grid_search.best_score_:.3f}")

# Сохранение обученных моделей (опционально)
# import joblib
# joblib.dump(models, 'mushroom_models.pkl')