import pandas as pd
import matplotlib.pyplot as plt

# Загрузка данных (если еще не загружены)
df = pd.read_csv('AirQualityUCI.csv', sep=';', decimal=',', na_values=-200)

# 1. Распределение CO(GT) с интервалами
plt.figure(figsize=(12, 6))
bins = pd.cut(df['CO(GT)'], bins=10)
bin_counts = bins.value_counts().sort_index()
bin_counts.plot(kind='bar', color='skyblue')
plt.title('Распределение концентрации CO(GT)')
plt.xlabel('Диапазоны концентрации CO')
plt.ylabel('Количество наблюдений')
plt.xticks(rotation=45)
plt.show()

# 2. Логарифмическая шкала для Y
plt.figure(figsize=(12, 6))
bin_counts.plot(kind='bar', color='lightgreen', logy=True)
plt.title('Распределение CO(GT) (логарифмическая шкала)')
plt.xlabel('Диапазоны концентрации CO')
plt.ylabel('log(Количество наблюдений)')
plt.xticks(rotation=45)
plt.show()

# 3-5. Гистограммы температуры по уровням CO
mean_co = df['CO(GT)'].mean()
plt.figure(figsize=(12, 6))
df[df['CO(GT)'] > mean_co]['T'].hist(
    bins=20, alpha=0.5, color='red', density=True, label='CO выше среднего')
df[df['CO(GT)'] <= mean_co]['T'].hist(
    bins=20, alpha=0.5, color='blue', density=True, label='CO ниже среднего')
plt.title('Распределение температуры по уровням CO')
plt.xlabel('Температура (°C)')
plt.ylabel('Плотность распределения')
plt.legend()
plt.show()

# 6-7. Анализ по времени суток
def time_of_day(hour):
    if 6 <= hour < 12: return 'Утро'
    elif 12 <= hour < 18: return 'День'
    elif 18 <= hour < 24: return 'Вечер'
    else: return 'Ночь'

# Преобразование времени (предполагаем, что время в формате 'HH.MM.SS')
df['Hour'] = pd.to_datetime(df['Time'], format='%H.%M.%S').dt.hour
df['TimeOfDay'] = df['Hour'].apply(time_of_day)

# Гистограмма бензола по времени суток
plt.figure(figsize=(12, 6))
for tod in ['Утро', 'День', 'Вечер', 'Ночь']:
    df[df['TimeOfDay'] == tod]['C6H6(GT)'].hist(
        bins=20, alpha=0.5, label=tod)
plt.title('Распределение бензола по времени суток')
plt.xlabel('Концентрация C6H6(GT)')
plt.ylabel('Частота')
plt.legend()
plt.show()

# Boxplot CO(GT) по времени суток
plt.figure(figsize=(12, 6))
df.boxplot(column='CO(GT)', by='TimeOfDay', grid=False)
plt.title('Распределение CO(GT) по времени суток')
plt.suptitle('')
plt.ylabel('Концентрация CO(GT)')
plt.xlabel('Время суток')
plt.show()

# 8. Зависимость загрязнений от температуры
pollutants = ['CO(GT)', 'C6H6(GT)', 'NOx(GT)']
plt.figure(figsize=(15, 10))
for i, col in enumerate(pollutants, 1):
    plt.subplot(2, 2, i)
    plt.scatter(df['T'], df[col], alpha=0.3)
    plt.xlabel('Температура (°C)')
    plt.ylabel(f'Концентрация {col}')
    plt.title(f'{col} vs Температура')
plt.tight_layout()
plt.show()