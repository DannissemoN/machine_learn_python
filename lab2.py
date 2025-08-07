import pandas as pd

# 1. Загрузка данных
df = pd.read_csv('AirQualityUCI.csv', sep=';', decimal=',', na_values=-200)

# 2. Первые и последние строки
print("Первые 5 строк:")
print(df.head())
print("\nПоследние 5 строк:")
print(df.tail())

# 3. Размеры DataFrame
print(f"\nКоличество строк: {df.shape[0]}, столбцов: {df.shape[1]}")

# 4. Названия столбцов
print("\nСтолбцы:", df.columns.tolist())

# 5. Пропущенные значения
print("\nПропущенные значения:")
print(df.isnull().sum())

# 6. Статистики
print("\nОсновные статистики:")
print(df.describe())

# 7. Информация о DataFrame
print("\nИнформация о DataFrame:")
print(df.info())

# 8. Уникальные значения температуры
print("\nУникальные значения температуры:")
print("Значения:", df['T'].unique())
print("Количество:", df['T'].nunique())
print("Частоты:\n", df['T'].value_counts())

# 9. Фильтрация по CO и температуре
condition = (df['CO(GT)'] > 3) & (df['T'] < 20)
print("\nИзмерения с CO >3 и T <20:")
print(df[condition])

# 10. Новый признак
df['NOx_CO_ratio'] = df['NOx(GT)'] / df['CO(GT)']
print("\nДобавлен признак NOx_CO_ratio")

# 11. Новый размер
print(f"\nНовый размер: {df.shape}")

# 12. Самая частая температура
print(f"\nСамая частая температура: {df['T'].mode()[0]}")

# 13. Пропуски бензола
missing = df[df['C6H6(GT)'].isnull()]
print(f"\nПропусков бензола: {len(missing)}")
print("Строки с пропусками:")
print(missing)

# 14. Минимальный CO при T >25
high_temp = df[df['T'] > 25]
min_co = high_temp['CO(GT)'].min()
print(f"\nМинимальный CO при T >25: {min_co}")
print("Измерения:")
print(high_temp[high_temp['CO(GT)'] == min_co])

# 15. Влажность >90%
high_humidity = df[df['RH'] > 90]
print(f"\nИзмерений с влажностью >90%: {len(high_humidity)}")
print(high_humidity)

# 16. Разница средних CO
co_high = df[df['T'] > 20]['CO(GT)'].mean()
co_low = df[df['T'] <= 20]['CO(GT)'].mean()
print(f"\nРазница средних CO: {round(co_high - co_low, 2)}")

# 17. Бинарный признак озона
df['High_Ozone'] = (df['PT08.S5(O3)'] > df['PT08.S5(O3)'].mean()).astype(int)
print("\nДобавлен признак High_Ozone")

# 18. Частый уровень NOx
print(f"\nСамый частый NOx: {df['NOx(GT)'].mode()[0]}")

# 19. Превышение среднего по двум признакам
both_high = df[(df['C6H6(GT)'] > df['C6H6(GT)'].mean()) & 
              (df['NOx(GT)'] > df['NOx(GT)'].mean())]
print(f"\nИзмерений с высокими C6H6 и NOx: {len(both_high)}")

# 20. Максимальная температура при низком NO2
low_no2 = df[df['NO2(GT)'] < 50]
print(f"\nМаксимальная температура при NO2 <50: {low_no2['T'].max()}")

# 21. CO выше среднего
high_co = df[df['CO(GT)'] > df['CO(GT)'].mean()]
print(f"\nИзмерений с CO выше среднего: {len(high_co)}")
print(high_co)

# 22. Сравнение бензола по группам температуры
temp_mean = df['T'].mean()
group1 = df[df['T'] > temp_mean]['C6H6(GT)'].mean()
group2 = df[df['T'] <= temp_mean]['C6H6(GT)'].mean()
print(f"\nСредний C6H6 при T > среднего: {group1:.2f}")
print(f"Средний C6H6 при T <= среднего: {group2:.2f}")
print(f"Разница: {group1 - group2:.2f}")