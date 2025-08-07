import numpy as np
# 1. Вектор из 10ти 0ей 
Z = np.zeros(10)
print(Z)

# 2. С одной 1ой
Z = np.zeros(10)
Z[4] = 1
print(Z)

# 3. Индексы ненулевых элементов
arr3 = np.random.randint(0, 5, 20)  
nonzero_indices = np.nonzero(arr3)
print("Задача 3:")
print("Массив:", arr3)
print("Индексы ненулевых элементов:", nonzero_indices[0], "\n")

# 4. 3D массив 3x3x3
arr4 = np.random.rand(3, 3, 3)
print("Задача 4:")
print("3D массив:\n", arr4, "\n")

# 5. Среднее значение элементов
arr5 = np.random.rand(10)
mean_value = np.mean(arr5)
print("Задача 5:")
print("Массив:", arr5)
print("Среднее значение:", mean_value, "\n")

# 6. Умножение матриц 5x3 и 3x2
matrix6_1 = np.random.randint(1, 10, (5, 3))
matrix6_2 = np.random.randint(1, 10, (3, 2))
product6 = np.dot(matrix6_1, matrix6_2)
print("Задача 6:")
print("Матрица 5x3:\n", matrix6_1)
print("Матрица 3x2:\n", matrix6_2)
print("Результат умножения:\n", product6, "\n")

# 7. Умножение матриц 4x4 и диагональ
matrix7_1 = np.random.rand(4, 4)
matrix7_2 = np.random.rand(4, 4)
product7 = matrix7_1 @ matrix7_2  
diagonal = np.diag(product7)
print("Задача 7:")
print("Матрица 1:\n", matrix7_1)
print("Матрица 2:\n", matrix7_2)
print("Произведение матриц:\n", product7)
print("Диагональные элементы:", diagonal)

# 8. Заменить максимальный элемент на ноль
arr8 = np.random.rand(20)
arr8[arr8.argmax()] = 0
print("Задача 8:\n", arr8, "\n")

# 9. Вывести уникальные значения
arr9 = np.random.randint(0, 10, 20)
print("Задача 9:\n", np.unique(arr9), "\n")

# 10. Вычесть среднее из каждой строки
matrix10 = np.random.rand(5, 5)
matrix10 -= matrix10.mean(axis=1, keepdims=True)
print("Задача 10:\n", matrix10, "\n")

# 11. Поменять две строки местами
matrix11 = np.arange(25).reshape(5, 5)
matrix11[[1, 2]] = matrix11[[2, 1]]  
print("Задача 11:\n", matrix11, "\n")

# 12. Найти n наибольших значений
n = 3
arr12 = np.random.rand(20)
n_largest = np.partition(arr12, -n)[-n:]
print("Задача 12:\n", n_largest, "\n")

# 13. Сумма элементов строк
matrix13 = np.random.randint(1, 11, (5, 5))
row_sums = matrix13.sum(axis=1)
print("Задача 13:\n", row_sums, "\n")

# 14. Заменить значения по условию
arr14 = np.random.uniform(-1, 1, 10)
arr14 = np.where(arr14 < 0, -1, np.where(arr14 > 0, 1, 0))
print("Задача 14:\n", arr14, "\n")

# 15. Сумма трех частей вектора
arr15 = np.random.randint(1, 101, 12)
sums = arr15.reshape(3, 4).sum(axis=1)
print("Задача 15:\n", sums)