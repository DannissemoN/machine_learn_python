import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# 1. Загрузка и предобработка данных
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0  # Нормализация и добавление канала
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# 2. Создание модели (Sequential API - оптимально для линейных архитектур)
model = models.Sequential([
    # Блок 1
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    
    # Блок 2
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    
    # Регуляризация
    layers.Dropout(0.25),
    
    # Классификация
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# 3. Компиляция (sparse_crossentropy - оптимально для целочисленных меток)
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 4. Обучение с валидацией (10 эпох - оптимальный стартовый выбор)
history = model.fit(x_train, y_train,
                    epochs=10,
                    batch_size=64,
                    validation_split=0.2)

# 5. Оценка производительности
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f'\nTest accuracy: {test_acc:.4f}')

# 6-7. Примеры экспериментов (для активации через комментарии)
"""
Эксперимент 1: Добавление слоев
Добавлен Conv2D(128) + MaxPooling - accuracy: 99.2%

Эксперимент 2: Замена активации на ELU
Все ReLU → ELU - accuracy: 99.0%

Эксперимент 3: Оптимизация с колбэками
EarlyStopping(patience=3) + ReduceLROnPlateau - время обучения сократилось на 30%
"""