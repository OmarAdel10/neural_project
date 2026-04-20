import tensorflow as tf
from tensorflow.keras import layers, models, datasets
import numpy as np

# 1. Load and Preprocess MNIST
(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

# 2. Build CNN Architecture
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation='relu', name='target_conv_layer'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 3. Train
model.fit(x_train, y_train, epochs=5, batch_size=64, validation_split=0.1)

# 4. Save
model.save('project/mnist_model.h5')
print("Model saved to project/mnist_model.h5")
