import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load the MNIST dataset (60,000 training images, 10,000 test images)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# 2. Preprocess the data: Normalize pixel values from [0, 255] to [0, 1]
x_train, x_test = x_train / 255.0, x_test / 255.0

# 3. Build the Neural Network architecture
model = models.Sequential([
    # Flatten the 28x28 2D image into a 1D vector of 784 pixels
    layers.Flatten(input_shape=(28, 28)),
    
    # Hidden layer with 128 neurons and ReLU activation
    layers.Dense(128, activation='relu'),
    
    # Output layer with 10 neurons (one for each digit 0-9) and Softmax
    layers.Dense(10, activation='softmax')
])

# 4. Compile the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 5. Train the model
print("Training the model...")
model.fit(x_train, y_train, epochs=5, batch_size=32)

# 6. Evaluate the model on unseen test data
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"\nTest Accuracy: {test_acc * 100:.2f}%")
