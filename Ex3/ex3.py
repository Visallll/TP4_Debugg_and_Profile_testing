# keras_debugged_nn.py
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---- 1) Create synthetic dataset (2-class)
np.random.seed(0)
X = np.random.randn(2000, 2).astype(np.float32)
y = (X[:, 0] * X[:, 1] > 0).astype(np.int32)  # simple XOR-like boundary: 0 or 1

# ---- 2) Train/val/test split
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.2, random_state=1)

# ---- 3) Normalize inputs (important)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# ---- 4) Build model
# We output logits (no final softmax) and use SparseCategoricalCrossentropy(from_logits=True)
model = keras.Sequential([
    keras.layers.Input(shape=(2,)),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(2)  # logits for 2 classes
])

# ---- 5) Loss, optimizer, metrics
loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
optimizer = keras.optimizers.Adam(learning_rate=1e-3)  # 0.001 is a good default for Adam
model.compile(optimizer=optimizer,
              loss=loss,
              metrics=[keras.metrics.SparseCategoricalAccuracy(name='accuracy')])

model.summary()

# ---- 6) Callbacks: EarlyStopping + ModelCheckpoint (restore best weights)
callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    # optional: keras.callbacks.ModelCheckpoint('best_model.h5', save_best_only=True, monitor='val_loss')
]

# ---- 7) Train
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=callbacks,
    verbose=2
)

# ---- 8) Evaluate on test set
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest loss: {test_loss:.4f}  Test accuracy: {test_acc:.4f}")

# ---- 9) Plot training & validation loss and accuracy
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('Loss')
plt.xlabel('Epoch')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.legend()

plt.tight_layout()
plt.savefig('training_curves.png', dpi=200)
plt.show()

# You will get 'training_curves.png' saved in the working directory.
# ---- End of keras_debugged_nn.py ----