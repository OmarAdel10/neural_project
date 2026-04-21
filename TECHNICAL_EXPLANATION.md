# Technical Breakdown: Explainable Digit Recognizer

This document breaks down the core functional blocks of code in the project, perfect for preparing for technical questions.

## 2. File: `train_model.py`

### Loading and Preparing Data
```python
(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
```
*   **Explanation:** Loads the MNIST dataset (28x28 pixel images). We "reshape" them to include a channel dimension (`1` for grayscale, as required by Keras Conv2D layers) and divide by 255 to normalize pixel values from [0, 255] to [0.0, 1.0]. This drastically improves the model's learning stability.

### The "Brain" Structure (CNN)
```python
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation='relu', name='target_conv_layer'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])
```
*   **Explanation:** Creates a Convolutional Neural Network (CNN). The `Conv2D` layer extracts spatial features (like edges). We intentionally name it `target_conv_layer` so our Grad-CAM algorithm can easily find it later. `Flatten` turns the 2D feature maps into a 1D vector, feeding into standard `Dense` layers for the final 10-class softmax (probability) output.

---

## 3. File: `utils.py`

### Image Translation
```python
img_inverted = 255 - img_array
```
*   **Explanation:** Your raw desktop drawing is black text on a white canvas. The model, however, was trained on white digits over a black background (MNIST format). Subtracting the array from 255 seamlessly inverts the colors so the neural network recognizes the input.

---

## 4. File: `explainable_logic.py`

### The Keras 3 Grad-CAM Detective
```python
# 1. Feature extractor (from inputs to the target conv layer)
feature_extractor = tf.keras.models.Model(model.inputs, model.get_layer(last_conv_layer_name).output)

# 2. Classifier (from the target conv layer to the final prediction)
classifier = tf.keras.models.Model(classifier_input, x)

with tf.GradientTape() as tape:
    conv_outputs = feature_extractor(inputs)
    tape.watch(conv_outputs)
    predictions = classifier(conv_outputs)
    class_output = predictions[:, pred_index]

grads = tape.gradient(class_output, conv_outputs)
```
*   **Explanation:** This is the most brilliant part of the architecture. Because the strict Keras 3 Functional API prevents `GradientTape` from tracing gradients between internally extracted nodes of a single model, we manually split the model into two. 
    1.  **`feature_extractor`** spits out the intermediate activations of the convolutions.
    2.  **`classifier`** takes those activations and yields the final prediction.
    By manually hooking `tape.watch(conv_outputs)` between the two pieces, we can successfully calculate `tape.gradient()`. This mathematically asks the model: *"If I tweak the activations in the `target_conv_layer`, how much does that affect your confidence in the guessed digit?"*

---

## 5. File: `gui_app.py`

### Setting up the Interface
```python
self.canvas.bind("<B1-Motion>", self.paint)
self.canvas.bind("<ButtonRelease-1>", self.predict)
```
*   **Explanation:** These are Tkinter "event listeners." 
    *   `<B1-Motion>`: Triggers the painting logic while you hold left-click and drag your mouse.
    *   `<ButtonRelease-1>`: When you un-click, it immediately triggers the `predict` function. This provides the seamless "auto-predict" user experience.

### The Prediction Loop
```python
prediction = self.model.predict(img_preprocessed)
heatmap = explainer.make_gradcam_heatmap(img_preprocessed, self.model, 'target_conv_layer')
plt.imshow(heatmap, cmap='jet')
plt.show()
```
*   **Explanation:** Triggered upon mouse release. It passes the preprocessed image into the compiled `h5` model to get the standard prediction, then routes the same image into our custom `explainable_logic.py` to generate the heatmap matrix. Finally, `matplotlib` overlays it using a colorful `'jet'` colormap.
