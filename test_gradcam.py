import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model('mnist_model.h5')
# dummy call
model.predict(tf.zeros((1,28,28,1)))
layer_name = 'target_conv_layer'

feature_extractor = tf.keras.Model(model.inputs, model.get_layer(layer_name).output)

classifier_input = tf.keras.Input(shape=feature_extractor.output.shape[1:])
x = classifier_input
layer_found = False
for layer in model.layers:
    if layer.name == layer_name:
        layer_found = True
        continue
    if layer_found:
        x = layer(x)

classifier = tf.keras.Model(classifier_input, x)

img_array = tf.zeros((1,28,28,1))

with tf.GradientTape() as tape:
    conv_outputs = feature_extractor(img_array)
    tape.watch(conv_outputs)
    predictions = classifier(conv_outputs)
    class_output = predictions[:, tf.argmax(predictions[0])]
    
grads = tape.gradient(class_output, conv_outputs)
print('grads is None?', grads is None)
