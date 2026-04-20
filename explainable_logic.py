import tensorflow as tf
import numpy as np

def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    # In Keras 3, computing gradients between internal layer outputs within a single Model 
    # can return None. We split the model into a feature extractor and a classifier.
    
    # 1. Feature extractor (from inputs to the target conv layer)
    feature_extractor = tf.keras.models.Model(model.inputs, model.get_layer(last_conv_layer_name).output)
    
    # 2. Classifier (from the target conv layer to the final prediction)
    classifier_input = tf.keras.Input(shape=feature_extractor.output.shape[1:])
    x = classifier_input
    layer_found = False
    for layer in model.layers:
        if layer.name == last_conv_layer_name:
            layer_found = True
            continue
        if layer_found:
            x = layer(x)
    classifier = tf.keras.models.Model(classifier_input, x)

    with tf.GradientTape() as tape:
        inputs = tf.cast(img_array, tf.float32)
        
        # Compute activations from the conv layer
        conv_outputs = feature_extractor(inputs)
        
        # Explicitly watch the conv_outputs tensor
        tape.watch(conv_outputs)
        
        # Compute final predictions from the conv_outputs
        predictions = classifier(conv_outputs)
        
        # Get the top predicted class
        pred_index = tf.argmax(predictions[0])
        class_output = predictions[:, pred_index]

    # Calculate gradients of the top class with respect to the conv layer outputs
    grads = tape.gradient(class_output, conv_outputs)
    
    # Check if grads are None (a common issue in Keras 3 if the layer isn't tracked)
    if grads is None:
        raise ValueError("Gradients are None. Ensure 'target_conv_layer' is correctly identified.")

    # Pool the gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weight the channels
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize heatmap
    numerator = heatmap - tf.math.reduce_min(heatmap)
    denominator = tf.math.reduce_max(heatmap) - tf.math.reduce_min(heatmap)
    heatmap = numerator / (denominator + 1e-8)
    
    return heatmap.numpy()
