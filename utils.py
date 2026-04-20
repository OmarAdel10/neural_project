import numpy as np
from PIL import Image

def preprocess_drawing(pil_image):
    # Resize to 28x28
    img_resized = pil_image.resize((28, 28), Image.LANCZOS)
    
    # Convert to grayscale
    img_gray = img_resized.convert('L')
    
    # Convert to array
    img_array = np.array(img_gray)
    
    # Invert colors (Black drawing on white -> White digit on black)
    img_inverted = 255 - img_array
    
    # Normalize to [0, 1]
    img_normalized = img_inverted / 255.0
    
    # Reshape for Keras (1, 28, 28, 1)
    return img_normalized.reshape(1, 28, 28, 1)
