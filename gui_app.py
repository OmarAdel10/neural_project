import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import tensorflow as tf
import numpy as np
import project.utils as utils
import project.explainable_logic as explainer
import matplotlib.pyplot as plt

class MNISTApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Explainable Digit Recognizer")
        self.model = tf.keras.models.load_model('project/mnist_model.h5')
        # Dummy prediction to initialize the model graph in Keras 3
        self.model.predict(np.zeros((1, 28, 28, 1)))
        
        self.canvas = tk.Canvas(root, width=500, height=500, bg="white")
        self.canvas.pack()
        
        self.image = Image.new("L", (500, 500), "white")
        self.draw = ImageDraw.Draw(self.image)
        
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.predict)
        
        self.label_res = tk.Label(root, text="Draw a digit", font=("inter", 24))
        self.label_res.pack()
        
        tk.Button(root, text="Clear", command=self.clear).pack()

    def paint(self, event):
        x1, y1 = (event.x - 10), (event.y - 10)
        x2, y2 = (event.x + 10), (event.y + 10)
        self.canvas.create_oval(x1, y1, x2, y2, fill="black", width=15)
        self.draw.ellipse([x1, y1, x2, y2], fill="black")

    def predict(self, event):
        img_preprocessed = utils.preprocess_drawing(self.image)
        prediction = self.model.predict(img_preprocessed)
        pred_digit = np.argmax(prediction)
        confidence = np.max(prediction)
        
        self.label_res.config(text=f"Digit: {pred_digit} ({confidence*100:.1f}%)")
        
        heatmap = explainer.make_gradcam_heatmap(img_preprocessed, self.model, 'target_conv_layer')
        plt.imshow(heatmap, cmap='jet')
        plt.show()

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (500, 500), "white")
        self.draw = ImageDraw.Draw(self.image)

if __name__ == "__main__":
    root = tk.Tk()
    MNISTApp(root)
    root.mainloop()
