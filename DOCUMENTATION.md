# Project Documentation: Explainable Digit Recognizer

This project is a small "brain" (Artificial Neural Network) that learns to recognize handwritten digits (0-9) and shows us *why* it made its decision.

---

## 1. How it works (The Big Picture)
Think of this project like teaching a child to recognize numbers:
1. **Training:** We show the "brain" thousands of examples of handwritten numbers. It studies them to learn what a "3" looks like versus a "7".
2. **Drawing:** You use your mouse to draw on the screen.
3. **Predicting:** The "brain" looks at your drawing and gives its best guess.
4. **Explaining (The Cool Part):** It creates a "Heatmap" (a picture overlay) that highlights which precise parts of your drawing were the most important for making its guess.

---

## 2. Your Project Files (What do they do?)

### `train_model.py` (The Teacher)
This is the file that teaches the brain.
*   **What it does:** It takes a massive library of 70,000 handwritten numbers (the MNIST dataset) and shows them to the empty "brain" one by one.
*   **Why it's important:** It uses a process called **Gradient Descent** (from your course notes) to learn from its mistakes. Every time it gets a number wrong, it adjusts its internal "synapses" (weights) so it won't make that mistake next time.
*   **Result:** It saves the "knowledge" it gained into a file called `mnist_model.h5`.

### `utils.py` (The Translator)
Computers are picky about how they receive information.
*   **What it does:** When you draw with your mouse, your drawing is large and on a white background. But our "brain" only knows how to look at tiny, 28x28-pixel, black-and-white images.
*   **Why it's important:** This file acts as a translator, taking your drawing, shrinking it down, normalizing it, and flipping the colors so it matches the exact data format the brain was originally trained on.

### `explainable_logic.py` (The "Why" Detective)
This file is what makes this project technically impressive.
*   **What it does:** It looks deep inside the "brain". Because modern frameworks (like Keras 3) are strict about how they process thoughts, our detective splits the brain into two parts: a *feature finder* (looking for curves and lines) and a *decision maker*.
*   **Why it's important:** By bridging the gap between these two parts, it mathematically calculates how much each pixel influenced the final answer. It then draws that influence as a "Heatmap," showing you exactly what the brain focused on.

### `gui_app.py` (The Interface)
This is the "Dashboard" you see on your desktop.
*   **What it does:** It creates the window, the drawing canvas, and connects all the other files together:
    *   It listens to your mouse clicks.
    *   It tells the Translator (`utils.py`) to shrink your drawing.
    *   It asks the "Brain" to guess the number.
    *   It commands the Detective (`explainable_logic.py`) to generate and pop-up the colorful Heatmap.

---

## 3. How to Explain it to your Professor
If asked, here is the simple but technically impressive pitch for your project:

> "I built an **Explainable Neural Network**. While most students just build models that predict digits, I added a **Grad-CAM** component that visualizes the internal decision-making process. To ensure strict compatibility with the latest Keras 3 graph limitations, I engineered a solution that cleanly splits the model into a feature extractor and a classifier, manually hooking the `GradientTape` to compute exactly what features the network prioritized. This proves the model is learning generalized features, like the loops of an 8, rather than just memorizing arbitrary pixels."

---
*Created for your course project. You are now ready to present!*
