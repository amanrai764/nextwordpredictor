# 🚀 Next Word Prediction using LSTM (Deep Learning NLP Project)

## 📌 Overview

This project implements a **Next Word Prediction model** using **LSTM (Long Short-Term Memory)** neural networks.
The model is trained on a dataset of FAQ text and learns to predict the next word based on a given sequence.

This is a classic **Natural Language Processing (NLP)** task and forms the base of:

* Chatbots 🤖
* Auto-complete systems ✍️
* Smart text generators 🧠

---

## 🧠 Tech Stack

* Python 🐍
* TensorFlow
* Keras (via TensorFlow)
* NumPy

---

## 📂 Project Workflow

### 1️⃣ Text Preprocessing

* Convert raw text into sequences using Tokenizer
* Assign unique index to each word

### 2️⃣ Sequence Generation

* Create n-gram sequences
  Example:

```
I love coding
→ [I] → love  
→ [I love] → coding
```

### 3️⃣ Padding

* Make all sequences equal length using `pad_sequences`

### 4️⃣ Input-Output Split

* X → input sequence
* y → next word

### 5️⃣ One-Hot Encoding

* Convert output into categorical format

---

## 🏗️ Model Architecture

```
Input Layer
   ↓
Embedding Layer (Word Vectors)
   ↓
LSTM Layer (150 units)
   ↓
Dense Layer (Softmax)
```

### 🔍 Details:

* **Embedding Layer** → converts words into dense vectors
* **LSTM Layer** → captures sequence dependency
* **Dense Layer** → predicts next word

---

## ⚙️ Installation & Setup

```bash
pip install tensorflow numpy
```

---

## ▶️ How to Run

```bash
python your_script_name.py
```

---

## 📊 Training

```python
model.fit(X, y, epochs=100)
```

---

## 🔮 Prediction Example

```python
text = "mail"
```

Output:

```
mail from our side before every paid session
```

Model predicts next words iteratively.

---

## 📈 Key Features

✅ End-to-end NLP pipeline
✅ Tokenization + Padding
✅ LSTM-based sequence learning
✅ Multi-class classification (softmax output)
✅ Auto text generation

---

## ⚠️ Notes

* GPU is not supported on native Windows for TensorFlow ≥ 2.11
* CPU training works fine for small datasets

---

## 🚀 Future Improvements

* Use larger dataset for better predictions
* Add GRU / Bidirectional LSTM
* Deploy as REST API (Flask / Node.js)
* Integrate into chatbot UI

---

## 💡 Use Cases

* FAQ Chatbot
* Smart Reply System
* Code/Message Auto-completion
* AI Writing Assistant

---

## 👨‍💻 Author

Aman Rai

---

## ⭐ If you like this project

Give it a ⭐ on GitHub and share it 🚀

---
