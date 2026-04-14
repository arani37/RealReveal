# 🧠 RealReveal — Deepfake Detection System

🚀 AI-powered web application to detect deepfake videos using CNN and Flask.

<p align="center">
  <img src="static/hero-illustration.svg" width="400"/>
</p>

---

![Python](https://img.shields.io/badge/Python-3-blue)
![Flask](https://img.shields.io/badge/Flask-WebApp-black)
![Machine Learning](https://img.shields.io/badge/ML-DeepLearning-green)

---

## 🎯 Project Goal  

To build an AI-powered system capable of detecting deepfake videos and preventing misinformation using deep learning techniques.

---

## 📌 About the Project

RealReveal is a deep learning-based system designed to detect fake (deepfake) videos by analyzing facial patterns using Convolutional Neural Networks (CNN).

It provides a simple web interface where users can upload videos and receive predictions instantly.

---

## ✨ Features

* 🎥 Upload videos for analysis
* 🧠 Deepfake detection using trained CNN
* ⚡ Fast prediction system
* 🌐 Web interface using Flask
* 📊 Clear result display

---

## 🛠️ Tech Stack

* Python
* Flask
* TensorFlow / Keras
* OpenCV
* NumPy
* HTML, CSS, JavaScript

---

## 🧠 How It Works

1. User uploads a video
2. Frames are extracted using OpenCV
3. CNN model processes frames
4. Model predicts real or fake
5. Results displayed on screen

---

## 📂 Project Structure

```
RealReveal/
│── dataset/
│── model/
│── notebook/
│── static/
│── templates/
│── uploads/
│── app.py
│── requirements.txt
│── Procfile
```

---

## ▶️ How to Run

1. Clone the repository

```bash
git clone https://github.com/arani37/RealReveal.git
```

2. Go to project folder

```bash
cd RealReveal
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Run application

```bash
python app.py
```

---

## 📊 Model Details

* Model: CNN (Deep Learning)
* Input: Video frames
* Output: Real / Fake classification

---

## 💡 Future Improvements

* Improve accuracy
* Add live webcam detection
* Deploy on cloud
* Optimize performance

---

## 🙌 Author

Created by Arani

---

⭐ If you like this project, give it a star!
