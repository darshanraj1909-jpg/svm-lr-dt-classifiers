# 🎾 Play Tennis: A Beginner's Guide to Machine Learning

> A simple, easy-to-understand Python project that compares three classic machine learning algorithms to predict whether or not to play tennis based on the weather.

## 📖 What is this project?
Imagine you want to play tennis, but you aren't sure if the weather is good enough. You have a small dataset of past days (the "Play Tennis" dataset) that records the weather (Sunny, Rainy, Hot, Windy) and whether or not you actually ended up playing.

This project takes that past data and uses **Machine Learning** to predict what you will do on a *new* day. We use three different automated "decision makers" (classifiers) to solve the exact same problem so we can compare how they think.

---

## 🤖 Meet the Models (How they think)

Even though all three models are trying to do the same job, they approach the problem very differently:

### 1. The Decision Tree
This model thinks exactly like a human using a flowchart. It asks a series of simple True/False questions to reach a conclusion.
* **How it thinks:** "Is it raining outside? If yes, is the wind strong? If the wind is strong, we will NOT play tennis." 
* **Why it's great:** It is incredibly easy to read and understand exactly why it made its final choice.

### 2. Logistic Regression 
Instead of hard "Yes" or "No" rules, this model calculates the odds. 
* **How it thinks:** It looks at the weather and says, "Based on these conditions, there is an 85% chance you will play tennis today." Since 85% is higher than 50%, it confidently predicts "Yes."
* **Why it's great:** It gives you a sense of *certainty*. It doesn't just guess; it tells you exactly how confident it is in that guess.

### 3. Support Vector Machine 
This model is highly visual and geometric. 
* **How it thinks:** Imagine plotting all your past "Play" days as green dots on a map, and all your "Don't Play" days as red dots. The SVM tries to draw the widest, straightest line directly between the green and red dots to separate them. When a new day happens, it just checks which side of the line that day lands on.
* **Why it's great:** It is highly accurate and great at drawing boundaries, especially when the data gets complicated.

---

## ⚙️ How to Run This Project

If you want to run this code on your own computer and see the models in action, follow these steps!

### What you need installed
* Python 3
* A few standard data libraries: `pandas`, `scikit-learn`, `matplotlib`, and `seaborn`.

### Step-by-Step Setup
1. **Download the code** by cloning this repository:
   ```bash
   git clone [https://github.com/darshanraj1909-jpg/svm-lr-dt-classifiers.git](https://github.com/darshanraj1909-jpg/svm-lr-dt-classifiers.git)
   cd svm-lr-dt-classifiers
