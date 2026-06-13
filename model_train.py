import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

data = pd.read_csv("spam.csv")
X = data['text']
y = data['label']

vectorizer = TfidfVectorizer()
X_transformed = vectorizer.fit_transform(X)

model = LogisticRegression()
model.fit(X_transformed, y)

pickle.dump(model, open("spam_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
