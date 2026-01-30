import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import tensorflow as tf
import pickle

data = pd.read_csv("urls.csv")

X = data['url']
y = data['label']

vectorizer = TfidfVectorizer(
    analyzer='char',
    ngram_range=(2,3)
)

X_vec = vectorizer.fit_transform(X)

pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2
)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train.toarray(), y_train, epochs=5)

model.save("url_model.h5")

print("Model trained and saved")
