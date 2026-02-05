import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from keras.preprocessing.sequence import pad_sequences
from nltk.tokenize import word_tokenize
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

nltk.download('punkt_tab')

dataset=pd.read_csv('yelp/train_en.txt', sep='\t')
dataset.head()

dataset.drop(columns=['User'], inplace=True)
dataset['Tokens'] = dataset['Sentence'].apply(lambda a: word_tokenize(a))

recenici = dataset['Tokens'].values.tolist()
model = Word2Vec(recenici, vector_size=100, window=3, min_count=15, sg=1)

print(len(model.wv.index_to_key))
print(len(model.wv.vectors))

words = model.wv.index_to_key
word_vectors = model.wv.vectors

tsne = TSNE(n_components=2,random_state=42)
word_vectors_2d = tsne.fit_transform(word_vectors[:50])

plt.scatter(word_vectors_2d[:, 0], word_vectors_2d[:, 1])
plt.show()

for label, x, y in zip(words[:50], word_vectors_2d[:, 0], word_vectors_2d[:, 1]):
    plt.annotate(label, xy=(x, y), xytext=(0, 0), textcoords='offset points')

plt.show()

def differences(model_):

      model_result1 = model_.wv.most_similar(positive=['Paris', 'Italy'], negative=['France'])
      print(f"Paris - France + Italy = {model_result1[0]}")


      modelresult2 = model_.wv.most_similar(positive=['Madrid', 'France'], negative=['Spain'])
      print(f"Madrid - Spain + France = {modelresult2[0]}")


      modelresult3 = model_.wv.most_similar(positive=['King', 'Woman'], negative=['Man'])
      print(f"King - Man + Woman = {modelresult3[0]}")


      modelresult4 = model_.wv.most_similar(positive=['Bigger', 'Cold'], negative=['Big'])
      print(f"Bigger - Big + Cold = {modelresult4[0]}")


      modelresult5 = model_.wv.most_similar(positive=['Windows', 'Google'], negative=['Microsoft'])
      print(f"Windows - Microsoft + Google = {modelresult5[0]}")



differences(model)
model = Word2Vec(recenici, vector_size=100, window=3, min_count=15, sg=0)
differences(model)

model = Word2Vec(recenici, vector_size=50, window=3, min_count=15, sg=1)
differences(model)

print(words)


dataset.head()
vocab_size = len(words)
embedding_dim = model.wv.vector_size
word_to_index = {"": 1, "<PAD>": 0, "<UNK>": 1}
embedding_matrix = np.zeros((vocab_size + 2, embedding_dim))


for i, word in enumerate(model.wv.index_to_key):
    new_index = i + 2
    word_to_index[word] = new_index
    embedding_matrix[new_index] = model.wv[word]

sequences_of_indices_train = []
for sentence_tokens in recenici:
    seq = []
    for word in sentence_tokens:
        index = word_to_index.get(word, 1)
        seq.append(index)
    sequences_of_indices_train.append(seq)

lengths = [len(s) for s in sequences_of_indices_train]
mean_len = int(np.mean(lengths))

print(embedding_matrix)

X_train = pad_sequences(
    sequences_of_indices_train,
    maxlen=mean_len,
)

labels = [1 if label=='negative' else 0 for label in dataset['Style']]

print(labels)

model=Sequential()
model.add(Embedding(
    input_dim=len(words)+2,
    output_dim=50,
    weights=[embedding_matrix],
    trainable=True
))
model.add(LSTM(128))
model.add(Dense(1, activation='sigmoid'))
model.compile(optimizer='sgd', loss='binary_crossentropy')
model.fit(X_train, np.array(labels), epochs=1)

test_data=pd.read_csv("yelp/test_en.txt",sep='\t')
test_data.drop(columns=['User'],inplace=True)
test_data['Tokens'] = test_data['Sentence'].apply(lambda a: word_tokenize(a))
test_sentences = test_data['Tokens'].values.tolist()
sequences_of_indices_test = []

for sentence_tokens in test_sentences:
    seq = []
    for word in sentence_tokens:
        index = word_to_index.get(word, 1)
        seq.append(index)
    sequences_of_indices_test.append(seq)


X_test = pad_sequences(
    sequences_of_indices_test,
    maxlen=mean_len,
)

y_pred_prob=model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)
test_data.head()

y_test=[1 if label=='negative' else 0 for label in test_data['Style']]

def evaluate_model(model_, x_test, Y_test):

    y_pred_probability = model_.predict(x_test)

    y_predictions = (y_pred_probability > 0.5).astype(int)
    metrics = {
        'accuracy': accuracy_score(Y_test, y_predictions),
        'precision': precision_score(Y_test, y_predictions),
        'recall': recall_score(Y_test, y_predictions),
        'f1_score': f1_score(Y_test, y_predictions)
    }
    return metrics


evaluate_model(model,X_test,y_test)

model = Sequential()
model.add(Embedding(
    input_dim=embedding_matrix.shape[0],
    output_dim=embedding_matrix.shape[1],
    weights=[embedding_matrix],
    trainable=True
))

model.add(LSTM(128))
model.add(Dense(1, activation='sigmoid'))

optimizer = Adam(learning_rate=0.02)
model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
    )

model.fit(X_train, np.array(labels), epochs=10)
evaluate_model(model,X_test,y_test)
model=Sequential()


model.add(Embedding(
        input_dim=len(word_to_index),
        output_dim=50,
        weights=[embedding_matrix],
        trainable=True
    ))

model.add(LSTM(256))
model.add(Dense(1, activation='sigmoid'))
optimizer = Adam(learning_rate=0.01)
model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
    )

model.fit(X_train, np.array(labels), epochs=5)
evaluate_model(model,X_test,y_test)