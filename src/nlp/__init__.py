import numpy as np
import math
from collections import Counter
from scipy.sparse import csr_array, csr_matrix, vstack
from sklearn.base import BaseEstimator, TransformerMixin

genres = ['arts', 'detective.fiction', 'linguistics', 'literature', 'politics', 'psychology', 'religions', 'biographies', 'history']


def bow_vectoriser_corpus(corpus, vocabulary):
    vocab_index = {word: idx for idx, word in enumerate(vocabulary)}
    vectors = []

    for doc in corpus:
        vector = [0 for _ in range(len(vocabulary))]
        for word in doc.split():
            idx = vocab_index.get(word)
            if idx is not None:
                vector[idx] += 1
        vectors.append(vector)

    return vectors


import numpy as np


def word2vec(tokenized, vocabulary, dim=50, window=2, lr=0.05, epochs=5):
    V = len(vocabulary)
    rng = np.random.default_rng(0)
    W_h = rng.uniform(-0.5 / dim, 0.5 / dim, (V, dim))   # input matrix  -> the embeddings
    W_o = rng.uniform(-0.5 / dim, 0.5 / dim, (dim, V))   # output matrix

    # words -> ids, dropping words that are not in the vocabulary
    ids_docs = [[vocabulary[t] for t in toks if t in vocabulary] for toks in tokenized]

    for epoch in range(epochs):
        total_loss, n = 0.0, 0
        for ids in ids_docs:                             
            for i, target in enumerate(ids):
                context = ids[max(0, i - window):i] + ids[i + 1:i + 1 + window]
                if not context:
                    continue
                H = W_h[context].mean(axis=0)            
                O = H @ W_o                               
                e = np.exp(O - O.max())
                Y = e / e.sum()                           
                total_loss += -np.log(Y[target]); n += 1
                dO = Y
                dO[target] -= 1                           
                dH = W_o @ dO
                W_o -= lr * np.outer(H, dO)
                np.subtract.at(W_h, context, lr * dH / len(context))
        print(f"  word2vec epoch {epoch + 1}/{epochs}  loss {total_loss / max(n, 1):.4f}")
    return W_h

class WordCount(BaseEstimator, TransformerMixin):
    def __init__(self, min_df, batch_size=20):
        self.min_df = min_df
        self.batch_size = batch_size

    def fit(self, docs, y=None):
        n_training = Counter()
        for d in docs:
            n_training.update(set(d.split()))
        self.vocabulary_ = sorted(t for t, c in n_training.items() if c >= self.min_df)
        return self

    def transform(self, docs):
        docs = list(docs)
        blocks = []
        for i in range(0, len(docs), self.batch_size):
            batch = docs[i:i + self.batch_size]
            vectorized = bow_vectoriser_corpus(batch, self.vocabulary_)
            blocks.append(csr_array(vectorized))
        return vstack(blocks, format='csr')

class TfidfProf(BaseEstimator, TransformerMixin):
    def __init__(self, min_df=2):
        self.min_df = min_df

    def fit(self, docs, y=None):
        tokenized = [d.split() for d in docs]
        N = len(tokenized)
        n_t = Counter()
        for toks in tokenized:
            n_t.update(set(toks))
        terms = sorted(t for t, c in n_t.items() if c >= self.min_df)
        self.vocabulary_ = {t: i for i, t in enumerate(terms)}
        self.idf_ = np.array([math.log(N / (n_t[t] + 1)) for t in terms])
        return self

    def transform(self, docs):
        rows, cols, vals = [], [], []
        for r, d in enumerate(docs):
            toks = d.split()
            n_d = len(toks)
            for t, n_td in Counter(toks).items():
                j = self.vocabulary_.get(t)
                if j is not None:
                    rows.append(r); cols.append(j)
                    vals.append((n_td / n_d) * self.idf_[j])
        return csr_matrix((vals, (rows, cols)), shape=(len(docs), len(self.vocabulary_)))

class W2VProf(BaseEstimator, TransformerMixin):
    def __init__(self, min_df=2, max_vocab=5000, dim=50, window=2, lr=0.05, epochs=5):
        self.min_df = min_df
        self.max_vocab = max_vocab
        self.dim = dim
        self.window = window
        self.lr = lr
        self.epochs = epochs

    def fit(self, docs, y=None):
        tokenized = [d.split() for d in docs]
        n_t = Counter()
        for toks in tokenized:
            n_t.update(set(toks))
        terms = sorted(t for t, c in n_t.most_common(self.max_vocab) if c >= self.min_df)
        self.vocabulary_ = {t: i for i, t in enumerate(terms)}
        self.vectors_ = word2vec(tokenized, self.vocabulary_,
                                 self.dim, self.window, self.lr, self.epochs)
        return self

    def transform(self, docs):
        X = np.zeros((len(docs), self.dim))
        for r, d in enumerate(docs):
            toks = d.split()
            n_d = len(toks)
            for t, n_td in Counter(toks).items():
                j = self.vocabulary_.get(t)
                if j is not None:
                    X[r] += (n_td / n_d) * self.vectors_[j]
        return X