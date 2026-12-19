import random
import re
import unicodedata
from pathlib import Path
 
import nltk
from nltk.corpus import stopwords
 
MIN_SENT_WORDS = 5
REMOVE_FRACTION = 0.5
SEED = 42              
 
DIACRITICS = re.compile(r'[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]')
NON_ARABIC = re.compile(r'[^\u0621-\u063A\u0641-\u064A\s]')
ELONGATION = re.compile(r'(.)\1{2,}')
 
 
def read_book_as_lines(book_path) -> list[str]:
    with open(book_path, 'r', encoding='utf-8') as f:
        return f.read().splitlines()
 
 
def split_sentences(book_lines: list[str]) -> list[str]:
    sentences = []
    for line in book_lines:
        line = unicodedata.normalize('NFKC', line)
        sentences.extend(re.split(r'[.!?؟…]+', line))
    return sentences
 
 
def normalize_letters(text: str) -> str:
    text = re.sub(r'[آإأٱ]', 'ا', text)
    return text.replace('ى', 'ي')
 
 
def clean_text(text: str) -> str:
    text = unicodedata.normalize('NFKC', text)
    text = DIACRITICS.sub('', text)
    text = NON_ARABIC.sub(' ', text)
    text = ELONGATION.sub(r'\1', text)
    return ' '.join(normalize_letters(text).split())
 
 
try:
    _sw = stopwords.words('arabic')
except LookupError:
    nltk.download('stopwords', quiet=True)
    _sw = stopwords.words('arabic')
 
NEGATIONS = {clean_text(w) for w in ['لا', 'لم', 'لن', 'ليس', 'ما']}
ARABIC_STOPWORDS = {clean_text(w) for w in _sw} - NEGATIONS - {''}
CLITICS = 'وفبكل'
 
 
def is_stopword(token: str) -> bool:
    if token in ARABIC_STOPWORDS:
        return True
    return len(token) > 2 and token[0] in CLITICS and token[1:] in ARABIC_STOPWORDS
 
 
def process_lines(book_lines: list[str]) -> list[list[str]]:
    result = []
    for sentence in split_sentences(book_lines):
        sentence = clean_text(sentence)
        if len(sentence.split()) < MIN_SENT_WORDS:
            continue
        tokens = [t for t in sentence.split() if 2 <= len(t) <= 16]
        tokens = [t for t in tokens if not is_stopword(t)]
        if tokens:
            result.append(tokens)
    return result
 
 
def process_book(book_path) -> list[list[str]]:
    return process_lines(read_book_as_lines(book_path))
 
 
def remove_words(sentences, words, fraction, rng):
    out = [[w for w in s if not (w in words and rng.random() < fraction)] for s in sentences]
    return [s for s in out if s]
 
 
def load_frequent_words(path) -> set:
    path = Path(path)
    return set(path.read_text(encoding='utf-8').split()) if path.exists() else set()
 
 
def preprocess_text(text: str, frequent_words=None) -> tuple[str, int]:
    sentences = process_lines(text.splitlines())
    if frequent_words:
        sentences = remove_words(sentences, frequent_words, REMOVE_FRACTION, random.Random(SEED))
    return '\n'.join(' '.join(s) for s in sentences), len(sentences)