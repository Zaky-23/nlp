import re
import unicodedata
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import joblib
import numpy as np
import nltk
from nltk.corpus import stopwords

from nlp import WordCount, TfidfProf, bow_vectoriser_corpus

MODEL_PATH = Path(__file__).with_name("model.joblib")
TOP_K = 5              
MIN_SENT_WORDS = 5      
REMOVE_STOPWORDS = False
SHORT_TEXT_WORDS = 200  

DIACRITICS = re.compile(r'[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]')
NON_ARABIC = re.compile(r'[^\u0621-\u063A\u0641-\u064A\s]')
ELONGATION = re.compile(r'(.)\1{2,}')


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


def preprocess_text(text: str) -> tuple[str, int]:
    sentences = []
    for line in text.splitlines():
        line = unicodedata.normalize('NFKC', line)
        sentences.extend(re.split(r'[.!?؟…]+', line))

    kept = []
    for sentence in sentences:
        sentence = clean_text(sentence)
        if len(sentence.split()) < MIN_SENT_WORDS:
            continue
        tokens = [t for t in sentence.split() if 2 <= len(t) <= 16]
        if REMOVE_STOPWORDS:
            tokens = [t for t in tokens if not is_stopword(t)]
        if tokens:
            kept.append(' '.join(tokens))
    return '\n'.join(kept), len(kept)

def predict_scores(model, doc: str) -> np.ndarray:
    if hasattr(model, 'predict_proba'):
        return model.predict_proba([doc])[0]
    if hasattr(model, 'decision_function'):
        d = np.atleast_1d(model.decision_function([doc])[0]).astype(float)
        if d.size == 1:                      
            d = np.array([-d[0], d[0]])
        e = np.exp(d - d.max())
        return e / e.sum()
    scores = np.zeros(len(model.classes_))
    scores[list(model.classes_).index(model.predict([doc])[0])] = 1.0
    return scores


CREAM = "#F5E2AB"     
LAVENDER = "#AA87AF"  
PURPLE = "#66547C"     
DARK = "#463A5D"     


def apply_theme(root: tk.Tk):
    root.configure(bg=DARK)
    st = ttk.Style(root)
    st.theme_use("clam")

    st.configure(".", background=DARK, foreground=CREAM, bordercolor=LAVENDER,
                 font=("Segoe UI", 10))
    st.configure("TFrame", background=DARK)
    st.configure("TLabel", background=DARK, foreground=CREAM)
    st.configure("Muted.TLabel", background=DARK, foreground=LAVENDER)

    st.configure("Card.TFrame", background=PURPLE)
    st.configure("Card.TLabel", background=PURPLE, foreground=CREAM)
    st.configure("CardTitle.TLabel", background=PURPLE, foreground=CREAM,
                 font=("Segoe UI", 10, "bold"))
    st.configure("Big.TLabel", background=PURPLE, foreground=CREAM,
                 font=("Segoe UI", 24, "bold"))

    st.configure("TButton", background=PURPLE, foreground=CREAM, bordercolor=LAVENDER,
                 focuscolor=PURPLE, padding=(14, 7), relief="flat")
    st.map("TButton",
           background=[("active", LAVENDER), ("pressed", LAVENDER)],
           foreground=[("active", DARK), ("pressed", DARK)])
    st.configure("Accent.TButton", background=CREAM, foreground=DARK,
                 focuscolor=CREAM, font=("Segoe UI", 10, "bold"))
    st.map("Accent.TButton",
           background=[("active", LAVENDER), ("pressed", LAVENDER)],
           foreground=[("active", DARK), ("pressed", DARK)])

    st.configure("Genre.Horizontal.TProgressbar", troughcolor=DARK, background=CREAM,
                 bordercolor=PURPLE, lightcolor=CREAM, darkcolor=CREAM, thickness=14)

    st.configure("Vertical.TScrollbar", background=LAVENDER, troughcolor=DARK,
                 bordercolor=DARK, arrowcolor=DARK, lightcolor=LAVENDER, darkcolor=LAVENDER)
    st.map("Vertical.TScrollbar", background=[("active", CREAM)])


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Arabic Book Genre Classifier")
        self.geometry("920x700")
        self.minsize(720, 580)
        self.model = None

        apply_theme(self)
        self._build_widgets()
        self.bind("<Control-Return>", lambda e: self.classify())

        if MODEL_PATH.exists():
            self.load_model(MODEL_PATH)

    def _build_widgets(self):
        root = ttk.Frame(self, padding=16)
        root.pack(fill="both", expand=True)
        root.rowconfigure(2, weight=1)
        root.columnconfigure(0, weight=1)

        bar = ttk.Frame(root)
        bar.grid(row=0, column=0, sticky="ew")
        self.model_label = ttk.Label(bar, text="No model loaded", foreground=LAVENDER)
        self.model_label.pack(side="left")
        ttk.Button(bar, text="Load model…", command=self.pick_model).pack(side="right")

        ttk.Label(root, text="Paste Arabic text (or open a .txt file):").grid(
            row=1, column=0, sticky="w", pady=(14, 6))
        
        box = ttk.Frame(root)
        box.grid(row=2, column=0, sticky="nsew")
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        self.text = tk.Text(
            box, wrap="word", font=("Arial", 14), undo=True, height=10,
            bg=CREAM, fg=DARK, insertbackground=DARK,
            selectbackground=LAVENDER, selectforeground=DARK,
            relief="flat", padx=12, pady=10,
            highlightthickness=2, highlightbackground=LAVENDER, highlightcolor=CREAM)
        self.text.tag_configure("rtl", justify="right")
        self.text.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(box, command=self.text.yview)
        scroll.grid(row=0, column=1, sticky="ns", padx=(6, 0))
        self.text.configure(yscrollcommand=scroll.set)
        self.text.bind("<KeyRelease>", lambda e: self._apply_rtl())

        btns = ttk.Frame(root)
        btns.grid(row=3, column=0, sticky="ew", pady=14)
        ttk.Button(btns, text="Open file…", command=self.open_file).pack(side="left")
        ttk.Button(btns, text="Clear", command=self.clear).pack(side="left", padx=8)
        ttk.Button(btns, text="Classify  (Ctrl+Enter)", style="Accent.TButton",
                   command=self.classify).pack(side="right")

        card = ttk.Frame(root, style="Card.TFrame", padding=16)
        card.grid(row=4, column=0, sticky="ew")
        card.columnconfigure(0, weight=1)
        ttk.Label(card, text="RESULT", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
        self.prediction = ttk.Label(card, text="—", style="Big.TLabel")
        self.prediction.grid(row=1, column=0, sticky="w", pady=(2, 0))
        self.bars = ttk.Frame(card, style="Card.TFrame")
        self.bars.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.bars.columnconfigure(1, weight=1)

        self.status = ttk.Label(root, text="Ready", style="Muted.TLabel")
        self.status.grid(row=5, column=0, sticky="w", pady=(10, 0))

    def _apply_rtl(self):
        self.text.tag_add("rtl", "1.0", "end")

    def set_status(self, msg: str):
        self.status.config(text=msg)

    def pick_model(self):
        path = filedialog.askopenfilename(
            title="Select model", filetypes=[("Joblib / pickle", "*.joblib *.pkl"), ("All", "*.*")])
        if path:
            self.load_model(Path(path))

    def load_model(self, path: Path):
        try:
            self.model = joblib.load(path)
            n = len(self.model.classes_)
        except Exception as exc:
            self.model = None
            self.model_label.config(text="No model loaded", foreground=LAVENDER)
            hint = ""
            if isinstance(exc, (AttributeError, ModuleNotFoundError)):
                hint = ("\n\nThe model probably uses a custom class that the UI cannot find. "
                        "Add it to representations.py and import it in this file.")
            messagebox.showerror("Could not load model", f"{exc}{hint}")
            return
        self.model_label.config(text=f"Model: {path.name}  ({n} genres)", foreground=CREAM)

    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("Text files", "*.txt"), ("All", "*.*")])
        if not path:
            return
        content = Path(path).read_text(encoding="utf-8", errors="replace")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", content)
        self._apply_rtl()
        self.set_status(f"Loaded {Path(path).name}")

    def clear(self):
        self.text.delete("1.0", "end")
        self.prediction.config(text="—")
        for w in self.bars.winfo_children():
            w.destroy()
        self.set_status("Ready")

    def classify(self):
        if self.model is None:
            messagebox.showwarning("No model", "Load a model first.")
            return
        raw = self.text.get("1.0", "end").strip()
        if not raw:
            messagebox.showinfo("Empty", "Paste or open some Arabic text first.")
            return

        doc, n_sent = preprocess_text(raw)
        if not doc:
            messagebox.showinfo(
                "Not enough text",
                f"No usable sentences found. Sentences need at least {MIN_SENT_WORDS} Arabic words.")
            return

        try:
            scores = predict_scores(self.model, doc)
        except Exception as exc:
            messagebox.showerror("Prediction failed", str(exc))
            return

        classes = list(self.model.classes_)
        order = np.argsort(scores)[::-1][:TOP_K]
        self.prediction.config(text=str(classes[order[0]]))

        for w in self.bars.winfo_children():
            w.destroy()
        for row, idx in enumerate(order):
            ttk.Label(self.bars, text=str(classes[idx]), width=18, style="Card.TLabel").grid(
                row=row, column=0, sticky="w")
            ttk.Progressbar(self.bars, maximum=100, value=scores[idx] * 100,
                            style="Genre.Horizontal.TProgressbar").grid(
                row=row, column=1, sticky="ew", padx=10, pady=3)
            ttk.Label(self.bars, text=f"{scores[idx]:.1%}", width=7, anchor="e",
                      style="Card.TLabel").grid(row=row, column=2)

        n_words = len(doc.split())
        note = "  |  short text: the result is less reliable" if n_words < SHORT_TEXT_WORDS else ""
        self.set_status(f"Used {n_sent} sentence(s), {n_words} word(s) after cleaning{note}")


App().mainloop()