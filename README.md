# IMDB Review Preprocessing

A text preprocessing pipeline for the Large Movie Review Dataset — 50,000
labelled IMDB movie reviews taken from raw text through to a clean token stream
and a unigram frequency analysis.

Built with NLTK and pandas.

![Top 10 unigrams](chart.png)

## Contents

| File | Description |
|---|---|
| `Imdb_reviews.ipynb` | The full pipeline |
| `imdb_reviews_sample.csv` | 2,000-row sample so the notebook runs out of the box |
| `requirements.txt` | Dependencies |

## The pipeline

**1. Load** — 50,000 reviews, each with the reviewer's 1–10 star rating.

**2. Lowercase** — `Movie`, `movie` and `MOVIE` are the same word here. Skipping
this leaves three separate entries in the vocabulary.

**3. Remove stopwords, but keep `not`** — NLTK's default English list includes
`not`, which is a problem for sentiment: *"not good"* and *"good"* mean opposite
things, and dropping the negation collapses them into the same token stream.

```python
en_stopwords = stopwords.words('english')
en_stopwords.remove('not')
```

**4. Strip punctuation** — `[^\w\s]` matches anything that isn't a word
character or whitespace. It's replaced with a **space**, not deleted: deleting it
would turn `"movie.The"` into `moviethe`.

**5. Tokenize** — NLTK `word_tokenize` splits each review into a word list.

**6. Stem and lemmatize** — both, kept side by side to compare. The Porter
stemmer chops by rule and often produces non-words (`premiere` → `premier`,
`extremely` → `extrem`). The WordNet lemmatizer resolves to a real dictionary
form instead.

**7. Count unigrams** — flatten every review's token list into one stream with
`itertools.chain.from_iterable`, then build a frequency table.

## Results

**92,428 unique tokens** across the corpus. The most frequent:

| Token | Count |
|---|---|
| movie | 103,280 |
| film | 93,460 |
| s | 84,430 |
| not | 62,849 |
| one | 55,450 |

Three things stand out:

**`not` ranks fourth**, which justifies pulling it out of the stopword list. It's
one of the strongest sentiment signals available, and the default list throws it
away.

**`movie` and `film` dominate.** They appear in almost every review regardless of
whether it's positive or negative, so they carry very little discriminative
signal — good candidates for a domain-specific stopword list.

**A bare `s` sits at number three.** That's residue: stripping punctuation turns
`movie's` into `movie s`. A reminder that "cleaned" text usually still isn't.

## Two things worth knowing

**Never join tokens with an empty string.** `''.join(words)` fuses the entire
review into one unbroken string and the tokenizer has nothing left to split on —
tokens come out looking like `sawmoviepremieremtv`. Join with `' '`.

**Don't flatten with `sum(list_of_lists, [])`.** `+` on lists rebuilds the whole
list on every iteration, so runtime grows quadratically. On 50,000 reviews that's
roughly half an hour. `itertools.chain.from_iterable` streams instead of copying
and finishes in about a second.

## Setting up the environment

The notebook runs in a dedicated conda environment called `nlp_course_env`.
Five steps, explained below.

### Step 1 — Create the environment

```bash
conda create --name nlp_course_env python=3.11
```

This builds an isolated Python installation with its own site-packages
directory, so the pinned versions here can't collide with anything else on your
machine. NLP libraries are unusually sensitive to version drift — one project
upgrading NumPy can silently break another — which is why an isolated
environment matters more here than in most Python work.

Python **3.11** specifically: it's mature enough that every package below ships
prebuilt wheels for it, so nothing has to compile from source. Newer versions
often lag on wheel availability for the heavier libraries (torch, gensim), and
you end up waiting on a C compiler that may not be installed.

### Step 2 — Activate it

```bash
conda activate nlp_course_env
```

Your shell prompt should now be prefixed with `(nlp_course_env)`. Everything
after this point installs into that environment rather than your base Python.

You need to run this in every new terminal session before working on the
project. Forgetting it is the single most common cause of "I installed it but
Python says it isn't there."

### Step 3 — Install the packages

```bash
pip install "numpy<2.0" nltk==3.9.1 pandas==2.2.3 matplotlib==3.10.0 \
  spacy==3.8.3 textblob==0.18.0.post0 vaderSentiment==3.3.2 \
  transformers==4.47.1 scikit-learn==1.6.0 gensim==4.3.3 seaborn==0.13.2 \
  torch==2.5.1 ipywidgets==8.1.5 chardet ipykernel jupyterlab notebook
```

**Why `"numpy<2.0"` comes first and is pinned.** NumPy 2.0 changed its C API in
a way that isn't backward compatible. Any package compiled against NumPy 1.x —
gensim and older spaCy builds among them — will import and then crash with
`_ARRAY_API not found` or a `numpy.dtype size changed` error. Installing the
constraint first means pip resolves everything else around NumPy 1.x rather
than pulling in 2.x and breaking things later. The quotes stop your shell from
interpreting `<` as a redirect.

**Why every version is pinned.** These libraries move fast and break each other
— transformers depends on specific torch behaviour, gensim on specific NumPy
internals. Pinning means this environment builds identically on any machine,
today or in six months. Without pins, `pip install spacy` in a year's time gives
you a different resolution and possibly a different set of bugs.

What each package does:

| Package | Role |
|---|---|
| `nltk` | Tokenizing, stopwords, stemming, lemmatizing — the pipeline in this notebook |
| `pandas` | The DataFrame holding reviews and every intermediate column |
| `matplotlib` / `seaborn` | Plotting; seaborn adds statistical chart types on top |
| `spacy` | Industrial-strength NLP — POS tagging, named entities, dependency parsing |
| `textblob` / `vaderSentiment` | Rule-based sentiment scoring, useful as a baseline before training anything |
| `transformers` | Hugging Face — pretrained BERT-family models |
| `torch` | The deep learning backend transformers runs on |
| `scikit-learn` | TF-IDF vectorization and classical classifiers |
| `gensim` | Word2Vec, topic modelling |
| `chardet` | Detects text file encoding, for when a CSV isn't UTF-8 |
| `ipywidgets` | Interactive widgets and progress bars in notebooks |
| `ipykernel` | Lets this environment register as a Jupyter kernel (see step 5) |
| `jupyterlab` / `notebook` | The notebook interface itself |

### Step 4 — Download a language model

```bash
python -m spacy download en_core_web_sm
```

Installing spaCy gives you the *library* but no *models* — the code that knows
how to parse English is a separate download. `en_core_web_sm` is the small
English pipeline (~12 MB): tokenizer, POS tagger, dependency parser, and named
entity recognizer, trained on web text.

Without this, `spacy.load("en_core_web_sm")` raises `OSError: Can't find model`.
The `sm` suffix means small — `md` and `lg` also exist and include word vectors,
at 40 MB and 560 MB respectively.

### Step 5 — Register the environment with Jupyter

```bash
python -m ipykernel install --user --name=nlp_course_env
```

This is the step people skip, and it produces the most confusing failure.

Jupyter and the kernel it runs your code in are separate things. Without this
command, launching Jupyter shows only the default Python kernel — so your
notebook executes in your *base* environment, where none of the packages above
exist, and every import fails even though you just installed them.

This registers `nlp_course_env` as a selectable kernel. After running it, open
the notebook and check the top-right corner reads **Python (nlp_course_env)**.
If it doesn't, click it and pick that kernel from the list.

### Verify it worked

```bash
python -c "import nltk, pandas, numpy; print(nltk.__version__, pandas.__version__, numpy.__version__)"
```

Expect `3.9.1 2.2.3` and a NumPy version starting with `1.`. If NumPy reads
`2.x`, something pulled in the newer version — reinstall with
`pip install "numpy<2.0" --force-reinstall`.

## Running the notebook

```bash
conda activate nlp_course_env
jupyter lab
```

Open `Imdb_reviews.ipynb` and run all cells.

The first cell downloads the NLTK resources it needs (`punkt`, `stopwords`,
`wordnet`, `omw-1.4`). On newer NLTK versions you may also need `punkt_tab` —
the resource was renamed.

The notebook reads a file called `imdb_reviews.csv`. Rename the included sample
to that, or point the `read_csv` call at the full dataset.

## Getting the full dataset

The complete 50,000-review CSV is ~62 MB, too large to keep in this repository.
To rebuild it, download the
[Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) and
combine the `train/pos`, `train/neg`, `test/pos` and `test/neg` folders into a
two-column CSV (`Review`, `Rating`). Each filename follows the pattern
`id_rating.txt`, so the star rating comes from the filename rather than the file
contents.

By dataset design, negative reviews score 4/10 or below and positive reviews
score 7/10 or above — neutral 5–6 reviews were never included.

## Next steps

- [ ] Add `movie`, `film` and similar to a domain stopword list
- [ ] Drop single-character tokens
- [ ] Bigram and trigram analysis
- [ ] TF-IDF vectorization
- [ ] A baseline sentiment classifier, to measure what the preprocessing is worth

## Credits

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011).
[*Learning Word Vectors for Sentiment Analysis.*](https://ai.stanford.edu/~amaas/data/sentiment/)
Proceedings of the 49th Annual Meeting of the Association for Computational
Linguistics.
