import re

def clean_text(text):
    text = re.sub(r'[^\w\s]', ' ', text.lower())
    return re.sub(r'\s+', ' ', text.strip())

def subword_tokenize(text, subword_size=3):
    """Break text into subword tokens"""
    clean = clean_text(text).replace(' ', '▁')  # Use special space token
    subwords = []
    
    for i in range(len(clean) - subword_size + 1):
        subwords.append(clean[i:i + subword_size])
    
    return subwords

def subword_to_vectors(text, subword_size=3):
    """Convert text to subword vectors"""
    subwords = subword_tokenize(text, subword_size)
    
    # Build vocab and convert to numbers
    vocab = {}
    vectors = []
    
    for subword in subwords:
        if subword not in vocab:
            vocab[subword] = len(vocab)
        vectors.append(vocab[subword])
    
    return vectors, vocab, subwords