import regex as re
from collections import defaultdict, Counter
import json
import pickle
from typing import List, Dict, Tuple, Optional
import numpy as np

class HindiBPETokenizer:
    """
    Custom Byte Pair Encoding (BPE) tokenizer for Hindi language
    with optimized compression ratio and vocabulary management
    """
    
    def __init__(self, vocab_size: int = 32000):
        self.vocab_size = vocab_size
        self.word_tokenizer = re.compile(self._get_hindi_regex())
        self.vocab = {}
        self.merges = []
        self.special_tokens = {
            '<pad>': 0,
            '<unk>': 1,
            '<s>': 2,
            '</s>': 3,
            '<mask>': 4
        }
        self.byte_encoder = self._bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        
    def _get_hindi_regex(self) -> str:
        """
        Regex pattern optimized for Hindi text tokenization
        Handles Devanagari script, numbers, punctuation, and mixed content
        """
        patterns = [
            # Hindi/Devanagari characters and words
            r'[\u0900-\u097F]+',  # Devanagari main block
            r'[\u0980-\u09FF]+',  # Bengali (sometimes mixed)
            r'[\u0A00-\u0A7F]+',  # Gurmukhi (sometimes mixed)
            
            # Numbers (both Devanagari and Arabic)
            r'[\u0966-\u096F]+',  # Devanagari digits
            r'\d+',               # Arabic digits
            
            # Common punctuation in Hindi text
            r'[।॥॰ॐ]',          # Hindi-specific punctuation
            
            # English words that might appear
            r"[a-zA-Z]+(?:[''][a-zA-Z]+)?",
            
            # Whitespace
            r'\s+',
            
            # Other punctuation
            r'[^\s\u0900-\u097F\u0966-\u096F\w]+',
        ]
        
        return '|'.join(patterns)
    
    def _bytes_to_unicode(self) -> Dict[int, str]:
        """
        Create a mapping from bytes to unicode characters for encoding
        """
        bs = list(range(ord("!"), ord("~")+1)) + \
             list(range(ord("¡"), ord("¬")+1)) + \
             list(range(ord("®"), ord("ÿ")+1))
        cs = bs[:]
        n = 0
        for b in range(2**8):
            if b not in bs:
                bs.append(b)
                cs.append(2**8+n)
                n += 1
        cs = [chr(n) for n in cs]
        return dict(zip(bs, cs))
    
    def _get_word_frequencies(self, texts: List[str]) -> Dict[str, int]:
        """
        Extract word frequencies from training texts
        """
        word_freqs = defaultdict(int)
        
        for text in texts:
            words = self.word_tokenizer.findall(text)
            for word in words:
                word_freqs[word] += 1
        
        return dict(word_freqs)
    
    def _compute_pair_frequencies(self, word_freqs: Dict[str, int]) -> Dict[Tuple[str, str], int]:
        """
        Compute frequencies of adjacent character pairs
        """
        pair_freqs = defaultdict(int)
        
        for word, freq in word_freqs.items():
            word_tokens = word.split()
            for i in range(len(word_tokens) - 1):
                pair = (word_tokens[i], word_tokens[i + 1])
                pair_freqs[pair] += freq
        
        return dict(pair_freqs)
    
    def _merge_pair(self, pair: Tuple[str, str], word_freqs: Dict[str, int]) -> Dict[str, int]:
        """
        Merge the most frequent pair in the vocabulary
        """
        new_word_freqs = {}
        bigram = ' '.join(pair)
        replacement = ''.join(pair)
        
        for word, freq in word_freqs.items():
            new_word = word.replace(bigram, replacement)
            new_word_freqs[new_word] = freq
        
        return new_word_freqs
    
    def train(self, texts: List[str], min_frequency: int = 2):
        """
        Train the BPE tokenizer on Hindi texts
        """
        print("Starting training process...")
        
        # Get initial word frequencies
        word_freqs = self._get_word_frequencies(texts)
        
        # Filter by minimum frequency for efficiency
        word_freqs = {word: freq for word, freq in word_freqs.items() 
                      if freq >= min_frequency}
        
        # Split words into characters
        word_freqs_split = {}
        for word, freq in word_freqs.items():
            # Convert to byte representation
            word_bytes = ' '.join(word) + ' </w>'
            word_freqs_split[word_bytes] = freq
        
        # Initialize vocabulary with characters
        vocab = defaultdict(int)
        for word, freq in word_freqs_split.items():
            for token in word.split():
                vocab[token] += freq
        
        # Add special tokens
        for token, idx in self.special_tokens.items():
            vocab[token] = float('inf')  # Ensure special tokens are always included
        
        # Perform BPE merges
        num_merges = self.vocab_size - len(vocab)
        
        for i in range(num_merges):
            if i % 100 == 0:
                print(f"Merge {i}/{num_merges} - Vocabulary size: {len(vocab)}")
            
            # Compute pair frequencies
            pair_freqs = self._compute_pair_frequencies(word_freqs_split)
            
            if not pair_freqs:
                break
            
            # Find most frequent pair
            most_frequent_pair = max(pair_freqs, key=pair_freqs.get)
            
            # Merge the pair
            word_freqs_split = self._merge_pair(most_frequent_pair, word_freqs_split)
            
            # Update vocabulary
            merged_token = ''.join(most_frequent_pair)
            vocab[merged_token] = pair_freqs[most_frequent_pair]
            
            # Store merge rule
            self.merges.append(most_frequent_pair)
        
        # Create final vocabulary with indices
        sorted_vocab = sorted(vocab.items(), key=lambda x: x[1], reverse=True)
        self.vocab = {token: idx for idx, (token, _) in enumerate(sorted_vocab)}
        
        print(f"Training complete! Vocabulary size: {len(self.vocab)}")
        
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize input text into subword tokens
        """
        tokens = []
        words = self.word_tokenizer.findall(text)
        
        for word in words:
            word_with_marker = word + '</w>'

            # If the full word already exists in vocab, keep it intact
            if word_with_marker in self.vocab:
                tokens.append(word_with_marker)
                continue

            # Convert word to characters with end-of-word marker
            word_tokens = list(word) + ['</w>']
            
            # Apply merge rules
            for merge_pair in self.merges:
                i = 0
                while i < len(word_tokens) - 1:
                    if (word_tokens[i], word_tokens[i + 1]) == merge_pair:
                        word_tokens[i:i+2] = [''.join(merge_pair)]
                    else:
                        i += 1
            
            tokens.extend(word_tokens)
        
        return tokens
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text into token IDs
        """
        tokens = self.tokenize(text)
        token_ids = []
        
        for token in tokens:
            if token in self.vocab:
                token_ids.append(self.vocab[token])
            else:
                token_ids.append(self.vocab.get('<unk>', 1))
        
        return token_ids
    
    def decode(self, token_ids: List[int]) -> str:
        """
        Decode token IDs back to text
        """
        inverse_vocab = {idx: token for token, idx in self.vocab.items()}
        tokens = [inverse_vocab.get(idx, '<unk>') for idx in token_ids]
        
        # Join tokens and remove end-of-word markers
        text = ''.join(tokens)
        text = text.replace('</w>', ' ')
        text = text.replace('<unk>', '')
        
        return text.strip()
    
    def compute_compression_ratio(self, text: str) -> float:
        """
        Calculate compression ratio (original bytes / encoded tokens)
        """
        original_bytes = len(text.encode('utf-8'))
        token_ids = self.encode(text)
        num_tokens = len(token_ids)
        
        if num_tokens == 0:
            return 0
        
        return original_bytes / num_tokens
    
    def get_stats(self, text: str) -> Dict:
        """
        Get tokenization statistics for given text
        """
        tokens = self.tokenize(text)
        token_ids = self.encode(text)
        compression_ratio = self.compute_compression_ratio(text)
        
        # Count unique tokens
        unique_tokens = len(set(tokens))
        
        # Get token frequency distribution
        token_freq = Counter(tokens)
        
        return {
            'text_length': len(text),
            'num_tokens': len(tokens),
            'num_unique_tokens': unique_tokens,
            'compression_ratio': compression_ratio,
            'avg_token_length': sum(len(t) for t in tokens) / len(tokens) if tokens else 0,
            'most_common_tokens': token_freq.most_common(10),
            'vocab_size': len(self.vocab),
            'encoded_length': len(token_ids)
        }
    
    def save(self, filepath: str):
        """
        Save tokenizer to file
        """
        tokenizer_data = {
            'vocab': self.vocab,
            'merges': self.merges,
            'vocab_size': self.vocab_size,
            'special_tokens': self.special_tokens
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(tokenizer_data, f)
        
        print(f"Tokenizer saved to {filepath}")
    
    def load(self, filepath: str):
        """
        Load tokenizer from file
        """
        with open(filepath, 'rb') as f:
            tokenizer_data = pickle.load(f)
        
        self.vocab = tokenizer_data['vocab']
        self.merges = tokenizer_data['merges']
        self.vocab_size = tokenizer_data['vocab_size']
        self.special_tokens = tokenizer_data['special_tokens']
        
        print(f"Tokenizer loaded from {filepath}")

def generate_sample_hindi_corpus() -> List[str]:
    """
    Generate sample Hindi corpus for training
    """
    corpus = [
        "नमस्ते, मेरा नाम राज है।",
        "आज मौसम बहुत अच्छा है।",
        "मैं हिंदी सीख रहा हूं।",
        "भारत एक विविध संस्कृति वाला देश है।",
        "कृत्रिम बुद्धिमत्ता भविष्य की तकनीक है।",
        "हिंदी भारत की राजभाषा है।",
        "मुझे किताबें पढ़ना पसंद है।",
        "आज का दिन शुभ है।",
        "प्रौद्योगिकी तेजी से विकसित हो रही है।",
        "शिक्षा जीवन का आधार है।",
        "स्वास्थ्य ही धन है।",
        "पर्यावरण संरक्षण आवश्यक है।",
        "डिजिटल इंडिया एक महत्वपूर्ण पहल है।",
        "योग और ध्यान मन को शांत करते हैं।",
        "संस्कृत भाषा का इतिहास पुराना है।",
        "वैज्ञानिक अनुसंधान प्रगति का मार्ग है।",
        "कंप्यूटर आधुनिक युग का साधन है।",
        "इंटरनेट ने दुनिया को जोड़ा है।",
        "मोबाइल फोन संचार का माध्यम है।",
        "सोशल मीडिया का प्रभाव बढ़ रहा है।"
    ]
    
    # Duplicate and vary the corpus to create more training data
    extended_corpus = []
    for text in corpus:
        extended_corpus.append(text)
        # Add variations
        extended_corpus.append(text.upper())
        extended_corpus.append(text + " " + text)
        extended_corpus.append(text.replace("।", "!"))
    
    return extended_corpus * 10  # Repeat to get more data
