"""
Hindi Tokenizer with Protected Word List
This wrapper ensures specific words are NEVER split, regardless of BPE rules
"""

from hindi_bpe_tokenizer import HindiBPETokenizer
from typing import List, Set
import re
import pickle


class HindiTokenizerWithProtectedWords(HindiBPETokenizer):
    """
    Extended tokenizer that protects specific words from being split
    """

    def __init__(self, vocab_size: int = 32000):
        super().__init__(vocab_size)
        self.protected_words = set()  # Words that should never be split
        self.protected_words_with_marker = {}  # Map word -> word</w>

    def add_protected_words(self, words: List[str]):
        """
        Add words that should be tokenized as single units

        Args:
            words: List of words to protect
        """
        for word in words:
            word = word.strip()
            if word:
                self.protected_words.add(word)
                word_with_marker = word + '</w>'
                self.protected_words_with_marker[word] = word_with_marker

                # Add to vocabulary if not present
                if word_with_marker not in self.vocab:
                    next_idx = max(self.vocab.values()) + 1 if self.vocab else 0
                    self.vocab[word_with_marker] = next_idx
                    print(f"Added '{word}' to vocabulary (ID: {next_idx})")

    def load_protected_words_from_file(self, filepath: str):
        """Load protected words from a text file (one word per line)"""
        words = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word and not word.startswith('#'):
                    words.append(word)

        self.add_protected_words(words)
        print(f"Loaded {len(words)} protected words from {filepath}")

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize with protected word check

        This method:
        1. First checks if words are in protected list
        2. If protected, keeps them as single tokens
        3. Otherwise, uses normal BPE tokenization
        """
        if not self.protected_words:
            # No protected words, use base tokenizer
            return super().tokenize(text)

        tokens = []
        words = self.word_tokenizer.findall(text)

        for word in words:
            word_with_marker = word + '</w>'

            # Check if this word should be protected
            if word in self.protected_words:
                # Keep as single token with end marker
                tokens.append(self.protected_words_with_marker[word])
            elif word_with_marker in self.vocab:
                # If full word exists in vocab, keep it intact
                tokens.append(word_with_marker)
            else:
                # Use normal BPE tokenization for this word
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

    def save(self, filepath: str):
        """Save tokenizer including protected words"""
        tokenizer_data = {
            'vocab': self.vocab,
            'merges': self.merges,
            'vocab_size': self.vocab_size,
            'special_tokens': self.special_tokens,
            'protected_words': list(self.protected_words)  # Save protected words
        }

        with open(filepath, 'wb') as f:
            pickle.dump(tokenizer_data, f)

        print(f"Tokenizer saved to {filepath}")
        print(f"  Vocabulary: {len(self.vocab):,}")
        print(f"  Protected words: {len(self.protected_words)}")

    def load(self, filepath: str):
        """Load tokenizer including protected words"""
        with open(filepath, 'rb') as f:
            tokenizer_data = pickle.load(f)

        self.vocab = tokenizer_data['vocab']
        self.merges = tokenizer_data['merges']
        self.vocab_size = tokenizer_data['vocab_size']
        self.special_tokens = tokenizer_data['special_tokens']

        # Load protected words if present
        if 'protected_words' in tokenizer_data:
            self.add_protected_words(tokenizer_data['protected_words'])

        print(f"Tokenizer loaded from {filepath}")
        print(f"  Vocabulary: {len(self.vocab):,}")
        print(f"  Protected words: {len(self.protected_words)}")


def create_protected_tokenizer(
    base_tokenizer_path: str,
    protected_words_file: str,
    output_path: str
):
    """
    Create a new tokenizer with protected words from existing tokenizer

    Args:
        base_tokenizer_path: Path to existing BPE tokenizer
        protected_words_file: Text file with words to protect (one per line)
        output_path: Where to save new tokenizer
    """
    print("=" * 70)
    print("CREATING TOKENIZER WITH PROTECTED WORDS")
    print("=" * 70)

    # Load base tokenizer data
    print(f"\nLoading base tokenizer: {base_tokenizer_path}")
    base_tokenizer = HindiBPETokenizer()
    base_tokenizer.load(base_tokenizer_path)

    # Create new protected tokenizer
    protected_tokenizer = HindiTokenizerWithProtectedWords()
    protected_tokenizer.vocab = base_tokenizer.vocab.copy()
    protected_tokenizer.merges = base_tokenizer.merges.copy()
    protected_tokenizer.vocab_size = base_tokenizer.vocab_size
    protected_tokenizer.special_tokens = base_tokenizer.special_tokens.copy()
    protected_tokenizer.byte_encoder = base_tokenizer.byte_encoder
    protected_tokenizer.byte_decoder = base_tokenizer.byte_decoder
    protected_tokenizer.word_tokenizer = base_tokenizer.word_tokenizer

    # Load protected words
    print(f"\nLoading protected words: {protected_words_file}")
    protected_tokenizer.load_protected_words_from_file(protected_words_file)

    # Save
    print(f"\nSaving protected tokenizer: {output_path}")
    protected_tokenizer.save(output_path)

    print("\n" + "=" * 70)
    print("COMPLETE!")
    print("=" * 70)

    return protected_tokenizer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='Create tokenizer with protected words'
    )
    parser.add_argument('--base-tokenizer', type=str, required=True,
                       help='Path to base tokenizer')
    parser.add_argument('--protected-words', type=str, required=True,
                       help='File with words to protect (one per line)')
    parser.add_argument('--output', type=str, required=True,
                       help='Output path for new tokenizer')
    parser.add_argument('--test-text', type=str, default=None,
                       help='Optional text to test')

    args = parser.parse_args()

    # Create protected tokenizer
    tokenizer = create_protected_tokenizer(
        base_tokenizer_path=args.base_tokenizer,
        protected_words_file=args.protected_words,
        output_path=args.output
    )

    # Test if requested
    if args.test_text:
        print("\n" + "=" * 70)
        print("TESTING")
        print("=" * 70)
        print(f"\nTest text: {args.test_text}")

        tokens = tokenizer.tokenize(args.test_text)
        print(f"\nTokens ({len(tokens)}): {tokens[:40]}")

        stats = tokenizer.get_stats(args.test_text)
        print(f"\nStats:")
        print(f"  Tokens: {stats['num_tokens']}")
        print(f"  Compression: {stats['compression_ratio']:.3f}")

    print("\n" + "=" * 70)
    print("USAGE:")
    print("=" * 70)
    print(f"\nfrom hindi_tokenizer_with_protected_words import HindiTokenizerWithProtectedWords")
    print(f"tokenizer = HindiTokenizerWithProtectedWords()")
    print(f"tokenizer.load('{args.output}')")
    print(f"tokens = tokenizer.encode('your text')")
