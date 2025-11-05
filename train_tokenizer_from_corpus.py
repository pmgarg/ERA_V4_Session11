"""
Enhanced Training Script for Hindi BPE Tokenizer using Wikipedia Corpus
This script trains the tokenizer on extracted Wikipedia text to achieve
a high vocabulary size and good compression ratio.
"""

import os
import json
from hindi_bpe_tokenizer import HindiBPETokenizer
from typing import List
import random

def load_corpus_from_file(corpus_file: str, sample_size: int = None) -> List[str]:
    """
    Load training corpus from file

    Args:
        corpus_file: Path to the corpus text file
        sample_size: Optional limit on number of sentences to use

    Returns:
        List of text samples
    """
    print(f"Loading corpus from: {corpus_file}")

    if not os.path.exists(corpus_file):
        raise FileNotFoundError(f"Corpus file not found: {corpus_file}")

    texts = []

    with open(corpus_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:  # Skip empty lines
                texts.append(line)

            if i % 10000 == 0 and i > 0:
                print(f"Loaded {i} lines...")

            if sample_size and len(texts) >= sample_size:
                break

    print(f"Loaded {len(texts)} text samples")

    # Shuffle for better training diversity
    random.shuffle(texts)

    return texts


def analyze_corpus(texts: List[str]) -> dict:
    """
    Analyze corpus statistics
    """
    total_chars = sum(len(text) for text in texts)
    total_words = sum(len(text.split()) for text in texts)

    # Character distribution
    char_freq = {}
    for text in texts[:1000]:  # Sample for efficiency
        for char in text:
            char_freq[char] = char_freq.get(char, 0) + 1

    unique_chars = len(char_freq)

    stats = {
        'num_texts': len(texts),
        'total_characters': total_chars,
        'total_words': total_words,
        'avg_text_length': total_chars / len(texts) if texts else 0,
        'avg_words_per_text': total_words / len(texts) if texts else 0,
        'unique_characters': unique_chars,
        'most_common_chars': sorted(char_freq.items(), key=lambda x: x[1], reverse=True)[:20]
    }

    return stats


def train_tokenizer_from_corpus(
    corpus_file: str,
    vocab_size: int = 32000,
    sample_size: int = None,
    min_frequency: int = 2,
    output_path: str = "hindi_tokenizer_wiki.pkl"
):
    """
    Train tokenizer on Wikipedia corpus

    Args:
        corpus_file: Path to the corpus text file
        vocab_size: Target vocabulary size
        sample_size: Optional limit on training samples
        min_frequency: Minimum frequency for tokens
        output_path: Where to save the trained tokenizer
    """

    print("=" * 70)
    print(f"Training Hindi BPE Tokenizer")
    print(f"Target vocabulary size: {vocab_size}")
    print("=" * 70)

    # Load corpus
    texts = load_corpus_from_file(corpus_file, sample_size=sample_size)

    if len(texts) == 0:
        raise ValueError("No texts loaded from corpus file")

    # Analyze corpus
    print("\n--- Corpus Statistics ---")
    stats = analyze_corpus(texts)
    print(f"Number of texts: {stats['num_texts']:,}")
    print(f"Total characters: {stats['total_characters']:,}")
    print(f"Total words: {stats['total_words']:,}")
    print(f"Average text length: {stats['avg_text_length']:.1f} characters")
    print(f"Average words per text: {stats['avg_words_per_text']:.1f}")
    print(f"Unique characters: {stats['unique_characters']}")

    # Initialize tokenizer
    print(f"\n--- Initializing Tokenizer (vocab_size={vocab_size}) ---")
    tokenizer = HindiBPETokenizer(vocab_size=vocab_size)

    # Train
    print(f"\n--- Training on {len(texts)} samples ---")
    print("This may take a while depending on corpus size and vocab size...")
    tokenizer.train(texts, min_frequency=min_frequency)

    # Validation
    print("\n--- Validation ---")
    test_texts = [
        "नमस्ते, मेरा नाम राहुल है और मैं एक सॉफ्टवेयर इंजीनियर हूं।",
        "कृत्रिम बुद्धिमत्ता और मशीन लर्निंग भविष्य की तकनीकें हैं।",
        "भारत की संस्कृति विविधता में एकता का प्रतीक है।",
        "विज्ञान और प्रौद्योगिकी में प्रगति होनी चाहिए।",
        "शिक्षा जीवन का सबसे महत्वपूर्ण हिस्सा है।"
    ]

    total_compression = 0
    print("\nTest Results:")
    print("-" * 70)

    for i, text in enumerate(test_texts, 1):
        stats = tokenizer.get_stats(text)
        compression = stats['compression_ratio']
        total_compression += compression

        print(f"\nTest {i}:")
        print(f"Text: {text[:60]}{'...' if len(text) > 60 else ''}")
        print(f"Tokens: {stats['num_tokens']}")
        print(f"Unique tokens: {stats['num_unique_tokens']}")
        print(f"Compression ratio: {compression:.3f}")

    avg_compression = total_compression / len(test_texts)

    print("\n" + "=" * 70)
    print(f"FINAL STATISTICS")
    print("=" * 70)
    print(f"Vocabulary size: {len(tokenizer.vocab):,}")
    print(f"Number of merges: {len(tokenizer.merges):,}")
    print(f"Average compression ratio: {avg_compression:.3f}")

    if avg_compression >= 3.0:
        print("✓ Compression ratio target (3.0+) achieved!")
    else:
        print(f"✗ Compression ratio below target (current: {avg_compression:.3f}, target: 3.0)")
        print("  Consider training with more data or higher vocab_size")

    # Save tokenizer
    print(f"\n--- Saving Tokenizer ---")
    tokenizer.save(output_path)
    print(f"Tokenizer saved to: {output_path}")

    # Save vocabulary to JSON for inspection
    vocab_json_path = output_path.replace('.pkl', '_vocab.json')
    with open(vocab_json_path, 'w', encoding='utf-8') as f:
        # Sort by frequency (index)
        vocab_sorted = sorted(tokenizer.vocab.items(), key=lambda x: x[1])
        vocab_dict = {token: idx for token, idx in vocab_sorted}
        json.dump(vocab_dict, f, ensure_ascii=False, indent=2)
    print(f"Vocabulary saved to: {vocab_json_path}")

    # Save training statistics
    stats_path = output_path.replace('.pkl', '_stats.json')
    training_stats = {
        'vocab_size': len(tokenizer.vocab),
        'num_merges': len(tokenizer.merges),
        'avg_compression_ratio': avg_compression,
        'training_samples': len(texts),
        'corpus_stats': stats
    }

    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(training_stats, f, ensure_ascii=False, indent=2)
    print(f"Training statistics saved to: {stats_path}")

    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)

    return tokenizer


def quick_test_tokenizer(tokenizer_path: str):
    """
    Quick test of a saved tokenizer
    """
    print("\n--- Quick Tokenizer Test ---")

    tokenizer = HindiBPETokenizer()
    tokenizer.load(tokenizer_path)

    test_text = "आज का दिन बहुत अच्छा है और मौसम भी सुहावना है।"

    tokens = tokenizer.tokenize(test_text)
    token_ids = tokenizer.encode(test_text)
    decoded = tokenizer.decode(token_ids)
    stats = tokenizer.get_stats(test_text)

    print(f"\nOriginal: {test_text}")
    print(f"Tokens ({len(tokens)}): {tokens}")
    print(f"Token IDs: {token_ids[:20]}{'...' if len(token_ids) > 20 else ''}")
    print(f"Decoded: {decoded}")
    print(f"Compression: {stats['compression_ratio']:.3f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train Hindi BPE Tokenizer from Wikipedia corpus')
    parser.add_argument('--corpus', type=str, default='hindi_corpus.txt',
                       help='Path to corpus file')
    parser.add_argument('--vocab-size', type=int, default=32000,
                       help='Target vocabulary size')
    parser.add_argument('--sample-size', type=int, default=None,
                       help='Limit number of training samples (for testing)')
    parser.add_argument('--min-freq', type=int, default=2,
                       help='Minimum token frequency')
    parser.add_argument('--output', type=str, default='hindi_tokenizer_wiki.pkl',
                       help='Output path for trained tokenizer')
    parser.add_argument('--test', action='store_true',
                       help='Test mode with smaller dataset')

    args = parser.parse_args()

    # Test mode uses smaller dataset
    if args.test:
        print("Running in TEST mode with limited samples")
        args.sample_size = 5000
        args.vocab_size = 8000

    # Train tokenizer
    tokenizer = train_tokenizer_from_corpus(
        corpus_file=args.corpus,
        vocab_size=args.vocab_size,
        sample_size=args.sample_size,
        min_frequency=args.min_freq,
        output_path=args.output
    )

    # Quick test
    quick_test_tokenizer(args.output)

    print("\n--- Usage Examples ---")
    print("To use the trained tokenizer:")
    print(f"  from hindi_bpe_tokenizer import HindiBPETokenizer")
    print(f"  tokenizer = HindiBPETokenizer()")
    print(f"  tokenizer.load('{args.output}')")
    print(f"  tokens = tokenizer.encode('your hindi text here')")
