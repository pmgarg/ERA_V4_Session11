"""
Incremental Vocabulary Expansion for Hindi BPE Tokenizer
This script allows you to expand an existing tokenizer's vocabulary with new data
without retraining from scratch.
"""

import os
import pickle
from typing import List, Dict, Tuple
from collections import defaultdict, Counter
from hindi_bpe_tokenizer import HindiBPETokenizer
import json


class VocabularyExpander:
    """
    Expands existing tokenizer vocabulary with new data
    """

    def __init__(self, base_tokenizer_path: str):
        """
        Initialize with existing tokenizer

        Args:
            base_tokenizer_path: Path to existing tokenizer pickle file
        """
        self.tokenizer = HindiBPETokenizer()
        self.tokenizer.load(base_tokenizer_path)

        self.base_vocab_size = len(self.tokenizer.vocab)
        self.base_merges_count = len(self.tokenizer.merges)

        print(f"Loaded base tokenizer:")
        print(f"  Vocabulary size: {self.base_vocab_size:,}")
        print(f"  Number of merges: {self.base_merges_count:,}")

    def _get_word_frequencies(self, texts: List[str]) -> Dict[str, int]:
        """Extract word frequencies from new texts"""
        word_freqs = defaultdict(int)

        for text in texts:
            words = self.tokenizer.word_tokenizer.findall(text)
            for word in words:
                word_freqs[word] += 1

        return dict(word_freqs)

    def _compute_pair_frequencies(self, word_freqs: Dict[str, int]) -> Dict[Tuple[str, str], int]:
        """Compute frequencies of adjacent character pairs"""
        pair_freqs = defaultdict(int)

        for word, freq in word_freqs.items():
            word_tokens = word.split()
            for i in range(len(word_tokens) - 1):
                pair = (word_tokens[i], word_tokens[i + 1])
                pair_freqs[pair] += freq

        return dict(pair_freqs)

    def _merge_pair(self, pair: Tuple[str, str], word_freqs: Dict[str, int]) -> Dict[str, int]:
        """Merge the most frequent pair"""
        new_word_freqs = {}
        bigram = ' '.join(pair)
        replacement = ''.join(pair)

        for word, freq in word_freqs.items():
            new_word = word.replace(bigram, replacement)
            new_word_freqs[new_word] = freq

        return new_word_freqs

    def expand_vocabulary(
        self,
        new_texts: List[str],
        additional_vocab_size: int = 5000,
        min_frequency: int = 1,
        merge_strategy: str = "append"
    ) -> HindiBPETokenizer:
        """
        Expand vocabulary with new texts

        Args:
            new_texts: New training texts to learn from
            additional_vocab_size: How many new tokens to add
            min_frequency: Minimum frequency for new tokens
            merge_strategy: "append" (add new tokens) or "rebalance" (optimize existing + new)

        Returns:
            Expanded tokenizer
        """
        print("\n" + "=" * 70)
        print("VOCABULARY EXPANSION")
        print("=" * 70)
        print(f"Base vocabulary: {self.base_vocab_size:,}")
        print(f"Target expansion: +{additional_vocab_size:,} tokens")
        print(f"New texts: {len(new_texts):,} samples")
        print(f"Strategy: {merge_strategy}")

        # Get word frequencies from new texts
        print("\nAnalyzing new texts...")
        word_freqs = self._get_word_frequencies(new_texts)
        word_freqs = {word: freq for word, freq in word_freqs.items()
                      if freq >= min_frequency}

        print(f"Found {len(word_freqs):,} unique words in new data")

        # Apply existing merges to new data
        print("\nApplying existing merge rules to new data...")
        word_freqs_split = {}
        for word, freq in word_freqs.items():
            word_bytes = ' '.join(word) + ' </w>'
            word_freqs_split[word_bytes] = freq

        # Apply all existing merges
        for merge_pair in self.tokenizer.merges:
            word_freqs_split = self._merge_pair(merge_pair, word_freqs_split)

        # Find new tokens in the new data
        print("\nDiscovering new tokens...")
        new_vocab = defaultdict(int)
        for word, freq in word_freqs_split.items():
            for token in word.split():
                if token not in self.tokenizer.vocab:
                    new_vocab[token] += freq

        print(f"Found {len(new_vocab):,} candidate new tokens")

        # Perform additional BPE merges on new data
        print(f"\nPerforming {additional_vocab_size:,} additional merges...")
        new_merges = []

        for i in range(additional_vocab_size):
            if i % 100 == 0 and i > 0:
                print(f"  Merge {i}/{additional_vocab_size} - New vocab: {len(new_vocab)}")

            # Compute pair frequencies
            pair_freqs = self._compute_pair_frequencies(word_freqs_split)

            if not pair_freqs:
                print(f"  No more pairs to merge. Stopped at {i} merges.")
                break

            # Find most frequent pair that's not already in base vocab
            most_frequent_pair = max(pair_freqs, key=pair_freqs.get)
            merged_token = ''.join(most_frequent_pair)

            # Skip if already in base vocabulary
            if merged_token in self.tokenizer.vocab:
                continue

            # Merge the pair
            word_freqs_split = self._merge_pair(most_frequent_pair, word_freqs_split)

            # Add to new vocabulary
            new_vocab[merged_token] = pair_freqs[most_frequent_pair]
            new_merges.append(most_frequent_pair)

        print(f"\nCompleted {len(new_merges):,} new merges")
        print(f"New unique tokens: {len(new_vocab):,}")

        # Merge vocabularies based on strategy
        if merge_strategy == "append":
            # Simply append new tokens to existing vocab
            expanded_vocab = self.tokenizer.vocab.copy()
            next_idx = max(self.tokenizer.vocab.values()) + 1

            # Add new tokens
            for token in sorted(new_vocab.keys(), key=lambda x: new_vocab[x], reverse=True):
                if token not in expanded_vocab:
                    expanded_vocab[token] = next_idx
                    next_idx += 1

            expanded_merges = self.tokenizer.merges + new_merges

        elif merge_strategy == "rebalance":
            # Rebalance indices based on combined frequency
            print("\nRebalancing vocabulary...")
            combined_vocab = self.tokenizer.vocab.copy()

            # Add frequencies from base (assume high frequency)
            all_token_freqs = {token: 1000000 for token in self.tokenizer.vocab.keys()}

            # Add new token frequencies
            for token, freq in new_vocab.items():
                if token in all_token_freqs:
                    all_token_freqs[token] += freq
                else:
                    all_token_freqs[token] = freq

            # Sort by frequency and reassign indices
            sorted_tokens = sorted(all_token_freqs.items(), key=lambda x: x[1], reverse=True)
            expanded_vocab = {token: idx for idx, (token, _) in enumerate(sorted_tokens)}
            expanded_merges = self.tokenizer.merges + new_merges

        else:
            raise ValueError(f"Unknown merge_strategy: {merge_strategy}")

        # Create expanded tokenizer
        print("\nCreating expanded tokenizer...")
        expanded_tokenizer = HindiBPETokenizer(vocab_size=len(expanded_vocab))
        expanded_tokenizer.vocab = expanded_vocab
        expanded_tokenizer.merges = expanded_merges
        expanded_tokenizer.special_tokens = self.tokenizer.special_tokens
        expanded_tokenizer.byte_encoder = self.tokenizer.byte_encoder
        expanded_tokenizer.byte_decoder = self.tokenizer.byte_decoder
        expanded_tokenizer.word_tokenizer = self.tokenizer.word_tokenizer

        print("\n" + "=" * 70)
        print("EXPANSION COMPLETE")
        print("=" * 70)
        print(f"Original vocabulary: {self.base_vocab_size:,}")
        print(f"Expanded vocabulary: {len(expanded_vocab):,}")
        print(f"New tokens added: {len(expanded_vocab) - self.base_vocab_size:,}")
        print(f"Total merges: {len(expanded_merges):,} (base: {self.base_merges_count:,}, new: {len(new_merges):,})")

        return expanded_tokenizer


def expand_from_file(
    base_tokenizer_path: str,
    new_corpus_file: str,
    output_path: str,
    additional_vocab_size: int = 5000,
    sample_size: int = None,
    merge_strategy: str = "append"
):
    """
    Expand vocabulary from a corpus file

    Args:
        base_tokenizer_path: Path to existing tokenizer
        new_corpus_file: Path to new text corpus file
        output_path: Where to save expanded tokenizer
        additional_vocab_size: How many new tokens to add
        sample_size: Limit number of samples from corpus (None = all)
        merge_strategy: "append" or "rebalance"
    """
    print("=" * 70)
    print("INCREMENTAL VOCABULARY EXPANSION")
    print("=" * 70)

    # Load new corpus
    print(f"\nLoading new corpus from: {new_corpus_file}")
    new_texts = []

    with open(new_corpus_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                new_texts.append(line)

            if sample_size and len(new_texts) >= sample_size:
                break

            if (i + 1) % 10000 == 0:
                print(f"  Loaded {i + 1:,} lines...")

    print(f"Loaded {len(new_texts):,} new text samples")

    # Expand vocabulary
    expander = VocabularyExpander(base_tokenizer_path)
    expanded_tokenizer = expander.expand_vocabulary(
        new_texts=new_texts,
        additional_vocab_size=additional_vocab_size,
        merge_strategy=merge_strategy
    )

    # Test expanded tokenizer
    print("\n" + "=" * 70)
    print("VALIDATION")
    print("=" * 70)

    test_texts = new_texts[:5] if new_texts else [
        "यह एक परीक्षण वाक्य है।",
        "नई शब्दावली का परीक्षण।"
    ]

    for i, text in enumerate(test_texts, 1):
        stats = expanded_tokenizer.get_stats(text)
        print(f"\nTest {i}: {text[:60]}{'...' if len(text) > 60 else ''}")
        print(f"  Tokens: {stats['num_tokens']}")
        print(f"  Compression: {stats['compression_ratio']:.3f}")

    # Save expanded tokenizer
    print("\n" + "=" * 70)
    print("SAVING")
    print("=" * 70)

    expanded_tokenizer.save(output_path)

    # Save vocabulary
    vocab_json_path = output_path.replace('.pkl', '_vocab.json')
    with open(vocab_json_path, 'w', encoding='utf-8') as f:
        vocab_sorted = sorted(expanded_tokenizer.vocab.items(), key=lambda x: x[1])
        vocab_dict = {token: idx for token, idx in vocab_sorted}
        json.dump(vocab_dict, f, ensure_ascii=False, indent=2)
    print(f"Vocabulary saved to: {vocab_json_path}")

    # Save expansion stats
    stats_path = output_path.replace('.pkl', '_expansion_stats.json')
    expansion_stats = {
        'base_tokenizer': base_tokenizer_path,
        'base_vocab_size': expander.base_vocab_size,
        'expanded_vocab_size': len(expanded_tokenizer.vocab),
        'new_tokens_added': len(expanded_tokenizer.vocab) - expander.base_vocab_size,
        'new_corpus_file': new_corpus_file,
        'new_corpus_samples': len(new_texts),
        'merge_strategy': merge_strategy
    }

    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(expansion_stats, f, ensure_ascii=False, indent=2)
    print(f"Expansion stats saved to: {stats_path}")

    print("\n" + "=" * 70)
    print("EXPANSION COMPLETE!")
    print("=" * 70)
    print(f"\nExpanded tokenizer saved to: {output_path}")
    print(f"Use it with:")
    print(f"  tokenizer = HindiBPETokenizer()")
    print(f"  tokenizer.load('{output_path}')")

    return expanded_tokenizer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Expand Hindi BPE Tokenizer vocabulary')
    parser.add_argument('--base-tokenizer', type=str, required=True,
                       help='Path to existing tokenizer (.pkl)')
    parser.add_argument('--new-corpus', type=str, required=True,
                       help='Path to new corpus file')
    parser.add_argument('--output', type=str, required=True,
                       help='Output path for expanded tokenizer')
    parser.add_argument('--add-tokens', type=int, default=5000,
                       help='Number of new tokens to add (default: 5000)')
    parser.add_argument('--sample-size', type=int, default=None,
                       help='Limit samples from new corpus')
    parser.add_argument('--strategy', type=str, default='append',
                       choices=['append', 'rebalance'],
                       help='Merge strategy: append or rebalance')

    args = parser.parse_args()

    # Validate inputs
    if not os.path.exists(args.base_tokenizer):
        print(f"Error: Base tokenizer not found: {args.base_tokenizer}")
        exit(1)

    if not os.path.exists(args.new_corpus):
        print(f"Error: New corpus file not found: {args.new_corpus}")
        exit(1)

    # Expand vocabulary
    expand_from_file(
        base_tokenizer_path=args.base_tokenizer,
        new_corpus_file=args.new_corpus,
        output_path=args.output,
        additional_vocab_size=args.add_tokens,
        sample_size=args.sample_size,
        merge_strategy=args.strategy
    )
