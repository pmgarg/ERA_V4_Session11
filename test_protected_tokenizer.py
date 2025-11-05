"""
Quick test script for protected word tokenizer
"""

from hindi_tokenizer_with_protected_words import HindiTokenizerWithProtectedWords

def test_protected_tokenizer():
    """Test that protected words work correctly"""

    print("=" * 70)
    print("PROTECTED WORD TOKENIZER TEST")
    print("=" * 70)

    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = HindiTokenizerWithProtectedWords()
    tokenizer.load('hindi_tokenizer_protected.pkl')

    print(f"✓ Loaded tokenizer")
    print(f"  Vocabulary size: {len(tokenizer.vocab):,}")
    print(f"  Protected words: {len(tokenizer.protected_words)}")

    # Test sentences
    test_cases = [
        "डिजिटल इंडिया अभियान से देश में तकनीकी क्रांति आई है।",
        "भारत में आयुर्वेद एक प्राचीन चिकित्सा पद्धति है।",
        "कृत्रिम बुद्धिमत्ता भविष्य की तकनीक है।",
        "नमस्ते मेरा नाम राज है।",
    ]

    print("\n" + "=" * 70)
    print("TEST RESULTS")
    print("=" * 70)

    for i, text in enumerate(test_cases, 1):
        print(f"\n[Test {i}] {text}")
        print("-" * 70)

        tokens = tokenizer.tokenize(text)

        # Clean tokens for display (remove spaces and end markers)
        display_tokens = [t for t in tokens if t not in [' ', '</w>']]

        print(f"Tokens ({len(tokens)} total, {len(display_tokens)} content): {display_tokens[:15]}")

        # Check for protected words
        protected_found = []
        for word in tokenizer.protected_words:
            word_with_end = word + '</w>'
            if word_with_end in tokens:
                protected_found.append(word)

        if protected_found:
            print(f"✓ Protected words found: {protected_found}")

        # Get stats
        stats = tokenizer.get_stats(text)
        print(f"Compression ratio: {stats['compression_ratio']:.3f}")

    # Test individual protected words
    print("\n" + "=" * 70)
    print("PROTECTED WORD VALIDATION")
    print("=" * 70)

    protected_words_sample = list(tokenizer.protected_words)[:10]

    for word in protected_words_sample:
        tokens = tokenizer.tokenize(word)
        # Remove end marker for check
        tokens_clean = [t.replace('</w>', '') for t in tokens]

        if len(tokens_clean) == 1 and tokens_clean[0] == word:
            print(f"  ✓ '{word}' → single token")
        else:
            print(f"  ✗ '{word}' → {tokens_clean} (SPLIT!)")

    print("\n" + "=" * 70)
    print("TEST COMPLETE!")
    print("=" * 70)

    return tokenizer


if __name__ == "__main__":
    test_protected_tokenizer()

    print("\n" + "=" * 70)
    print("USAGE IN YOUR CODE:")
    print("=" * 70)
    print("""
from hindi_tokenizer_with_protected_words import HindiTokenizerWithProtectedWords

# Load
tokenizer = HindiTokenizerWithProtectedWords()
tokenizer.load('hindi_tokenizer_protected.pkl')

# Tokenize
text = "डिजिटल इंडिया अभियान"
tokens = tokenizer.tokenize(text)
token_ids = tokenizer.encode(text)

# Add more protected words
tokenizer.add_protected_words(['खाना', 'पानी'])
tokenizer.save('hindi_tokenizer_updated.pkl')
    """)
