# Quick Start Guide - Increase Hindi Tokenizer Vocabulary

## Current Status
- **Current Vocab Size**: ~1,215 tokens
- **Target Vocab Size**: 20,000+ tokens
- **Target Compression**: 3.0+

## What You Have
✓ Hindi Wikipedia dump: `hiwiki-latest-pages-articles.xml` (1.6 GB)
✓ Existing tokenizer implementation: `hindi_bpe_tokenizer.py`

## What I Created for You

### 1. **Wikipedia Text Extractor** (`extract_wikipedia_text.py`)
   - Parses Wikipedia XML dump
   - Cleans markup and extracts pure Hindi text
   - Filters non-Hindi content
   - Outputs: `hindi_corpus.txt`

### 2. **Enhanced Training Script** (`train_tokenizer_from_corpus.py`)
   - Trains tokenizer on Wikipedia corpus
   - Supports custom vocabulary sizes
   - Validates compression ratio
   - Outputs:
     - `hindi_tokenizer_wiki.pkl` (trained model)
     - `hindi_tokenizer_wiki_vocab.json` (vocabulary)
     - `hindi_tokenizer_wiki_stats.json` (statistics)

### 3. **Comparison Tool** (`compare_tokenizers.py`)
   - Compares old vs new tokenizer
   - Shows improvements in vocab size and compression
   - Detailed metrics on test texts

### 4. **Automated Build Scripts**
   - `build_vocab.sh` (Linux/Mac)
   - `build_vocab.bat` (Windows)
   - One-command execution of entire pipeline

### 5. **Documentation**
   - `README_WIKI_TRAINING.md` (comprehensive guide)
   - This file (quick start)

## Three Ways to Build Your Vocabulary

### Option 1: Automated (Recommended)

**Linux/Mac:**
```bash
./build_vocab.sh
```

**Windows:**
```cmd
build_vocab.bat
```

This runs the entire pipeline automatically!

### Option 2: Step by Step

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Extract Wikipedia text (10-30 minutes)
python extract_wikipedia_text.py

# 3. Train tokenizer (15-60 minutes)
python train_tokenizer_from_corpus.py

# 4. Compare results
python compare_tokenizers.py hindi_tokenizer.pkl hindi_tokenizer_wiki.pkl
```

### Option 3: Quick Test (Small Dataset)

```bash
# Install dependencies
pip install -r requirements.txt

# Test mode - quick training with limited data
python train_tokenizer_from_corpus.py --test
```

## Expected Results

After processing **50,000 Wikipedia articles**:

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Vocab Size | 1,215 | 30,000-35,000 | +2,400% |
| Compression Ratio | ~2.0 | 3.5-4.5 | +75% |
| Token Count (avg) | Higher | Lower | -30% |
| Coverage | Limited | Comprehensive | ✓ |

## Processing Time Estimates

| Step | Time | Note |
|------|------|------|
| Extract 50k articles | 15-30 min | One-time |
| Train 32k vocab | 20-40 min | One-time |
| Total | 35-70 min | Depends on CPU |

## Customization Options

### Different Vocabulary Sizes

**Small (10k tokens) - Fast testing:**
```bash
python train_tokenizer_from_corpus.py --vocab-size 10000 --sample-size 10000
```

**Medium (25k tokens) - Balanced:**
```bash
python train_tokenizer_from_corpus.py --vocab-size 25000
```

**Large (50k tokens) - Maximum coverage:**
```bash
python train_tokenizer_from_corpus.py --vocab-size 50000
```

### Different Article Counts

Edit `extract_wikipedia_text.py` line 254:
```python
MAX_ARTICLES = 50000  # Change this number
```

Options:
- `10000` → ~5-10k vocab, faster
- `50000` → ~30k vocab, recommended
- `100000` → ~50k+ vocab, comprehensive
- `None` → Process all articles

## Using Your New Tokenizer

```python
from hindi_bpe_tokenizer import HindiBPETokenizer

# Load the new tokenizer
tokenizer = HindiBPETokenizer()
tokenizer.load('hindi_tokenizer_wiki.pkl')

# Use it
text = "आज का दिन बहुत अच्छा है।"
tokens = tokenizer.encode(text)
decoded = tokenizer.decode(tokens)

# Check stats
stats = tokenizer.get_stats(text)
print(f"Vocab: {stats['vocab_size']:,}")
print(f"Compression: {stats['compression_ratio']:.2f}")
```

## Troubleshooting

### "Memory Error" during training
**Solution**: Use `--sample-size` to limit training data
```bash
python train_tokenizer_from_corpus.py --sample-size 50000
```

### "Low compression ratio"
**Solution**: Train with more data or higher vocab size
```bash
python train_tokenizer_from_corpus.py --vocab-size 50000
```

### "Extraction too slow"
**Solution**: Reduce article count in `extract_wikipedia_text.py`
```python
MAX_ARTICLES = 20000  # Reduce from 50000
```

### "Module not found: mwparserfromhell"
**Solution**: Install dependencies
```bash
pip install -r requirements.txt
```

## File Structure After Build

```
hindi_tokenizer/
├── hiwiki-latest-pages-articles.xml  # Input (1.6 GB)
├── hindi_corpus.txt                   # Extracted (100-500 MB) ← NEW
├── hindi_tokenizer_wiki.pkl           # Trained model ← NEW
├── hindi_tokenizer_wiki_vocab.json    # Vocabulary ← NEW
├── hindi_tokenizer_wiki_stats.json    # Statistics ← NEW
├── tokenizer_comparison.json          # Comparison ← NEW
├── extract_wikipedia_text.py          # Extraction ← NEW
├── train_tokenizer_from_corpus.py     # Training ← NEW
├── compare_tokenizers.py              # Comparison ← NEW
├── build_vocab.sh                     # Automation ← NEW
└── build_vocab.bat                    # Automation ← NEW
```

## Next Steps After Building

1. **Integrate into your app**: Replace old tokenizer with new one
2. **Test on real data**: Validate on your specific use case
3. **Fine-tune if needed**: Add domain-specific data
4. **Measure performance**: Compare inference speed and accuracy

## Quick Commands Reference

```bash
# Full automatic build
./build_vocab.sh

# Manual step-by-step
pip install -r requirements.txt
python extract_wikipedia_text.py
python train_tokenizer_from_corpus.py

# Quick test mode
python train_tokenizer_from_corpus.py --test

# Custom vocab size
python train_tokenizer_from_corpus.py --vocab-size 50000

# Compare tokenizers
python compare_tokenizers.py old.pkl new.pkl

# Use limited samples
python train_tokenizer_from_corpus.py --sample-size 20000
```

## What Each Script Does

| Script | Purpose | Input | Output | Time |
|--------|---------|-------|--------|------|
| `extract_wikipedia_text.py` | Extract clean Hindi text | Wikipedia XML | Corpus TXT | 15-30 min |
| `train_tokenizer_from_corpus.py` | Train BPE tokenizer | Corpus TXT | Tokenizer PKL | 20-40 min |
| `compare_tokenizers.py` | Compare performance | 2 PKL files | Comparison JSON | 1 min |
| `build_vocab.sh` | Automate everything | Wikipedia XML | All outputs | 35-70 min |

## Support

For detailed information:
- See `README_WIKI_TRAINING.md` for comprehensive documentation
- Check script help: `python train_tokenizer_from_corpus.py --help`
- Review examples in comparison output

---

**Ready to start?** Run: `./build_vocab.sh`

Or for step-by-step control:
1. `pip install -r requirements.txt`
2. `python extract_wikipedia_text.py`
3. `python train_tokenizer_from_corpus.py`
