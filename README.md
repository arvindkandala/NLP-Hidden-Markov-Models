# Hidden Markov Model POS Tagger

## Summary
Implemented a hidden Markov model for part-of-speech tagging using transition and emission probabilities and the Viterbi decoding algorithm, with experiments on the NLTK Brown corpus.

## Methodology
The model estimates probabilities of transitions between grammatical tags and emissions of observed words given tags. Viterbi decoding selects the most likely tag sequence for a sentence.

## Evaluation
The original experiment obtained 0.34 accuracy when three sentences were concatenated into a single observation sequence. Decoding the same sentences separately yielded reported accuracies of 0.92, 0.89, and 1.00, illustrating the importance of respecting sentence boundaries.

These are individual example results, not corpus-wide test accuracy.

## Repository structure
- `hmm.py`: HMM implementation
- `viterbi.py`: sequence decoding
- `test_hmm.py`: tests

## Limitations
Local transition and emission probabilities can struggle with compound expressions, ambiguous words, and context-dependent grammatical roles.

## Technologies
Python, NLTK, hidden Markov models, dynamic programming.
