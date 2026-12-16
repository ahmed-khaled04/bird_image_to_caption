"""Caption metrics: BLEU-1..4, ROUGE-L and CIDEr-D, each generated caption scored against all its reference captions.

Plain Python, no extra packages. Both metrics follow the definitions of the COCO caption evaluation code
(pycocoevalcap), which most published captioning results use, so our numbers can be compared with theirs.

Inputs are strings. Captions are already cleaned (lowercase words separated by single spaces, see
src.data.caption_cleaning) and vocab.decode returns the same form, so tokenizing is a split on whitespace.
After cleaning, an image has 7 to 10 references, not always 10: empty, too short and duplicate lines were dropped.

BLEU and ROUGE-L are in [0, 1], CIDEr-D in [0, 10]; higher is better.
"""
from collections import Counter
import math

MAX_N = 4          # BLEU-1 to BLEU-4
ROUGE_BETA = 1.2   # ROUGE-L weights recall 1.2 times as much as precision, as in pycocoevalcap


def _ngrams(words: list, n: int) -> Counter:
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def _check(hypotheses: list, references: list) -> None:
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} reference lists")
    if not hypotheses:
        raise ValueError("no captions to score")
    for index, refs in enumerate(references):
        if isinstance(refs, str) or not refs:
            raise ValueError(f"image {index}: references must be a non-empty list of strings")


def corpus_bleu(hypotheses: list, references: list, max_n: int = MAX_N) -> dict:
    """BLEU-1 to BLEU-max_n over the whole set of images: {"bleu1": ..., "bleu4": ...}.

    BLEU (Papineni et al. 2002) measures n-gram precision: the share of the generated caption's n-grams
    (runs of n words) that also appear in a reference.
    - Clipping: a word counts at most as often as it appears in a single reference, so "the the the" cannot
      score by repeating a common word.
    - Corpus level: matches and n-gram totals are summed over all images first, then divided. This is not the
      mean of per-image BLEU, which is unstable for short captions.
    - BLEU-n is the geometric mean of the 1-gram to n-gram precisions, so BLEU-4 is near 0 unless 4-word
      phrases match.
    - Brevity penalty: precision alone rewards very short captions, so when the generated captions are shorter
      in total than the references, the score is multiplied by exp(1 - reference length / generated length).
      The reference length of an image is that of its reference closest in length to the generated caption
      (the shorter one on a tie).
    No smoothing: a precision of 0 makes that BLEU-n 0.
    """
    _check(hypotheses, references)
    matches = [0] * max_n
    totals = [0] * max_n
    hyp_length = ref_length = 0
    for hypothesis, refs in zip(hypotheses, references):
        words = hypothesis.split()
        ref_words = [ref.split() for ref in refs]
        hyp_length += len(words)
        ref_length += min((len(r) for r in ref_words), key=lambda n: (abs(n - len(words)), n))
        for n in range(1, max_n + 1):
            counts = _ngrams(words, n)
            best = Counter()  # each n-gram's highest count in any one reference: the clipping limit
            for ref in ref_words:
                best |= _ngrams(ref, n)
            matches[n - 1] += sum(min(count, best[gram]) for gram, count in counts.items())
            totals[n - 1] += max(len(words) - n + 1, 0)

    if hyp_length == 0:
        brevity = 0.0
    elif hyp_length >= ref_length:
        brevity = 1.0
    else:
        brevity = math.exp(1 - ref_length / hyp_length)

    scores = {}
    log_sum = 0.0
    for n in range(1, max_n + 1):
        if matches[n - 1] == 0:
            log_sum = -math.inf  # once one precision is 0, every higher BLEU-n is 0 too
        if log_sum > -math.inf:
            log_sum += math.log(matches[n - 1] / totals[n - 1])
        scores[f"bleu{n}"] = brevity * math.exp(log_sum / n) if log_sum > -math.inf else 0.0
    return scores


def _lcs_length(a: list, b: list) -> int:
    """Length of the longest common subsequence: words in the same order, gaps allowed."""
    previous = [0] * (len(b) + 1)
    for word in a:
        current = [0]
        for j, other in enumerate(b):
            current.append(previous[j] + 1 if word == other else max(previous[j + 1], current[j]))
        previous = current
    return previous[-1]


def rouge_l(hypothesis: str, refs: list, beta: float = ROUGE_BETA) -> float:
    """ROUGE-L of one generated caption against its references.

    ROUGE-L (Lin 2004) uses the longest common subsequence (LCS): the longest list of words found in both
    captions in the same order, not necessarily next to each other. "a small bird with a red crown" and
    "a bird with a bright red crown" share "a bird with a red crown" (6 words). So it rewards getting the
    sentence structure and order right without needing exact phrases.
    - precision = LCS / generated length, recall = LCS / reference length.
    - As in pycocoevalcap, the best precision and the best recall over all references are taken (they may
      come from different references), then combined into F = (1 + b^2) P R / (R + b^2 P) with b = 1.2.
    """
    words = hypothesis.split()
    if not words:
        return 0.0
    precision = recall = 0.0
    for ref in refs:
        ref_words = ref.split()
        lcs = _lcs_length(words, ref_words)
        if lcs:
            precision = max(precision, lcs / len(words))
            recall = max(recall, lcs / len(ref_words))
    if precision == 0 or recall == 0:
        return 0.0
    return (1 + beta ** 2) * precision * recall / (recall + beta ** 2 * precision)


def corpus_rouge_l(hypotheses: list, references: list) -> float:
    """Mean ROUGE-L over the images."""
    _check(hypotheses, references)
    return sum(rouge_l(h, refs) for h, refs in zip(hypotheses, references)) / len(hypotheses)


CIDER_SIGMA = 6.0  # width of the length penalty, as in pycocoevalcap


def _tfidf(counts: Counter, document_frequency: Counter, log_images: float) -> tuple:
    """n-gram counts of one caption -> per n: ({ngram: tf-idf weight}, vector norm)."""
    vectors = [{} for _ in range(MAX_N)]
    norms = [0.0] * MAX_N
    for gram, count in counts.items():
        weight = count * (log_images - math.log(max(1.0, document_frequency[gram])))
        vectors[len(gram) - 1][gram] = weight
        norms[len(gram) - 1] += weight ** 2
    return vectors, [math.sqrt(norm) for norm in norms]


def cider_per_image(hypotheses: list, references: list, sigma: float = CIDER_SIGMA) -> list:
    """CIDEr-D of every image, as pycocoevalcap computes it (Vedantam et al. 2015). See corpus_cider."""
    _check(hypotheses, references)

    def all_ngrams(caption):
        words = caption.split()
        counts = Counter()
        for n in range(1, MAX_N + 1):
            counts.update(_ngrams(words, n))
        return counts, len(words)

    refs_counts = [[all_ngrams(ref) for ref in refs] for refs in references]
    # document frequency: in how many images' references each n-gram appears (once per image)
    document_frequency = Counter()
    for refs in refs_counts:
        document_frequency.update({gram for counts, _ in refs for gram in counts})
    log_images = math.log(len(references))

    scores = []
    for hypothesis, refs in zip(hypotheses, refs_counts):
        counts, hyp_length = all_ngrams(hypothesis)
        hyp_vectors, hyp_norms = _tfidf(counts, document_frequency, log_images)
        total = [0.0] * MAX_N
        for ref_count, ref_length in refs:
            ref_vectors, ref_norms = _tfidf(ref_count, document_frequency, log_images)
            penalty = math.exp(-((hyp_length - ref_length) ** 2) / (2 * sigma ** 2))
            for n in range(MAX_N):
                if hyp_norms[n] == 0 or ref_norms[n] == 0:
                    continue
                # clipped: a repeated n-gram gains nothing beyond its weight in the reference
                dot = sum(min(weight, ref_vectors[n].get(gram, 0.0)) * ref_vectors[n].get(gram, 0.0)
                          for gram, weight in hyp_vectors[n].items())
                total[n] += dot / (hyp_norms[n] * ref_norms[n]) * penalty
        scores.append(10.0 * sum(total) / MAX_N / len(refs))
    return scores


def corpus_cider(hypotheses: list, references: list) -> float:
    """Mean CIDEr-D over the images. 0 is nothing in common; 10 is a perfect match; good models score around 1.

    CIDEr (Consensus-based Image Description Evaluation) asks: does the caption say what most references say
    about this image, and not what every caption says about every image?
    - Each caption becomes a vector of its 1- to 4-gram counts weighted by TF-IDF: an n-gram's weight drops
      with the share of images whose references contain it. "this bird has" appears for most images, so it
      weighs almost nothing; "red crown" is specific, so it weighs a lot. This is what makes CIDEr robust to
      the CUB template captions that inflate BLEU (see src.evaluation.caption_baselines).
    - Per n, cosine similarity between the caption's vector and each reference's vector, averaged over the
      references and over n = 1..4, then multiplied by 10.
    - CIDEr-D additions: clipping (repeating an n-gram does not help) and a length penalty
      exp(-(length difference)^2 / (2 * 6^2)) per reference.
    The IDF comes from the references of the images being scored, so score a whole split at once: one image
    alone gets 0 (every n-gram appears in "all" of its images).
    """
    scores = cider_per_image(hypotheses, references)
    return sum(scores) / len(scores)


def caption_scores(hypotheses: list, references: list) -> dict:
    """All caption metrics at once: {"bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "cider"}.

    BLEU and ROUGE-L are in [0, 1]; CIDEr is in [0, 10]. hypotheses[i] is the generated caption of image i;
    references[i] is the list of its reference captions (e.g. loaders["validation_references"].dataset.references).
    Higher is better for every key, so the dict can be returned directly by the training loop's score_fn and
    used to pick the best epoch (e.g. "cider" or "bleu4").
    """
    return {**corpus_bleu(hypotheses, references), "rouge_l": corpus_rouge_l(hypotheses, references),
            "cider": corpus_cider(hypotheses, references)}
