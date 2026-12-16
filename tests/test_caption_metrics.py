"""Caption metrics (BLEU-1..4, ROUGE-L, CIDEr-D) on small hand-worked examples."""
import math
import unittest

from src.evaluation.captioning import (caption_scores, cider_per_image, corpus_bleu, corpus_cider, corpus_rouge_l,
                                       rouge_l)


class BleuTests(unittest.TestCase):
    def test_identical_caption_scores_one(self):
        scores = corpus_bleu(["this bird has a red crown"], [["this bird has a red crown"]])
        for n in range(1, 5):
            self.assertAlmostEqual(scores[f"bleu{n}"], 1.0)

    def test_no_shared_word_scores_zero(self):
        scores = corpus_bleu(["a b c d"], [["w x y z"]])
        self.assertEqual(scores, {"bleu1": 0.0, "bleu2": 0.0, "bleu3": 0.0, "bleu4": 0.0})

    def test_ngram_precisions_and_geometric_mean(self):
        # "a b c d" vs "a b c e": 1-grams 3/4, 2-grams 2/3, 3-grams 1/2, 4-grams 0/1; same length, no penalty
        scores = corpus_bleu(["a b c d"], [["a b c e"]])
        self.assertAlmostEqual(scores["bleu1"], 3 / 4)
        self.assertAlmostEqual(scores["bleu2"], math.sqrt(3 / 4 * 2 / 3))
        self.assertAlmostEqual(scores["bleu3"], (3 / 4 * 2 / 3 * 1 / 2) ** (1 / 3))
        self.assertEqual(scores["bleu4"], 0.0)

    def test_repeated_word_is_clipped(self):
        # "the" appears once in the reference, so only one of the four counts
        scores = corpus_bleu(["the the the the"], [["the cat sat down"]])
        self.assertAlmostEqual(scores["bleu1"], 1 / 4)

    def test_clipping_uses_the_best_single_reference(self):
        # one reference has "red" twice, so both "red"s count; the other reference does not add to that
        scores = corpus_bleu(["red red"], [["red red bird", "red wings"]])
        self.assertAlmostEqual(scores["bleu1"], 1.0)

    def test_brevity_penalty_for_short_caption(self):
        # every word matches, but 2 words against a 4-word reference: penalty exp(1 - 4/2)
        scores = corpus_bleu(["a b"], [["a b c d"]])
        self.assertAlmostEqual(scores["bleu1"], math.exp(-1))

    def test_brevity_uses_the_closest_reference_length(self):
        # references of 2 and 6 words: the 2-word one is closest to the 2-word caption, so no penalty
        scores = corpus_bleu(["a b"], [["a b", "a b c d e f"]])
        self.assertAlmostEqual(scores["bleu1"], 1.0)

    def test_closest_length_tie_takes_the_shorter_reference(self):
        # caption of 3 words, references of 2 and 4 words: tie, the 2-word one counts, so no penalty
        scores = corpus_bleu(["a b c"], [["a b", "a b c d"]])
        self.assertAlmostEqual(scores["bleu1"], 1.0)

    def test_corpus_level_sums_before_dividing(self):
        # 4/4 and 0/2 matching words: corpus 1-gram precision 4/6, not the mean of 1 and 0
        scores = corpus_bleu(["a b c d", "x y"], [["a b c d"], ["p q"]])
        self.assertAlmostEqual(scores["bleu1"], 4 / 6)

    def test_empty_caption_scores_zero(self):
        scores = corpus_bleu([""], [["a red bird"]])
        self.assertEqual(scores["bleu1"], 0.0)


class RougeLTests(unittest.TestCase):
    def test_identical_caption_scores_one(self):
        self.assertAlmostEqual(rouge_l("a small red bird", ["a small red bird"]), 1.0)

    def test_longest_common_subsequence_allows_gaps(self):
        # shared in order: "a bird with a red crown" (6 of 7 words each way)
        score = rouge_l("a small bird with a red crown", ["a bird with a bright red crown"])
        self.assertAlmostEqual(score, 6 / 7)

    def test_weighted_f_score(self):
        # LCS 2: precision 2/2 = 1, recall 2/4 = 0.5, F = (1 + 1.44) * 0.5 / (0.5 + 1.44)
        self.assertAlmostEqual(rouge_l("a b", ["a b c d"]), 2.44 * 0.5 / 1.94)

    def test_best_precision_and_recall_may_come_from_different_references(self):
        # reference 1 gives recall 1 (precision 0.5); reference 2 gives precision 1 (recall 0.5)
        score = rouge_l("a b c d e f", ["a b c", "a b c d e f g h i j k l"])
        self.assertAlmostEqual(score, 1.0)

    def test_no_shared_word_and_empty_caption_score_zero(self):
        self.assertEqual(rouge_l("a b", ["x y"]), 0.0)
        self.assertEqual(rouge_l("", ["x y"]), 0.0)

    def test_corpus_score_is_the_mean(self):
        self.assertAlmostEqual(corpus_rouge_l(["a b", "x y"], [["a b"], ["p q"]]), 0.5)


class CiderTests(unittest.TestCase):
    def test_perfect_match_scores_ten(self):
        # two images with no shared words: every n-gram is specific to its image
        scores = cider_per_image(["a b c d", "e f g h"], [["a b c d"], ["e f g h"]])
        self.assertAlmostEqual(scores[0], 10.0)
        self.assertAlmostEqual(corpus_cider(["a b c d", "e f g h"], [["a b c d"], ["e f g h"]]), 10.0)

    def test_words_in_every_image_carry_no_weight(self):
        # "this bird" is in the references of both images, so its IDF is log(2 / 2) = 0: no credit at all,
        # although BLEU-1 counts it as a perfect match
        hypotheses = ["this bird", "this bird"]
        references = [["this bird is red"], ["this bird is blue"]]
        self.assertEqual(corpus_cider(hypotheses, references), 0.0)
        self.assertAlmostEqual(corpus_bleu(hypotheses, references)["bleu1"], 1.0 * math.exp(1 - 8 / 4))

    def test_cosine_per_ngram_order_and_length_penalty(self):
        # image 1: "a b" vs "a b c d"; every n-gram weighs log 2. Cosine 1/sqrt(2) for words, 1/sqrt(3) for
        # pairs, 0 for 3- and 4-grams; length differs by 2 words: penalty exp(-4 / 72)
        scores = cider_per_image(["a b", "e f g h"], [["a b c d"], ["e f g h"]])
        expected = 10 * (1 / math.sqrt(2) + 1 / math.sqrt(3)) / 4 * math.exp(-4 / 72)
        self.assertAlmostEqual(scores[0], expected)

    def test_averaged_over_references(self):
        # the second reference shares nothing, so the score halves
        one = cider_per_image(["a b c d", "e f g h"], [["a b c d"], ["e f g h"]])[0]
        two = cider_per_image(["a b c d", "e f g h"], [["a b c d", "x y z w"], ["e f g h"]])[0]
        self.assertLess(two, one)
        self.assertGreater(two, 0.0)

    def test_repeating_a_word_does_not_help(self):
        references = [["a b c d"], ["e f g h"]]
        plain = cider_per_image(["a b c d", "e f g h"], references)[0]
        repeated = cider_per_image(["a a a a b c d", "e f g h"], references)[0]
        self.assertLess(repeated, plain)

    def test_empty_caption_scores_zero(self):
        self.assertEqual(cider_per_image(["", "e f"], [["a b"], ["e f"]])[0], 0.0)


class CaptionScoresTests(unittest.TestCase):
    def test_returns_every_metric(self):
        scores = caption_scores(["a red bird", "a blue bird"], [["a red bird", "a small red bird"], ["a blue bird"]])
        self.assertEqual(sorted(scores), ["bleu1", "bleu2", "bleu3", "bleu4", "cider", "rouge_l"])
        for name, value in scores.items():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 10.0 if name == "cider" else 1.0)

    def test_rejects_mismatched_or_empty_input(self):
        with self.assertRaises(ValueError):
            caption_scores(["a bird"], [])
        with self.assertRaises(ValueError):
            caption_scores([], [])
        with self.assertRaises(ValueError):
            caption_scores(["a bird"], [[]])
        with self.assertRaises(ValueError):
            caption_scores(["a bird"], ["a bird"])  # a string instead of a list of references


if __name__ == "__main__":
    unittest.main()
