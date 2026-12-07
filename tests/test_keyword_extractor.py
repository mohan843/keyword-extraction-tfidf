import unittest

from keyword_extractor import extract_keywords, tokenize


class KeywordExtractorTests(unittest.TestCase):
    def test_tokenize_lowercases_and_removes_stopwords(self):
        self.assertEqual(tokenize("The Quick, brown fox!"), ["quick", "brown", "fox"])

    def test_rare_terms_rank_higher_than_common_terms(self):
        results = extract_keywords(["common rare", "common shared"], top_n=3)
        first_terms = [term for term, _ in results[0]]
        self.assertEqual(first_terms[0], "rare")
        self.assertIn("common", first_terms)

    def test_results_are_deterministic_on_ties(self):
        results = extract_keywords(["zebra apple zebra apple"], top_n=2)
        self.assertEqual([term for term, _ in results[0]], ["apple", "zebra"])

    def test_validation(self):
        with self.assertRaises(ValueError): extract_keywords([], 5)
        with self.assertRaises(ValueError): extract_keywords(["text"], 0)


if __name__ == "__main__":
    unittest.main()
