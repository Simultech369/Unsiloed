import unittest

import Unsiloed


class RetrievalTests(unittest.TestCase):
    def test_multi_hop_query_surfaces_complementary_chunks(self):
        chunks = [
            {
                "text": "Alpha Corp acquired Beta Logistics in 2021.",
                "metadata": {"page": 1},
            },
            {
                "text": "Beta Logistics expanded into Brazil after the acquisition.",
                "metadata": {"page": 2},
            },
            {
                "text": "Gamma Retail launched a loyalty program in Canada.",
                "metadata": {"page": 3},
            },
        ]

        result = Unsiloed.retrieve_sync(
            {
                "query": "Which company acquired Beta Logistics and where did it expand after the acquisition?",
                "chunks": chunks,
                "topK": 2,
                "maxHops": 2,
            }
        )

        self.assertEqual(len(result["results"]), 2)
        combined_text = " ".join(item["text"] for item in result["results"])
        self.assertIn("Alpha Corp acquired Beta Logistics", combined_text)
        self.assertIn("expanded into Brazil", combined_text)

    def test_negation_query_penalizes_forbidden_terms(self):
        chunks = [
            {
                "text": "The platform supports OpenAI and Anthropic providers for semantic chunking.",
                "metadata": {"page": 1},
            },
            {
                "text": "The platform supports OpenAI, Google, and Cohere providers for semantic chunking.",
                "metadata": {"page": 2},
            },
        ]

        result = Unsiloed.retrieve_sync(
            {
                "query": "Which providers support semantic chunking without Anthropic?",
                "chunks": chunks,
                "topK": 1,
            }
        )

        self.assertEqual(len(result["results"]), 1)
        self.assertIn("Google", result["results"][0]["text"])
        self.assertNotIn("Anthropic", result["results"][0]["text"])


if __name__ == "__main__":
    unittest.main()
