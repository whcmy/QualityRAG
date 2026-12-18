import unittest

from replay_metrics import report


class PublishedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = report()

    def test_decisions(self):
        self.assertEqual(self.data["cases"], 48)
        self.assertEqual(self.data["passed"], 47)
        self.assertEqual(self.data["failures"], [("Q08-B", "Q07-B")])

    def test_retrieval(self):
        keys = ("rules", "fusion_top1", "reranked_top1", "reranked_top3")
        self.assertEqual([self.data[k] for k in keys], [32, 30, 31, 32])

    def test_fallback_accounting(self):
        self.assertEqual(self.data["status"], dict(generated=2, fallback=30,
                         data=4, restricted=4, abstain=8))
