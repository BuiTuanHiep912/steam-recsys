import unittest

import numpy as np
import pandas as pd

from src.content.content_based import ContentBased, item_ids_matching_tags


class ContentBasedTests(unittest.TestCase):
    def setUp(self):
        self.items = pd.DataFrame({
            "i_idx": [3, 0, 2, 1],
            "tags": ["Action", "Action", "Puzzle", "Puzzle"],
            "description": [
                "fast combat",
                "fast combat",
                "solve riddles",
                "solve riddles",
            ],
        })

    def test_vectors_follow_i_idx_order_and_are_normalized(self):
        model = ContentBased(self.items)
        model._vectorize_items()

        norms = np.sqrt(np.asarray(model.V.multiply(model.V).sum(axis=1)).ravel())
        self.assertEqual(model.items["i_idx"].tolist(), [0, 1, 2, 3])
        np.testing.assert_allclose(norms, np.ones(4))
        self.assertGreater(float(model.V[0].multiply(model.V[3]).sum()), 0.99)

    def test_confidence_weights_user_profile_and_excludes_seen_items(self):
        model = ContentBased(self.items)
        train = pd.DataFrame({
            "u_idx": [0, 0],
            "i_idx": [0, 2],
        })
        model.fit(train, confidence=np.array([1.0, 9.0], dtype=np.float32))

        recommendations = model.recommend([0], k=2)[0]

        self.assertEqual(recommendations.tolist(), [1, 3])

    def test_recommend_supports_cold_users_and_returns_int32(self):
        model = ContentBased(self.items)
        model.fit(pd.DataFrame({"u_idx": [0], "i_idx": [0]}))

        recommendations = model.recommend([99], k=2)

        self.assertEqual(recommendations.shape, (1, 2))
        self.assertEqual(recommendations.dtype, np.int32)

    def test_new_user_recommendation_excludes_liked_games(self):
        model = ContentBased(self.items)
        model.fit(pd.DataFrame({"u_idx": [0], "i_idx": [0]}))

        recommendations = model.recommend_for_new_user([0], k=2)[0]

        self.assertEqual(recommendations[0], 3)
        self.assertNotIn(0, recommendations)

    def test_new_user_scoring_returns_cosine_scores_for_the_full_catalog(self):
        model = ContentBased(self.items)
        model.fit(pd.DataFrame({"u_idx": [0], "i_idx": [0]}))

        scores = model.score_for_new_user([0])

        self.assertEqual(scores.shape, (4,))
        self.assertAlmostEqual(float(scores[0]), 1.0)
        self.assertGreater(float(scores[3]), float(scores[2]))

    def test_preference_tags_select_matching_games_for_new_user_profile(self):
        items = pd.DataFrame({
            "i_idx": [0, 1, 2],
            "tags": ["Action|RPG", "Puzzle", None],
        })

        liked = item_ids_matching_tags(items, ["RPG", "Puzzle"])

        self.assertEqual(liked.tolist(), [0, 1])

    def test_empty_content_rows_are_supported(self):
        items = self.items.copy()
        items.loc[:, "tags"] = ""
        items.loc[:, "description"] = ""
        model = ContentBased(items)
        model.fit(pd.DataFrame({"u_idx": [0], "i_idx": [0]}))

        self.assertEqual(model.recommend([0], k=2).shape, (1, 2))


if __name__ == "__main__":
    unittest.main()
