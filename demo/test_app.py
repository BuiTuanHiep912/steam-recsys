import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from demo.app import (
    _release_date,
    filter_games,
    load_games,
    load_preferences,
    load_recommendation_counts,
    paginate_games,
    save_preferences,
    select_games,
)


class GameSelectionTests(unittest.TestCase):
    def setUp(self):
        self.games = pd.DataFrame({
            "title": [f"Game {index}" for index in range(12)],
            "date_release": list(range(12)),
            "tags": [
                "Action|RPG" if index % 2 == 0 else "Puzzle|Casual"
                for index in range(12)
            ],
            "price_final": [float(index) for index in range(12)],
        })
        self.games.loc[10, "title"] = "Counter-Strike"

    def test_default_shows_first_ten_in_dataset_order(self):
        selected = select_games(self.games, sort_newest=False)

        self.assertEqual(len(selected), 10)
        self.assertEqual(selected["title"].tolist(), self.games["title"].head(10).tolist())

    def test_newest_is_the_default_sort(self):
        selected = select_games(self.games)

        self.assertEqual(selected["date_release"].tolist(), list(range(11, 1, -1)))

    def test_search_is_case_insensitive_and_literal(self):
        selected = select_games(self.games, query="counter-strike")

        self.assertEqual(selected["title"].tolist(), ["Counter-Strike"])

    def test_tag_filter_matches_any_selected_tag_and_price_bounds_are_inclusive(self):
        selected = filter_games(
            self.games,
            tags=["Action", "Puzzle"],
            price_range=(5.0, 6.0),
        )

        self.assertEqual(selected["title"].tolist(), ["Game 5", "Game 6"])

    def test_price_filter_can_be_skipped(self):
        selected = filter_games(self.games, tags=["Action"], price_range=None)

        self.assertEqual(
            selected["title"].tolist(),
            ["Game 0", "Game 2", "Game 4", "Game 6", "Game 8", "Counter-Strike"],
        )

    def test_newest_sort_shows_latest_releases_first(self):
        selected = select_games(self.games, sort_newest=True)

        self.assertEqual(selected["date_release"].tolist(), list(range(11, 1, -1)))

    def test_pagination_returns_ten_rows_and_clamps_page_number(self):
        ordered = select_games(self.games, limit=None)

        first_page, first_number, total_pages = paginate_games(ordered, 0)
        second_page, second_number, _ = paginate_games(ordered, 1)
        last_page, last_number, _ = paginate_games(ordered, 20)

        self.assertEqual(len(first_page), 10)
        self.assertEqual(len(second_page), 2)
        self.assertEqual(first_number, 0)
        self.assertEqual(second_number, 1)
        self.assertEqual(total_pages, 2)
        self.assertEqual(last_number, 1)

    def test_release_date_handles_processed_and_unix_timestamps(self):
        self.assertEqual(_release_date(1692835), "24/08/2023")
        self.assertEqual(_release_date(1692835200), "24/08/2023")

    def test_recommendation_counts_use_interactions_when_available(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            interim_dir = data_dir / "interim"
            interim_dir.mkdir()
            pd.DataFrame({"i_idx": [0, 1, 1, 2, 1]}).to_parquet(
                interim_dir / "interactions.parquet"
            )

            counts = load_recommendation_counts(str(data_dir))

        self.assertEqual(int(counts.loc[1]), 3)
        self.assertEqual(int(counts.loc[2]), 1)

    def test_game_loader_returns_requested_identity_column(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "items.parquet"
            pd.DataFrame({
                "i_idx": [7],
                "app_id": [123],
                "title": ["Test game"],
            }).to_parquet(path)

            games = load_games(str(path), ("i_idx", "title"))

        self.assertEqual(games.loc[0, "i_idx"], 7)
        self.assertEqual(games.loc[0, "title"], "Test game")

    def test_preferences_round_trip_as_json_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "user_preferences.json"
            self.assertIsNone(load_preferences(path))

            save_preferences(path, ["Action", "RPG"])

            self.assertEqual(load_preferences(path), ["Action", "RPG"])
            metadata = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(metadata["schema_version"], 1)
        self.assertEqual(metadata["favorite_tags"], ["Action", "RPG"])
        self.assertIn("updated_at", metadata)

    def test_recommendation_counts_fall_back_to_all_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            splits_dir = data_dir / "splits"
            splits_dir.mkdir()
            for split, ids in (
                ("train", [0, 1]),
                ("valid", [1]),
                ("test", [1, 2]),
            ):
                pd.DataFrame({"i_idx": ids}).to_parquet(
                    splits_dir / f"{split}.parquet"
                )

            counts = load_recommendation_counts(str(data_dir))

        self.assertEqual(int(counts.loc[0]), 1)
        self.assertEqual(int(counts.loc[1]), 3)
        self.assertEqual(int(counts.loc[2]), 1)


if __name__ == "__main__":
    unittest.main()
