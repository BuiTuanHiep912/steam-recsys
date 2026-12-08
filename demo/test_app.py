import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from demo.app import (
    ROLE_NEW,
    ROLE_RETURNING,
    _release_date,
    authenticate,
    filter_games,
    initialize_preferences_from_train_user,
    load_demo_accounts,
    load_games,
    load_preferences,
    load_recommendation_counts,
    load_user_profile,
    paginate_games,
    pick_demo_accounts,
    popularity_weighted_order,
    recommend_all_content_based,
    recommend_games_from_profile,
    register_account,
    save_preferences,
    select_games,
    set_favorite_tags,
    user_history,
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

    def test_fixed_profile_app_ids_map_to_catalog_item_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "user_interactions.json"
            path.write_text(
                json.dumps({
                    "schema_version": 1,
                    "catalogs": {"data_fake": {"app_ids": [123, 456]}},
                }),
                encoding="utf-8",
            )
            games = pd.DataFrame({
                "app_id": [456, 123],
                "i_idx": [8, 3],
            })

            item_ids = load_user_profile(path, games, "data_fake")

        self.assertEqual(item_ids.tolist(), [3, 8])

    def test_itemknn_ranks_full_catalog_and_places_profile_games_last(self):
        games = pd.DataFrame({
            "i_idx": [0, 1, 2, 3],
            "title": ["Seed A", "Game B", "Seed C", "Game D"],
            "description": ["Seed description", "B description", "C description", "D description"],
        })
        similarity = csr_matrix([
            [0.0, 0.4, 0.0, 0.8],
            [0.1, 0.0, 0.2, 0.1],
            [0.0, 0.1, 0.0, 0.0],
            [0.2, 0.0, 0.0, 0.0],
        ])

        class FakeRecommender:
            n_items = 4
            sim = similarity

        selected = recommend_games_from_profile(
            FakeRecommender(), games, np.array([0])
        )

        self.assertEqual(selected["i_idx"].tolist(), [3, 1, 2, 0])

    def test_games_without_descriptions_are_placed_after_described_games(self):
        games = pd.DataFrame({
            "i_idx": [0, 1, 2, 3, 4],
            "title": ["Seed", "No description A", "Described", "No description B", "No description C"],
            "description": ["Seed details", "", "Game details", None, "   "],
        })
        similarity = csr_matrix([
            [0.0, 0.9, 0.5, 0.7, 0.1],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ])

        class FakeRecommender:
            n_items = 5
            sim = similarity

        selected = recommend_games_from_profile(
            FakeRecommender(), games, np.array([0])
        )

        self.assertEqual(selected["i_idx"].tolist(), [2, 0, 1, 3, 4])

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

    def test_missing_preferences_are_initialized_from_first_train_user(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            splits_dir = data_dir / "splits"
            splits_dir.mkdir()
            pd.DataFrame({
                "u_idx": [5, 2, 2, 5],
                "i_idx": [2, 0, 1, 3],
            }).to_parquet(splits_dir / "train.parquet")
            games = pd.DataFrame({
                "i_idx": [0, 1, 2, 3],
                "app_id": [100, 101, 102, 103],
                "tags": ["Action|RPG", "Adventure", "Puzzle", "Strategy"],
            })
            path = data_dir / "user_preferences.json"

            initialize_preferences_from_train_user(path, games, data_dir)

            metadata = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(metadata["source_user_idx"], 2)
        self.assertEqual(metadata["source_app_ids"], [100, 101])
        self.assertEqual(metadata["favorite_tags"], ["Action", "Adventure", "RPG"])

    def test_existing_survey_preferences_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            path = data_dir / "user_preferences.json"
            save_preferences(path, ["Visual Novel"])

            initialize_preferences_from_train_user(
                path,
                pd.DataFrame(),
                data_dir,
            )

            self.assertEqual(load_preferences(path), ["Visual Novel"])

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



class LoginRoleTests(unittest.TestCase):
    """Đăng nhập theo vai trò: người dùng cũ (có lịch sử) và người dùng mới."""

    def setUp(self):
        # user 0: 3 game (quá ngắn), user 1: 4 game, user 2: 5 game
        self.train = pd.DataFrame({
            "u_idx": [0] * 3 + [1] * 4 + [2] * 5,
            "i_idx": [0, 1, 2] + [0, 1, 2, 3] + [1, 2, 3, 4, 5],
            "hours": [1.0, 2.0, 3.0] + [5.0, 50.0, 1.0, 9.0] + [1.0] * 5,
        })
        self.games = pd.DataFrame({
            "i_idx": range(6),
            "tags": ["RPG|Action", "RPG", "Action", "Puzzle", "RPG", None],
        })

    def test_demo_accounts_respect_history_length_and_are_reproducible(self):
        a = pick_demo_accounts(self.train, self.games, n_accounts=5,
                               min_games=4, max_games=5)
        b = pick_demo_accounts(self.train, self.games, n_accounts=5,
                               min_games=4, max_games=5)
        self.assertEqual(a["u_idx"].tolist(), [1, 2])
        self.assertEqual(a["n_games"].tolist(), [4, 5])
        pd.testing.assert_frame_equal(a, b)
        # user 1 chơi game 0,1,2,3: RPG x2, Action x2, Puzzle x1 -> hòa thì theo tên
        self.assertEqual(a.loc[0, "top_tags"], "Action, RPG, Puzzle")

    def test_no_eligible_user_gives_empty_accounts(self):
        a = pick_demo_accounts(self.train, self.games, min_games=50, max_games=60)
        self.assertTrue(a.empty)

    def test_user_history_orders_by_hours_and_rejects_unknown_user(self):
        self.assertEqual(user_history(self.train, 1).tolist(), [1, 3, 0, 2])
        with self.assertRaises(ValueError):
            user_history(self.train, 99)

    def test_itemknn_can_exclude_profile_games_for_returning_user(self):
        class Knn:
            n_items = 4
            sim = csr_matrix(np.array([
                [0, 1, 0, 3], [1, 0, 2, 0], [0, 2, 0, 0], [3, 0, 0, 0],
            ], dtype=np.float32))
        games = pd.DataFrame({"i_idx": range(4), "description": ["x"] * 4})
        ranked = recommend_games_from_profile(Knn(), games, np.array([0]),
                                              exclude_profile=True)
        self.assertEqual(ranked["i_idx"].tolist(), [3, 1, 2])

    def test_content_based_full_catalog_ranks_by_score_without_profile_games(self):
        class Cb:
            def score_for_new_user(self, liked):
                return np.array([0.9, 0.1, 0.8, 0.5], dtype=np.float32)
        games = pd.DataFrame({"i_idx": range(4)})
        ranked = recommend_all_content_based(Cb(), games, np.array([0]))
        self.assertEqual(ranked["i_idx"].tolist(), [2, 3, 1])
        with self.assertRaises(ValueError):
            recommend_all_content_based(Cb(), games, np.array([], dtype=np.int64))


class AccountTests(unittest.TestCase):
    """Đăng nhập bằng tài khoản demo (người cũ) và tài khoản vừa tạo (người mới)."""

    def setUp(self):
        self.demo = {"nguoichoi01": {"username": "nguoichoi01", "password": "steam01",
                                     "u_idx": 7}}
        self.store = {}

    def register(self, username="alice", password="pass1", confirm=None):
        return register_account(self.store, username, password,
                                password if confirm is None else confirm, self.demo)

    def test_demo_account_logs_in_as_returning_user(self):
        account = authenticate("nguoichoi01", "steam01", self.demo, self.store)
        self.assertEqual(account, {"role": ROLE_RETURNING, "username": "nguoichoi01",
                                   "u_idx": 7})
        self.assertIsNone(authenticate("nguoichoi01", "sai", self.demo, self.store))

    def test_new_account_has_no_tags_until_chosen_after_login(self):
        self.assertIsNone(self.register())
        self.assertNotIn("pass1", repr(self.store))           # không lưu mật khẩu rõ
        account = authenticate(" alice ", "pass1", self.demo, self.store)
        self.assertEqual(account["role"], ROLE_NEW)
        self.assertIsNone(account["favorite_tags"])           # -> hỏi sau đăng nhập
        set_favorite_tags(self.store, "alice", ["RPG", "Indie"])
        self.assertEqual(authenticate("alice", "pass1", self.demo, self.store)
                         ["favorite_tags"], ["RPG", "Indie"])
        set_favorite_tags(self.store, "alice", [])            # bỏ trống là hợp lệ
        self.assertEqual(authenticate("alice", "pass1", self.demo, self.store)
                         ["favorite_tags"], [])
        self.assertIsNone(authenticate("alice", "pass2", self.demo, self.store))
        self.assertIsNone(authenticate("bob", "pass1", self.demo, self.store))

    def test_registration_validation(self):
        self.assertIn("ít nhất", self.register(username="ab"))
        self.assertIn("khoảng trắng", self.register(username="a b c"))
        self.assertIn("đã tồn tại", self.register(username="NguoiChoi01"))
        self.assertIn("ít nhất", self.register(password="123"))
        self.assertIn("không khớp", self.register(confirm="khac"))
        self.assertEqual(self.store, {})
        self.assertIsNone(self.register())
        self.assertIn("đã tồn tại", self.register())

    def test_demo_accounts_file_is_read_per_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "accounts.json"
            path.write_text(json.dumps({"schema_version": 1, "catalogs": {
                "data": [{"username": "u1", "password": "p", "u_idx": 3}]}}),
                encoding="utf-8")
            self.assertEqual(load_demo_accounts(path, "data")["u1"]["u_idx"], 3)
            with self.assertRaises(ValueError):
                load_demo_accounts(path, "data_fake")


class PopularityFallbackTests(unittest.TestCase):
    """Người mới không chọn chủ đề: ngẫu nhiên có trọng số theo độ phổ biến."""

    def test_order_is_a_permutation_reproducible_and_zero_weight_last(self):
        pop = np.array([0, 5, 0, 1, 100])
        a = popularity_weighted_order(pop, seed=1)
        self.assertEqual(sorted(a.tolist()), [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(a, popularity_weighted_order(pop, seed=1))
        self.assertEqual(set(a[-2:].tolist()), {0, 2})       # w = 0 nằm cuối

    def test_only_the_popular_pool_is_shuffled(self):
        # pool 3 game phổ biến nhất {4, 1, 3} được xáo; còn lại theo độ phổ biến
        pop = np.array([2, 50, 1, 40, 60, 3])
        orders = {tuple(popularity_weighted_order(pop, seed=s, pool_size=3))
                  for s in range(50)}
        self.assertGreater(len(orders), 1)                  # thật sự ngẫu nhiên
        for o in orders:
            self.assertEqual(set(o[:3]), {4, 1, 3})
            self.assertEqual(list(o[3:]), [5, 0, 2])

    def test_popular_games_come_first_more_often(self):
        pop = np.array([1, 1000])
        first = [popularity_weighted_order(pop, seed=s)[0] for s in range(200)]
        self.assertGreater(first.count(1), 190)             # ~99,9% theo lý thuyết

if __name__ == "__main__":
    unittest.main()
