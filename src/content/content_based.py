"""Mô hình dựa trên nội dung cho RQ3 và người dùng mới trong demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class ContentBased:
    """Gợi ý game bằng cosine giữa TF-IDF nội dung và hồ sơ người dùng."""

    name = "ContentBased"

    def __init__(self, items: pd.DataFrame, max_features: int = 5000):
        required = {"i_idx", "tags", "description"}
        missing = required.difference(items.columns)
        if missing:
            raise ValueError(f"items thiếu các cột: {sorted(missing)}")
        if max_features < 1:
            raise ValueError("max_features phải lớn hơn 0")

        indices = items["i_idx"].to_numpy()
        if len(indices) != len(items) or not np.array_equal(
            np.sort(indices), np.arange(len(items))
        ):
            raise ValueError("i_idx phải chứa đúng các giá trị liên tục 0..n_items-1")

        self.items = items.sort_values("i_idx").reset_index(drop=True)
        self.max_features = max_features
        self.n_items = len(self.items)
        self.V: csr_matrix | None = None
        self.profiles: csr_matrix | None = None
        self._seen: dict[int, set[int]] = {}

    def _vectorize_items(self) -> None:
        """Tạo ma trận TF-IDF chuẩn hóa theo thứ tự i_idx."""
        tags = self.items["tags"].fillna("").astype(str).str.replace(
            "|", " ", regex=False
        )
        descriptions = self.items["description"].fillna("").astype(str)
        texts = (tags + " " + descriptions).tolist()

        vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            norm=None,
        )
        try:
            vectors = vectorizer.fit_transform(texts)
        except ValueError as error:
            if "empty vocabulary" not in str(error):
                raise
            self.V = csr_matrix((len(texts), 1), dtype=np.float32)
            return
        self.V = normalize(vectors, norm="l2", axis=1).tocsr()

    def fit(
        self,
        train_df: pd.DataFrame,
        confidence: np.ndarray | None = None,
    ) -> None:
        """Tạo hồ sơ người dùng bằng trung bình vector game có trọng số."""
        if not {"u_idx", "i_idx"}.issubset(train_df.columns):
            raise ValueError("train_df cần có hai cột u_idx và i_idx")
        self._vectorize_items()

        users = train_df["u_idx"].to_numpy(dtype=np.int64)
        items = train_df["i_idx"].to_numpy(dtype=np.int64)
        if (users < 0).any():
            raise ValueError("u_idx không được âm")
        if (items < 0).any() or (items >= self.n_items).any():
            raise ValueError("i_idx nằm ngoài catalog items")

        if confidence is None:
            weights = np.ones(len(train_df), dtype=np.float32)
        else:
            weights = np.asarray(confidence, dtype=np.float32).ravel()
            if weights.shape != (len(train_df),):
                raise ValueError(
                    f"confidence có shape {weights.shape}, cần {(len(train_df),)}"
                )
            if not np.isfinite(weights).all() or (weights <= 0).any():
                raise ValueError("confidence phải là các số hữu hạn lớn hơn 0")

        n_users = int(users.max()) + 1 if len(users) else 0
        user_items = csr_matrix(
            (weights, (users, items)),
            shape=(n_users, self.n_items),
            dtype=np.float32,
        )
        profiles = user_items @ self.V
        weight_sums = np.bincount(
            users, weights=weights, minlength=n_users
        ).astype(np.float32)
        inverse_sums = np.zeros_like(weight_sums)
        nonzero = weight_sums > 0
        inverse_sums[nonzero] = 1.0 / weight_sums[nonzero]
        profiles = profiles.multiply(inverse_sums[:, None])
        self.profiles = normalize(profiles, norm="l2", axis=1).tocsr()
        self._seen = train_df.groupby("u_idx")["i_idx"].apply(
            lambda values: set(values.astype(int))
        ).to_dict()

    def _top_k(self, scores: np.ndarray, k: int) -> np.ndarray:
        if not 1 <= int(k) <= self.n_items:
            raise ValueError(f"k phải trong [1, {self.n_items}], nhận {k}")
        if np.isnan(scores).any():
            raise ValueError("điểm ContentBased chứa NaN")
        if scores.shape[0] == 0:
            return np.empty((0, int(k)), dtype=np.int32)

        part = np.argpartition(-scores, int(k) - 1, axis=1)[:, :int(k)]
        part_scores = np.take_along_axis(scores, part, axis=1)
        order = np.argsort(-part_scores, axis=1, kind="stable")
        return np.take_along_axis(part, order, axis=1).astype(np.int32)

    def recommend(
        self,
        user_ids,
        k: int = 10,
        exclude_seen: bool = True,
    ) -> np.ndarray:
        """Trả top-k theo cosine, tương thích giao diện Recommender."""
        if self.profiles is None or self.V is None:
            raise RuntimeError("ContentBased: phải gọi fit trước recommend")
        user_ids = np.asarray(user_ids, dtype=np.int64).ravel()
        if (user_ids < 0).any():
            raise ValueError("user_id không được âm")

        scores = np.zeros((len(user_ids), self.n_items), dtype=np.float32)
        known_rows = np.flatnonzero(user_ids < self.profiles.shape[0])
        if len(known_rows):
            scores[known_rows] = (
                self.profiles[user_ids[known_rows]] @ self.V.T
            ).toarray()

        if exclude_seen:
            for row, user_id in enumerate(user_ids):
                seen = self._seen.get(int(user_id))
                if seen:
                    scores[row, list(seen)] = -np.inf
        return self._top_k(scores, k)

    def score_for_new_user(self, liked_i_idx) -> np.ndarray:
        """Return full-catalog cosine scores for a new user's liked games."""
        if self.V is None:
            raise RuntimeError("ContentBased: phải gọi fit trước score_for_new_user")
        liked = np.asarray(liked_i_idx, dtype=np.int64).ravel()
        if not liked.size:
            raise ValueError("liked_i_idx cần có ít nhất một game")
        if (liked < 0).any() or (liked >= self.n_items).any():
            raise ValueError("liked_i_idx nằm ngoài catalog items")
        liked = np.unique(liked)

        profile = csr_matrix(
            np.asarray(self.V[liked].mean(axis=0), dtype=np.float32)
        )
        profile = normalize(profile, norm="l2", axis=1).tocsr()
        return (profile @ self.V.T).toarray().ravel().astype(np.float32)

    def recommend_for_new_user(self, liked_i_idx, k: int = 10) -> np.ndarray:
        """Gợi ý cho người dùng mới từ các game họ chọn."""
        liked = np.unique(np.asarray(liked_i_idx, dtype=np.int64).ravel())
        scores = self.score_for_new_user(liked)[None, :]
        scores[:, liked] = -np.inf
        return self._top_k(scores, k)


def item_ids_matching_tags(items: pd.DataFrame, favorite_tags: list[str]) -> np.ndarray:
    """Return i_idx values for games sharing any selected tag."""
    selected_tags = set(favorite_tags)
    if not selected_tags:
        return np.empty(0, dtype=np.int64)
    matching = items["tags"].map(
        lambda value: bool(
            selected_tags.intersection(
                tag.strip() for tag in ("" if pd.isna(value) else str(value)).split("|")
            )
        )
    )
    return items.loc[matching, "i_idx"].to_numpy(dtype=np.int64)


def main(data_dir: str, preferences_path: str | None = None) -> None:
    data_path = Path(data_dir)
    items = pd.read_parquet(data_path / "interim" / "items.parquet")
    train = pd.read_parquet(data_path / "splits" / "train.parquet")
    model = ContentBased(items)
    model.fit(train)

    titles = items.set_index("i_idx")["title"]
    if preferences_path is not None:
        metadata = json.loads(
            Path(preferences_path).read_text(encoding="utf-8")
        )
        if (
            not isinstance(metadata, dict)
            or metadata.get("schema_version") != 1
            or not isinstance(metadata.get("favorite_tags"), list)
            or any(not isinstance(tag, str) for tag in metadata["favorite_tags"])
        ):
            raise ValueError(f"File preference không đúng định dạng: {preferences_path}")
        favorite_tags = metadata["favorite_tags"]
        liked = item_ids_matching_tags(items, favorite_tags)
        if not liked.size:
            raise ValueError(
                f"Không có game nào khớp favorite_tags trong {preferences_path}."
            )
        recommendations = model.recommend_for_new_user(
            liked, k=min(10, model.n_items)
        )[0]
        print("favorite_tags:", ", ".join(favorite_tags))
        print(f"matching games: {len(liked)}")
        print(titles.reindex(recommendations).to_string(index=False))
        return

    sample_users = np.sort(train["u_idx"].unique())[:3]
    for user_id in sample_users:
        item_ids = model.recommend([int(user_id)], k=min(10, model.n_items))[0]
        print(f"\nuser u_idx={user_id}")
        print(titles.reindex(item_ids).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_fake")
    parser.add_argument(
        "--preferences",
        help="Path to user_preferences.json for a new-user recommendation run",
    )
    args = parser.parse_args()
    main(args.data, args.preferences)
