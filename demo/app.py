"""Homepage for browsing Steam games from the processed item catalog."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.content.content_based import (
    ContentBased,
    item_ids_matching_tags,
)
from src.models.knn import ItemKNN


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ITEM_COLUMNS = [
    "i_idx", "app_id", "title", "date_release", "price_final",
    "win", "mac", "linux", "tags", "description",
]
PAGE_SIZE = 10
PREFERENCES_SCHEMA_VERSION = 1

ROLE_RETURNING = "returning"   # người dùng cũ: có lịch sử trong tập train
ROLE_NEW = "new"               # người dùng mới: chưa có lịch sử, khai báo tag
DEMO_ACCOUNT_COUNT = 6
DEMO_ACCOUNT_SEED = 42
MODE_ITEMKNN = "ItemKNN · toàn bộ game"
MODE_CONTENT_ALL = "ContentBased · toàn bộ game"
MODE_CONTENT_NEW = "ContentBased · game mới phát hành"
MODE_POPULAR_RANDOM = "Phổ biến · ngẫu nhiên theo độ phổ biến"
POPULAR_POOL_SIZE = 100
DEMO_ACCOUNTS_PATH = Path(__file__).with_name("demo_accounts.json")
MIN_USERNAME_LENGTH = 3
MIN_PASSWORD_LENGTH = 4
SESSION_KEYS_ON_LOGOUT = (
    "role", "account_u_idx", "username", "user_preferences", "popular_seed",
    "edit_favorite_tags",
    "preferences_survey_completed",
    "recommendation_mode", "page_number", "browse_filters", "selected_game_app_id",
    "game_search", "game_tags", "game_price_range", "favorite_tags_survey",
)


def _items_path() -> Path:
    for relative_path in (
        Path("data/interim/items.parquet"),
        Path("data_fake/interim/items.parquet"),
    ):
        path = PROJECT_ROOT / relative_path
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Không tìm thấy data/interim/items.parquet hoặc "
        "data_fake/interim/items.parquet. Hãy chạy tiền xử lý dữ liệu trước."
    )


@st.cache_data(show_spinner="Đang tải danh sách game...")
def load_games(path: str, columns: tuple[str, ...]) -> pd.DataFrame:
    """Load only the columns used by the homepage and cache the result."""
    return pd.read_parquet(path, columns=list(columns))


@st.cache_data(show_spinner="Đang tải lượt đề xuất...")
def load_recommendation_counts(data_dir: str) -> pd.Series:
    data_path = Path(data_dir)
    interactions_path = data_path / "interim" / "interactions.parquet"
    if interactions_path.is_file():
        interaction_ids = pd.read_parquet(
            interactions_path, columns=["i_idx"]
        )["i_idx"]
        return interaction_ids.value_counts()

    split_paths = [
        data_path / "splits" / f"{split}.parquet"
        for split in ("train", "valid", "test")
    ]
    if all(path.is_file() for path in split_paths):
        counts = [
            pd.read_parquet(path, columns=["i_idx"])["i_idx"].value_counts()
            for path in split_paths
        ]
        return pd.concat(counts).groupby(level=0).sum().astype("int64")

    raise FileNotFoundError(
        f"Không tìm thấy interactions.parquet hoặc đủ train/valid/test trong {data_path}."
    )


def _training_interactions_path(data_root: Path) -> Path:
    for path in (
        data_root / "splits" / "train.parquet",
        data_root / "interim" / "interactions.parquet",
    ):
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Không tìm thấy train.parquet hoặc interactions.parquet trong {data_root}."
    )


@st.cache_resource(show_spinner="Đang tải mô hình ItemKNN...")
def load_itemknn_recommender(data_dir: str, n_items: int) -> ItemKNN:
    """Fit ItemKNN from training interactions."""
    data_root = Path(data_dir)
    train_path = _training_interactions_path(data_root)
    train = pd.read_parquet(train_path, columns=["u_idx", "i_idx"])
    if train.empty:
        raise ValueError(
            f"Tập tương tác dùng để huấn luyện ItemKNN đang trống: {train_path}"
        )
    maps_path = data_root / "interim" / "maps.json"
    if maps_path.is_file():
        maps = json.loads(maps_path.read_text(encoding="utf-8"))
        n_users = int(maps["n_users"])
    else:
        n_users = int(train["u_idx"].max()) + 1
    recommender = ItemKNN(n_users, n_items, k_neighbors=200)
    recommender.fit(train)
    return recommender


@st.cache_resource(show_spinner="Đang tải mô hình ContentBased...")
def load_content_based(items_path: str, data_dir: str) -> ContentBased:
    """Fit ContentBased on the catalog and available training interactions."""
    data_root = Path(data_dir)
    train_path = _training_interactions_path(data_root)
    train = pd.read_parquet(train_path, columns=["u_idx", "i_idx"])
    if train.empty:
        raise ValueError(
            f"Tập tương tác huấn luyện ContentBased đang trống: {train_path}"
        )
    items = pd.read_parquet(
        items_path, columns=["i_idx", "tags", "description"]
    )
    recommender = ContentBased(items)
    recommender.fit(train)
    return recommender


@st.cache_data(show_spinner="Đang tải lịch sử người chơi...")
def load_train_interactions(data_dir: str) -> pd.DataFrame:
    """Tương tác huấn luyện (u_idx, i_idx, hours) — nguồn của tài khoản demo."""
    train_path = _training_interactions_path(Path(data_dir))
    return pd.read_parquet(train_path, columns=["u_idx", "i_idx", "hours"])


def pick_demo_accounts(
    train: pd.DataFrame,
    games: pd.DataFrame,
    n_accounts: int = DEMO_ACCOUNT_COUNT,
    min_games: int = 8,
    max_games: int = 30,
    seed: int = DEMO_ACCOUNT_SEED,
) -> pd.DataFrame:
    """Chọn cố định vài người chơi THẬT trong tập train làm tài khoản "người dùng cũ".

    Lịch sử 8-30 game: đủ dài để gợi ý có nghĩa, đủ ngắn để người xem đọc được.
    Seed cố định nên mỗi lần mở demo là cùng các tài khoản.
    Trả về: u_idx, n_games, top_tags (ba tag xuất hiện nhiều nhất trong lịch sử).
    """
    sizes = train.groupby("u_idx")["i_idx"].nunique()
    pool = np.sort(sizes[(sizes >= min_games) & (sizes <= max_games)].index.to_numpy())
    if not len(pool):
        return pd.DataFrame(columns=["u_idx", "n_games", "top_tags"])
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(pool, size=min(n_accounts, len(pool)), replace=False))

    tags_by_item = games.set_index("i_idx")["tags"]
    rows = []
    for u_idx in chosen:
        items = train.loc[train["u_idx"].eq(u_idx), "i_idx"].unique()
        counts: dict[str, int] = {}
        for value in tags_by_item.reindex(items).dropna():
            for tag in str(value).split("|"):
                tag = tag.strip()
                if tag:
                    counts[tag] = counts.get(tag, 0) + 1
        top = sorted(counts, key=lambda tag: (-counts[tag], tag))[:3]
        rows.append({"u_idx": int(u_idx), "n_games": int(len(items)),
                     "top_tags": ", ".join(top)})
    return pd.DataFrame(rows)


def user_history(train: pd.DataFrame, u_idx: int) -> np.ndarray:
    """i_idx người dùng đã tương tác trong train, giờ chơi nhiều nhất trước."""
    rows = train.loc[train["u_idx"].eq(u_idx), ["i_idx", "hours"]]
    if rows.empty:
        raise ValueError(f"Người dùng u_idx={u_idx} không có lịch sử trong tập train.")
    rows = rows.sort_values(["hours", "i_idx"], ascending=[False, True], kind="stable")
    return rows["i_idx"].drop_duplicates().to_numpy(dtype=np.int64)


def load_demo_accounts(path: Path, catalog: str) -> dict[str, dict]:
    """Tài khoản người dùng cũ của một catalog: {username -> {password, u_idx, ...}}."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"File tài khoản demo không đúng định dạng: {path}")
    accounts = data.get("catalogs", {}).get(catalog)
    if not isinstance(accounts, list):
        raise ValueError(
            f"Chưa có tài khoản demo cho bộ dữ liệu {catalog}. "
            "Chạy: python -m demo.make_demo_accounts"
        )
    return {a["username"]: a for a in accounts}


def hash_password(password: str, salt: bytes | None = None) -> tuple[bytes, bytes]:
    """PBKDF2 để không giữ mật khẩu dạng rõ trong bộ nhớ server."""
    salt = salt if salt is not None else secrets.token_bytes(16)
    return salt, hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)


def register_account(
    store: dict[str, dict],
    username: str,
    password: str,
    confirm: str,
    demo_accounts: dict[str, dict],
) -> str | None:
    """Tạo tài khoản người dùng mới trong `store`. Trả về thông báo lỗi, None nếu thành công."""
    username = username.strip()
    if len(username) < MIN_USERNAME_LENGTH:
        return f"Tên đăng nhập cần ít nhất {MIN_USERNAME_LENGTH} ký tự."
    if any(ch.isspace() for ch in username):
        return "Tên đăng nhập không được chứa khoảng trắng."
    if username.lower() in {name.lower() for name in (*demo_accounts, *store)}:
        return "Tên đăng nhập đã tồn tại."
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"Mật khẩu cần ít nhất {MIN_PASSWORD_LENGTH} ký tự."
    if password != confirm:
        return "Mật khẩu nhập lại không khớp."
    salt, digest = hash_password(password)
    # favorite_tags = None: chưa trả lời khảo sát -> hỏi ở lần đăng nhập đầu.
    store[username] = {"salt": salt, "hash": digest, "favorite_tags": None}
    return None


def set_favorite_tags(store: dict[str, dict], username: str, tags: list[str]) -> None:
    """Lưu chủ đề yêu thích; danh sách RỖNG là hợp lệ (gợi ý theo độ phổ biến)."""
    if username not in store:
        raise KeyError(f"Không có tài khoản {username}")
    store[username]["favorite_tags"] = list(tags)


def popularity_weighted_order(
    popularity: np.ndarray, seed: int, pool_size: int = POPULAR_POOL_SIZE,
) -> np.ndarray:
    """Thứ tự i_idx cho người dùng không có hồ sơ: ngẫu nhiên trong nhóm phổ biến.

    * `pool_size` game phổ biến nhất được XÁO có trọng số theo độ phổ biến (lấy mẫu
      không hoàn lại Efraimidis-Spirakis: khóa = ln(u) / w, xếp giảm dần) -> mỗi
      phiên một danh sách khác nhau nhưng luôn là game phổ biến, game càng phổ biến
      càng dễ đứng đầu.
    * Các game còn lại xếp sau theo độ phổ biến giảm dần.

    Không xáo trên toàn catalog: game đứng đầu chỉ chiếm ~0,5% tổng lượt chơi, nên
    lấy mẫu trên cả 14 nghìn game cho ra game hạng 500-9000 — không còn "phổ biến".
    Cùng seed -> cùng thứ tự.
    """
    weights = np.asarray(popularity, dtype=np.float64)
    by_popularity = np.argsort(-weights, kind="stable")
    pool = by_popularity[:pool_size]
    pool = pool[weights[pool] > 0]
    rng = np.random.default_rng(seed)
    keys = np.log(rng.random(len(pool))) / weights[pool]
    shuffled = pool[np.argsort(-keys, kind="stable")]
    rest = by_popularity[~np.isin(by_popularity, shuffled)]
    return np.concatenate([shuffled, rest]).astype(np.int64)


def authenticate(
    username: str,
    password: str,
    demo_accounts: dict[str, dict],
    registered: dict[str, dict],
) -> dict | None:
    """Đăng nhập. Tài khoản demo -> người dùng cũ; tài khoản vừa tạo -> người dùng mới."""
    username = username.strip()
    demo = demo_accounts.get(username)
    if demo is not None:
        if hmac.compare_digest(password, str(demo["password"])):
            return {"role": ROLE_RETURNING, "username": username, "u_idx": int(demo["u_idx"])}
        return None
    new = registered.get(username)
    if new is not None:
        _, digest = hash_password(password, new["salt"])
        if hmac.compare_digest(digest, new["hash"]):
            tags = new["favorite_tags"]
            return {"role": ROLE_NEW, "username": username,
                    "favorite_tags": None if tags is None else list(tags)}
    return None


@st.cache_resource
def registered_accounts_store() -> tuple[dict[str, dict], threading.Lock]:
    """Tài khoản người dùng mới: chỉ nằm trong bộ nhớ server, mất khi tắt server.

    cache_resource dùng chung cho MỌI phiên (tab) của cùng một server, nên tạo ở
    tab này đăng nhập được ở tab khác. Khóa để hai phiên không ghi cùng lúc.
    """
    return {}, threading.Lock()


def recommend_all_content_based(
    recommender: ContentBased,
    games: pd.DataFrame,
    profile_item_ids: np.ndarray,
) -> pd.DataFrame:
    """Xếp hạng TOÀN catalog theo cosine nội dung, bỏ các game trong hồ sơ."""
    profile_item_ids = np.asarray(profile_item_ids, dtype=np.int64).ravel()
    if not profile_item_ids.size:
        raise ValueError("Không có game nào khớp với tag sở thích đã lưu.")
    scores = recommender.score_for_new_user(profile_item_ids)
    ranked = games.loc[~games["i_idx"].isin(profile_item_ids)].copy()
    ranked["_content_score"] = ranked["i_idx"].map(
        pd.Series(scores, index=pd.RangeIndex(len(scores)))
    )
    return (
        ranked.sort_values("_content_score", ascending=False, kind="stable")
        .drop(columns="_content_score")
        .reset_index(drop=True)
    )


def load_new_release_cutoff(data_dir: Path) -> int:
    maps_path = data_dir / "interim" / "maps.json"
    if not maps_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy metadata cutoff: {maps_path}")
    maps = json.loads(maps_path.read_text(encoding="utf-8"))
    cutoff = maps.get("cutoff_train")
    if not isinstance(cutoff, int) or isinstance(cutoff, bool):
        raise ValueError(f"cutoff_train không hợp lệ trong {maps_path}")
    return cutoff


def initialize_preferences_from_train_user(
    path: Path,
    games: pd.DataFrame,
    data_dir: Path,
) -> None:
    """Create initial preferences from the first train user's interacted games."""
    if path.exists():
        return

    train_path = _training_interactions_path(data_dir)
    train = pd.read_parquet(train_path, columns=["u_idx", "i_idx"])
    if train.empty:
        raise ValueError(f"Tập tương tác huấn luyện đang trống: {train_path}")
    first_user = int(train["u_idx"].min())
    item_ids = np.sort(
        train.loc[train["u_idx"].eq(first_user), "i_idx"].unique()
    )
    games_by_id = games.set_index("i_idx")
    source_games = games_by_id.loc[item_ids]
    favorite_tags = sorted({
        tag.strip()
        for value in source_games["tags"].dropna()
        for tag in str(value).split("|")
        if tag.strip()
    })
    metadata = {
        "schema_version": PREFERENCES_SCHEMA_VERSION,
        "favorite_tags": favorite_tags,
        "source": "first_train_user",
        "source_user_idx": first_user,
        "source_app_ids": source_games["app_id"].astype(int).tolist(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_user_profile(path: Path, games: pd.DataFrame, catalog: str) -> np.ndarray:
    """Load fixed profile app_ids and map them to this catalog's i_idx values."""
    profile = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or profile.get("schema_version") != 1:
        raise ValueError(f"Profile tương tác không đúng định dạng: {path}")
    catalogs = profile.get("catalogs")
    if not isinstance(catalogs, dict) or catalog not in catalogs:
        raise ValueError(f"Profile không có tương tác cho bộ dữ liệu {catalog}.")
    catalog_profile = catalogs[catalog]
    if not isinstance(catalog_profile, dict):
        raise ValueError(f"Profile catalog {catalog} không đúng định dạng.")
    app_ids = catalog_profile.get("app_ids")
    if not isinstance(app_ids, list) or not app_ids or any(
        not isinstance(app_id, int) or isinstance(app_id, bool)
        for app_id in app_ids
    ):
        raise ValueError(f"Danh sách app_id trong profile {catalog} không hợp lệ.")
    if len(set(app_ids)) != len(app_ids):
        raise ValueError(f"Danh sách app_id trong profile {catalog} bị trùng.")

    item_ids_by_app_id = games.set_index("app_id")["i_idx"]
    missing = [app_id for app_id in app_ids if app_id not in item_ids_by_app_id.index]
    if missing:
        raise ValueError(
            f"{len(missing)} app_id trong profile không có trong catalog {catalog}: "
            f"{missing[:5]}"
        )
    return item_ids_by_app_id.loc[app_ids].to_numpy(dtype=np.int64)


def load_preferences(path: Path) -> list[str] | None:
    if not path.is_file():
        return None
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(metadata, dict)
        or metadata.get("schema_version") != PREFERENCES_SCHEMA_VERSION
    ):
        raise ValueError(f"Metadata sở thích không đúng định dạng: {path}")
    favorite_tags = metadata.get("favorite_tags")
    if not isinstance(favorite_tags, list) or any(
        not isinstance(tag, str) for tag in favorite_tags
    ):
        raise ValueError(f"Metadata favorite_tags không hợp lệ: {path}")
    return favorite_tags


def save_preferences(path: Path, favorite_tags: list[str]) -> None:
    metadata = {
        "schema_version": PREFERENCES_SCHEMA_VERSION,
        "favorite_tags": favorite_tags,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def select_games(
    games: pd.DataFrame,
    query: str = "",
    sort_newest: bool = True,
    limit: int | None = 10,
) -> pd.DataFrame:
    """Filter by title, optionally sort newest first, then limit the results."""
    selected = games
    query = query.strip()
    if query:
        selected = selected.loc[
            selected["title"].str.contains(query, case=False, regex=False, na=False)
        ]
    if sort_newest:
        selected = selected.sort_values(
            "date_release", ascending=False, kind="stable"
        )
    return selected if limit is None else selected.head(limit)


def recommend_games_from_profile(
    recommender: ItemKNN,
    games: pd.DataFrame,
    profile_item_ids: np.ndarray,
    exclude_profile: bool = False,
) -> pd.DataFrame:
    """Rank the full catalog by ItemKNN score, placing profile games last.

    exclude_profile=True bỏ hẳn game trong hồ sơ (người dùng cũ đã chơi chúng).
    """
    profile_item_ids = np.asarray(profile_item_ids, dtype=np.int64).ravel()
    if not profile_item_ids.size:
        raise ValueError("Profile phải có ít nhất một game đã tương tác.")
    if recommender.sim is None:
        raise RuntimeError("ItemKNN phải được fit trước khi tạo gợi ý.")
    if (
        profile_item_ids.min() < 0
        or profile_item_ids.max() >= recommender.n_items
    ):
        raise ValueError("i_idx trong profile nằm ngoài catalog ItemKNN.")
    scores = np.asarray(
        recommender.sim[profile_item_ids].sum(axis=0)
    ).ravel()
    scores[profile_item_ids] = -np.inf
    item_ids = np.argsort(-scores, kind="stable")
    if exclude_profile:
        item_ids = item_ids[~np.isin(item_ids, profile_item_ids)]
    ranked = games.set_index("i_idx").loc[item_ids].reset_index()
    has_description = (
        ranked["description"]
        .fillna("")
        .astype("string")
        .str.strip()
        .ne("")
    )
    ranked["_has_description"] = has_description
    return (
        ranked.sort_values("_has_description", ascending=False, kind="stable")
        .drop(columns="_has_description")
        .reset_index(drop=True)
    )


def recommend_new_releases_content_based(
    recommender: ContentBased,
    games: pd.DataFrame,
    profile_item_ids: np.ndarray,
    cutoff_timestamp: int,
) -> pd.DataFrame:
    """Rank only games released at/after the training cutoff by content cosine."""
    profile_item_ids = np.asarray(profile_item_ids, dtype=np.int64).ravel()
    if not profile_item_ids.size:
        raise ValueError("Không có game nào khớp với tag sở thích đã lưu.")
    scores = recommender.score_for_new_user(profile_item_ids)

    new_games = games.loc[games["date_release"] >= cutoff_timestamp].copy()
    if new_games.empty:
        return new_games.reset_index(drop=True)
    new_games["_content_score"] = new_games["i_idx"].map(
        pd.Series(scores, index=pd.RangeIndex(len(scores)))
    )
    ranked = new_games.sort_values(
        "_content_score", ascending=False, kind="stable"
    ).drop(columns="_content_score")
    has_description = (
        ranked["description"]
        .fillna("")
        .astype("string")
        .str.strip()
        .ne("")
    )
    ranked["_has_description"] = has_description
    return (
        ranked.sort_values("_has_description", ascending=False, kind="stable")
        .drop(columns="_has_description")
        .reset_index(drop=True)
    )


def paginate_games(
    games: pd.DataFrame,
    page_number: int,
) -> tuple[pd.DataFrame, int, int]:
    total_pages = max(1, (len(games) + PAGE_SIZE - 1) // PAGE_SIZE)
    page_number = min(max(page_number, 0), total_pages - 1)
    start = page_number * PAGE_SIZE
    return games.iloc[start:start + PAGE_SIZE], page_number, total_pages


def filter_games(
    games: pd.DataFrame,
    tags: list[str],
    price_range: tuple[float, float] | None,
) -> pd.DataFrame:
    selected = games
    if tags:
        selected_tags = set(tags)
        has_selected_tag = selected["tags"].map(
            lambda value: bool(
                selected_tags.intersection(_text(value).split("|"))
            )
        )
        selected = selected.loc[has_selected_tag]
    if price_range is not None:
        prices = pd.to_numeric(selected["price_final"], errors="coerce")
        selected = selected.loc[prices.between(*price_range)]
    return selected


def _release_date(timestamp: int) -> str:
    if pd.isna(timestamp) or int(timestamp) < 0:
        return "Chưa rõ ngày phát hành"
    timestamp = int(timestamp)
    if timestamp < 100_000_000:
        # Some processed Steam rows store Unix seconds divided by 1000.
        timestamp = ((timestamp * 1000 + 43_200) // 86_400) * 86_400
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%d/%m/%Y")


def _text(value: object) -> str:
    return "" if pd.isna(value) else str(value)


def _price_label(value: object) -> str:
    if pd.isna(value):
        return "Chưa rõ giá"
    price = float(value)
    return "Miễn phí" if price <= 0 else f"${price:.2f}"


def _platforms(game: pd.Series) -> str:
    platforms = [
        name for name, available in (
            ("Windows", game["win"]),
            ("macOS", game["mac"]),
            ("Linux", game["linux"]),
        )
        if not pd.isna(available) and bool(available)
    ]
    return " · ".join(platforms) if platforms else "Chưa có thông tin nền tảng"


def _render_game(game: pd.Series) -> bool:
    title = escape(_text(game["title"]))
    description = _text(game["description"]).strip()
    if not description:
        description = "Chưa có mô tả cho trò chơi này."
    if len(description) > 180:
        description = f"{description[:177]}..."
    description = escape(description)

    tags = [
        escape(tag.strip())
        for tag in _text(game["tags"]).split("|")
        if tag.strip()
    ][:3]
    tags_markup = "".join(f'<span class="game-tag">{tag}</span>' for tag in tags)

    price_label = _price_label(game["price_final"])
    st.markdown(
        f"""
        <article class="game-card">
          <div class="game-card-top">
            <span class="game-label">STEAM</span>
            <span class="game-price">{price_label}</span>
          </div>
          <h3>{title}</h3>
          <p class="game-description">{description}</p>
          <div class="game-tags">{tags_markup}</div>
          <div class="game-meta">
            <span>◷ {_release_date(int(game["date_release"]))}</span>
            <span>{escape(_platforms(game))}</span>
          </div>
        </article>
        """,
        unsafe_allow_html=True,
    )
    return st.button(
        "Xem chi tiết",
        key=f"game-details-{int(game['app_id'])}",
        use_container_width=True,
    )


def _clear_selected_game() -> None:
    st.session_state.pop("selected_game_app_id", None)


def _logout() -> None:
    for key in SESSION_KEYS_ON_LOGOUT:
        st.session_state.pop(key, None)


def _show_login(demo_accounts: dict[str, dict]) -> None:
    st.markdown('<h2 class="section-heading">Đăng nhập</h2>', unsafe_allow_html=True)
    flash = st.session_state.pop("auth_flash", None)
    if flash:
        st.success(flash)
    with st.form("login_form"):
        username = st.text_input("Tên đăng nhập", key="login_username")
        password = st.text_input("Mật khẩu", type="password", key="login_password")
        submitted = st.form_submit_button("Đăng nhập", type="primary",
                                          use_container_width=True)
    if submitted:
        store, lock = registered_accounts_store()
        with lock:
            account = authenticate(username, password, demo_accounts, store)
        if account is None:
            st.error("Sai tên đăng nhập hoặc mật khẩu.")
        else:
            st.session_state.role = account["role"]
            st.session_state.username = account["username"]
            if account["role"] == ROLE_RETURNING:
                st.session_state.account_u_idx = account["u_idx"]
                st.session_state.recommendation_mode = MODE_ITEMKNN
            else:
                # None -> chưa khảo sát: hộp chọn chủ đề hiện sau khi đăng nhập.
                st.session_state.user_preferences = account["favorite_tags"]
                st.session_state.popular_seed = secrets.randbelow(2**31)
            st.rerun()
    st.caption("Tài khoản người dùng cũ có sẵn được liệt kê trong demo/README.md.")
    if st.button("Chưa có tài khoản? Tạo tài khoản mới", key="goto_register"):
        st.session_state.auth_page = "register"
        st.rerun()


def _show_register(demo_accounts: dict[str, dict]) -> None:
    st.markdown('<h2 class="section-heading">Tạo tài khoản mới</h2>',
                unsafe_allow_html=True)
    st.markdown(
        '<p class="section-caption">Tài khoản mới chưa có lịch sử chơi. Bạn sẽ '
        "chọn chủ đề yêu thích sau khi đăng nhập (có thể bỏ qua). Tài khoản chỉ được "
        "lưu tạm khi server còn chạy.</p>",
        unsafe_allow_html=True,
    )
    with st.form("register_form"):
        username = st.text_input("Tên đăng nhập", key="register_username")
        password = st.text_input("Mật khẩu", type="password", key="register_password")
        confirm = st.text_input("Nhập lại mật khẩu", type="password",
                                key="register_confirm")
        submitted = st.form_submit_button("Tạo tài khoản", type="primary",
                                          use_container_width=True)
    if submitted:
        store, lock = registered_accounts_store()
        with lock:
            error = register_account(store, username, password, confirm,
                                     demo_accounts)
        if error:
            st.error(error)
        else:
            st.session_state.auth_flash = (
                f"Tạo tài khoản {username.strip()} thành công. Hãy đăng nhập."
            )
            st.session_state.auth_page = "login"
            st.rerun()
    if st.button("← Quay lại đăng nhập", key="goto_login"):
        st.session_state.auth_page = "login"
        st.rerun()


def _show_account_bar(role: str, username: str, account_u_idx: int | None) -> None:
    if role == ROLE_NEW:
        info_col, tags_col, logout_col = st.columns([3, 1.2, 1])
        with tags_col:
            if st.button("Đổi chủ đề yêu thích", use_container_width=True,
                         key="edit_tags"):
                st.session_state.edit_favorite_tags = True
                st.rerun()
    else:
        info_col, logout_col = st.columns([4, 1])
    with info_col:
        if role == ROLE_RETURNING:
            label = (f"Đang đăng nhập: **{username}** · người dùng cũ "
                     f"(người chơi #{account_u_idx} trong tập huấn luyện)")
        else:
            label = f"Đang đăng nhập: **{username}** · người dùng mới"
        st.markdown(label)
    with logout_col:
        if st.button("Đăng xuất", use_container_width=True, key="logout"):
            _logout()
            st.rerun()


@st.dialog("Chọn chủ đề yêu thích", dismissible=False)
def _show_favorite_tags_dialog(tag_options: list[str], current: list[str]) -> None:
    st.write(
        "Chọn những chủ đề game bạn thích để hệ thống gợi ý theo nội dung. "
        "Có thể **bỏ trống**: khi đó hệ thống gợi ý ngẫu nhiên theo độ phổ biến."
    )
    selected = st.multiselect(
        "Chủ đề yêu thích", tag_options,
        default=[tag for tag in current if tag in tag_options],
        placeholder="Tìm và chọn một hoặc nhiều tag (không bắt buộc)",
        key="favorite_tags_after_login",
    )
    if st.button("Lưu và tiếp tục", type="primary", use_container_width=True,
                 key="save_favorite_tags"):
        store, lock = registered_accounts_store()
        username = st.session_state.get("username", "")
        with lock:
            if username in store:
                set_favorite_tags(store, username, selected)
        st.session_state.user_preferences = list(selected)
        st.session_state.pop("edit_favorite_tags", None)
        st.session_state.pop("recommendation_mode", None)
        st.session_state.page_number = 0
        st.rerun()


@st.dialog("Khảo sát chủ đề yêu thích", dismissible=False)
def _show_preferences_survey(
    tag_options: list[str],
    saved_tags: list[str],
    preferences_path: Path,
) -> None:
    st.write("Chọn những chủ đề game bạn yêu thích để lưu cho tính năng gợi ý sau này.")
    selected_tags = st.multiselect(
        "Chủ đề yêu thích",
        tag_options,
        default=[tag for tag in saved_tags if tag in tag_options],
        placeholder="Tìm và chọn một hoặc nhiều tag",
        key="favorite_tags_survey",
    )
    if st.button("Lưu sở thích và tiếp tục", type="primary", use_container_width=True):
        try:
            save_preferences(preferences_path, selected_tags)
        except OSError as error:
            st.error(f"Không thể lưu sở thích: {error}")
        else:
            st.session_state.user_preferences = selected_tags
            st.session_state.preferences_survey_completed = True
            st.rerun()


@st.dialog("Chi tiết game", on_dismiss=_clear_selected_game)
def _show_game_details(game: pd.Series, recommendation_count: int) -> None:
    st.subheader(_text(game["title"]))
    st.write(f"**Lượt đề xuất tích cực:** {recommendation_count:,}")
    st.write(f"**Giá:** {_price_label(game['price_final'])}")
    st.write(f"**Ngày phát hành:** {_release_date(game['date_release'])}")

    st.markdown("#### Nền tảng")
    st.write(_platforms(game))
    st.markdown("#### Tag")
    tags = [tag.strip() for tag in _text(game["tags"]).split("|") if tag.strip()]
    st.write(" · ".join(tags) if tags else "Chưa có tag.")
    st.markdown("#### Mô tả")
    st.write(_text(game["description"]) or "Chưa có mô tả.")
    if st.button("Đóng", key="close-game-details", use_container_width=True):
        _clear_selected_game()
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Steam Scout | Khám phá game",
        page_icon="🎮",
        layout="wide",
    )
    st.markdown(
        """
        <style>
          .stApp { background: #0c1018; color: #eef2f8; }
          [data-testid="stHeader"] { background: rgba(12, 16, 24, .85); }
          .block-container { max-width: 1180px; padding-top: 2rem; }
          h1, h2, h3, p, label { font-family: Inter, 'Segoe UI', sans-serif; }
          .hero {
            padding: 2.2rem 2.5rem; border: 1px solid #252f40; border-radius: 22px;
            background: radial-gradient(ellipse at 82% 10%, #1c4560 0, transparent 38%),
                        linear-gradient(120deg, #151d2b, #101722 65%, #111d26);
            margin-bottom: 1.7rem;
          }
          .hero-kicker { color: #61d5b0; font-size: .78rem; font-weight: 800;
                         letter-spacing: .16em; text-transform: uppercase; }
          .hero h1 { color: #f3f6fb; font-size: clamp(2rem, 4vw, 3.2rem);
                     letter-spacing: -.045em; margin: .55rem 0 .4rem; }
          .hero p { color: #aab6c8; font-size: 1.04rem; margin: 0; }
          .section-heading { color: #eef2f8; margin: 1.3rem 0 .15rem; }
          .section-caption { color: #8592a6; font-size: .92rem; margin-bottom: 1rem; }
          .game-card {
            height: 245px; padding: 1.15rem; margin: .15rem 0 1rem;
            background: linear-gradient(145deg, #171f2d, #121923);
            border: 1px solid #273143; border-radius: 16px;
            display: flex; flex-direction: column; overflow: hidden;
            transition: border-color .18s ease, transform .18s ease;
          }
          .game-card:hover { border-color: #42bd9b; transform: translateY(-2px); }
          .game-card-top { display: flex; align-items: center;
                           justify-content: space-between; gap: .5rem; }
          .game-label { color: #8290a4; font-size: .67rem; letter-spacing: .08em; }
          .game-price { color: #65d8b4; font-weight: 700; font-size: .86rem; }
          .game-card h3 { color: #f2f5fa; font-size: 1.1rem; line-height: 1.3;
                          margin: .8rem 0 .4rem; }
          .game-description { color: #a0adbf; font-size: .82rem; line-height: 1.45;
                              margin: 0; display: -webkit-box;
                              -webkit-line-clamp: 3; -webkit-box-orient: vertical;
                              overflow: hidden; }
          .game-tags { display: flex; gap: .35rem; margin-top: .65rem;
                       overflow: hidden; white-space: nowrap; }
          .game-tag { color: #b6c4d6; background: #222d3c; border-radius: 99px;
                      padding: .2rem .52rem; font-size: .68rem; }
          .game-meta { color: #8492a5; font-size: .7rem; margin-top: auto;
                       padding-top: .75rem; display: flex; flex-direction: column;
                       gap: .25rem; }
          div[data-testid="stTextInput"] input {
            background: #151d29; border: 1px solid #2a3546; border-radius: 10px;
            color: #f2f5fa;
          }
          div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background: #151d29; border-color: #2a3546; border-radius: 10px;
          }
          div[data-testid="stButton"] > button {
            background: #172a32; border-color: #315a62; border-radius: 10px;
            color: #d7f5ef;
          }
          @media (max-width: 700px) {
            .hero { padding: 1.5rem; }
            .game-card { height: 225px; }
          }
        </style>
        <section class="hero">
          <div class="hero-kicker">Your next adventure starts here</div>
          <h1>Khám phá thế giới game Steam</h1>
          <p>Tìm trò chơi phù hợp từ danh mục game của bạn.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    try:
        items_path = _items_path()
        games = load_games(str(items_path), tuple(ITEM_COLUMNS))
    except (FileNotFoundError, OSError, ValueError) as error:
        st.error(f"Không thể tải dữ liệu game: {error}")
        st.stop()

    tag_options = sorted({
        tag.strip()
        for value in games["tags"].dropna()
        for tag in str(value).split("|")
        if tag.strip()
    })
    data_dir = items_path.parent.parent
    try:
        train_interactions = load_train_interactions(str(data_dir))
        demo_accounts = load_demo_accounts(DEMO_ACCOUNTS_PATH, data_dir.name)
    except (FileNotFoundError, OSError, ValueError) as error:
        st.error(f"Không thể tải tài khoản demo: {error}")
        st.stop()

    role = st.session_state.get("role")
    if role not in (ROLE_RETURNING, ROLE_NEW):
        if st.session_state.get("auth_page") == "register":
            _show_register(demo_accounts)
        else:
            _show_login(demo_accounts)
        st.stop()
    account_u_idx = st.session_state.get("account_u_idx")
    _show_account_bar(role, st.session_state.get("username", ""), account_u_idx)

    saved_tags: list[str] = []
    if role == ROLE_NEW:
        tags = st.session_state.get("user_preferences")
        if tags is None or st.session_state.get("edit_favorite_tags"):
            _show_favorite_tags_dialog(tag_options, tags or [])
            st.stop()
        saved_tags = list(tags)
        mode_options = ((MODE_CONTENT_ALL, MODE_CONTENT_NEW) if saved_tags
                        else (MODE_POPULAR_RANDOM,))
    else:
        mode_options = (MODE_ITEMKNN, MODE_CONTENT_NEW)

    if st.session_state.get("recommendation_mode") not in mode_options:
        st.session_state.recommendation_mode = mode_options[0]
    recommendation_mode = st.selectbox(
        "Phương thức gợi ý",
        mode_options,
        key="recommendation_mode",
    )

    new_release_cutoff = 0
    try:
        if role == ROLE_RETURNING:
            # Hồ sơ = lịch sử THẬT của người chơi trong tập train.
            profile_item_ids = user_history(train_interactions, int(account_u_idx))
        elif saved_tags:
            profile_item_ids = item_ids_matching_tags(games, saved_tags)
        else:
            profile_item_ids = np.empty(0, dtype=np.int64)   # không có hồ sơ
        recommender = None
        if recommendation_mode == MODE_POPULAR_RANDOM:
            pass                                           # không cần mô hình
        elif recommendation_mode == MODE_ITEMKNN:
            recommender = load_itemknn_recommender(str(data_dir), len(games))
        else:
            recommender = load_content_based(str(items_path), str(data_dir))
            if recommendation_mode == MODE_CONTENT_NEW:
                new_release_cutoff = load_new_release_cutoff(data_dir)
    except (FileNotFoundError, OSError, RuntimeError, ValueError, KeyError) as error:
        st.error(f"Không thể khởi tạo mô hình gợi ý: {error}")
        st.stop()

    if recommendation_mode != MODE_POPULAR_RANDOM and not profile_item_ids.size:
        st.error(
            "Các chủ đề đã chọn không khớp với game nào trong catalog. "
            "Hãy bấm *Đổi chủ đề yêu thích* để chọn lại."
        )
        st.stop()

    if role == ROLE_RETURNING:
        with st.expander(f"Lịch sử chơi của người chơi #{account_u_idx} "
                         f"({len(profile_item_ids)} game)"):
            history = games.set_index("i_idx").loc[profile_item_ids]
            hours = (train_interactions.loc[train_interactions["u_idx"].eq(account_u_idx)]
                     .groupby("i_idx")["hours"].max())
            st.dataframe(
                pd.DataFrame({
                    "Game": history["title"].to_numpy(),
                    "Giờ chơi": hours.reindex(profile_item_ids).round(1).to_numpy(),
                    "Tag": history["tags"].fillna("").str.split("|").str[:3]
                    .str.join(", ").to_numpy(),
                }),
                hide_index=True,
                use_container_width=True,
            )

    if recommendation_mode == MODE_ITEMKNN:
        st.caption(
            "ItemKNN (lọc cộng tác) xếp hạng toàn catalog theo độ tương đồng với các "
            "game trong lịch sử; game đã chơi không được gợi ý lại."
        )
    elif recommendation_mode == MODE_POPULAR_RANDOM:
        st.caption(
            "Bạn chưa chọn chủ đề yêu thích và chưa có lịch sử chơi, nên hệ thống không "
            "có gì để cá nhân hóa. 100 game phổ biến nhất được xếp ngẫu nhiên có trọng "
            "số theo độ phổ biến (game càng nhiều người chơi càng dễ đứng đầu, mỗi lần "
            "đăng nhập một thứ tự khác); sau đó là các game còn lại."
        )
    elif recommendation_mode == MODE_CONTENT_ALL:
        st.caption(
            "Người dùng mới chưa có lịch sử nên lọc cộng tác không dùng được. "
            "ContentBased xếp hạng toàn catalog theo nội dung của các game khớp tag "
            "bạn đã chọn."
        )
    else:
        st.caption(
            "ContentBased xếp hạng các game phát hành từ mốc train trở đi — nhóm game "
            "lọc cộng tác chưa có dữ liệu — dựa trên "
            + ("lịch sử chơi." if role == ROLE_RETURNING else "tag bạn đã chọn.")
        )

    selected_app_id = st.session_state.get("selected_game_app_id")
    if selected_app_id is not None:
        selected_game = games.loc[games["app_id"] == selected_app_id]
        if selected_game.empty:
            _clear_selected_game()
            st.error(f"Không tìm thấy game có Steam App ID {selected_app_id}.")
        else:
            try:
                counts = load_recommendation_counts(
                    str(items_path.parent.parent)
                )
            except (FileNotFoundError, OSError, ValueError) as error:
                _clear_selected_game()
                st.error(f"Không thể tải lượt đề xuất: {error}")
            else:
                game = selected_game.iloc[0]
                _show_game_details(
                    game,
                    int(counts.get(int(game["i_idx"]), 0)),
                )

    query = st.text_input(
        "Tìm trong các gợi ý",
        placeholder="Nhập tên game, ví dụ: Counter-Strike",
        key="game_search",
    )

    tag_filter_col, price_filter_col = st.columns([2, 1])
    with tag_filter_col:
        selected_tags = st.multiselect(
            "Tag (khớp với bất kỳ lựa chọn nào)",
            tag_options,
            placeholder="Chọn tag, ví dụ Action",
            key="game_tags",
        )
    with price_filter_col:
        prices = pd.to_numeric(games["price_final"], errors="coerce").dropna()
        if prices.empty:
            st.caption("Không có dữ liệu giá để lọc.")
            price_range = None
        else:
            min_price = float(prices.min())
            max_price = float(prices.max())
            if min_price == max_price:
                st.caption(f"Giá: ${min_price:.2f}")
                price_range = (min_price, max_price)
            else:
                price_range = st.slider(
                    "Khoảng giá (USD)",
                    min_value=min_price,
                    max_value=max_price,
                    value=(min_price, max_price),
                    step=1.0,
                    format="$%.2f",
                    key="game_price_range",
                )

    if "page_number" not in st.session_state:
        st.session_state.page_number = 0
    active_filters = (
        recommendation_mode,
        query.strip(),
        tuple(sorted(selected_tags)),
        price_range,
    )
    if st.session_state.get("browse_filters") != active_filters:
        st.session_state.page_number = 0
        st.session_state.browse_filters = active_filters

    if recommendation_mode == MODE_ITEMKNN:
        results = recommend_games_from_profile(
            recommender,
            games,
            profile_item_ids,
            exclude_profile=True,
        )
    elif recommendation_mode == MODE_CONTENT_ALL:
        results = recommend_all_content_based(recommender, games, profile_item_ids)
    elif recommendation_mode == MODE_POPULAR_RANDOM:
        popularity = np.bincount(train_interactions["i_idx"].to_numpy(),
                                 minlength=len(games))
        order = popularity_weighted_order(
            popularity, int(st.session_state.get("popular_seed", DEMO_ACCOUNT_SEED))
        )
        results = games.set_index("i_idx").loc[order].reset_index()
    else:
        results = recommend_new_releases_content_based(
            recommender,
            games,
            profile_item_ids,
            new_release_cutoff,
        )
    results = select_games(results, query=query, sort_newest=False, limit=None)
    results = filter_games(results, selected_tags, price_range)
    total_games = len(results)
    page_results, page_number, total_pages = paginate_games(
        results, st.session_state.page_number
    )
    st.session_state.page_number = page_number

    st.markdown('<h2 class="section-heading">Danh sách game</h2>', unsafe_allow_html=True)


    if page_results.empty:
        st.info("Không tìm thấy game phù hợp. Hãy thử từ khóa khác.")
    else:
        for start in range(0, len(page_results), 3):
            columns = st.columns(3, gap="medium")
            for column, (_, game) in zip(
                columns, page_results.iloc[start:start + 3].iterrows()
            ):
                with column:
                    if _render_game(game):
                        st.session_state.selected_game_app_id = int(game["app_id"])
                        st.rerun()

    previous_col, page_info_col, next_col = st.columns([1, 2, 1])
    with previous_col:
        if st.button(
            "← Trang trước",
            disabled=page_number == 0,
            use_container_width=True,
        ):
            st.session_state.page_number -= 1
            st.rerun()
    with page_info_col:
        st.markdown(
            f'<p class="section-caption" style="text-align:center; padding-top:.45rem">'
            f'Trang {page_number + 1} / {total_pages} · {total_games} game</p>',
            unsafe_allow_html=True,
        )
    with next_col:
        if st.button(
            "Trang sau →",
            disabled=page_number >= total_pages - 1,
            use_container_width=True,
        ):
            st.session_state.page_number += 1
            st.rerun()

if __name__ == "__main__":
    main()
