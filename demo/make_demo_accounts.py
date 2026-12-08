"""Sinh demo/demo_accounts.json: tài khoản "người dùng cũ" cho trang đăng nhập.

Mỗi tài khoản là một người chơi THẬT trong tập train (chọn cố định bằng seed 42,
lịch sử 8-30 game). Mật khẩu là mật khẩu demo, ghi công khai trong demo/README.md.

Chạy lại sau khi A sinh lại dữ liệu (u_idx có thể đổi):
    python -m demo.make_demo_accounts
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from demo.app import pick_demo_accounts, _training_interactions_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name("demo_accounts.json")


def build_catalog_accounts(data_dir: Path) -> list[dict]:
    train = pd.read_parquet(_training_interactions_path(data_dir),
                            columns=["u_idx", "i_idx", "hours"])
    games = pd.read_parquet(data_dir / "interim" / "items.parquet",
                            columns=["i_idx", "tags"])
    accounts = pick_demo_accounts(train, games)
    return [
        {
            "username": f"nguoichoi{n:02d}",
            "password": f"steam{n:02d}",
            "u_idx": int(row.u_idx),
            "n_games": int(row.n_games),
            "top_tags": row.top_tags,
        }
        for n, row in enumerate(accounts.itertuples(), start=1)
    ]


def main() -> None:
    catalogs = {}
    for name in ("data", "data_fake"):
        data_dir = PROJECT_ROOT / name
        if (data_dir / "interim" / "items.parquet").is_file():
            catalogs[name] = build_catalog_accounts(data_dir)
    OUT.write_text(
        json.dumps({"schema_version": 1, "catalogs": catalogs},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for name, accounts in catalogs.items():
        print(f"\n{name}:")
        for a in accounts:
            print(f"  {a['username']} / {a['password']}  u_idx={a['u_idx']}  "
                  f"{a['n_games']} game  {a['top_tags']}")


if __name__ == "__main__":
    main()
