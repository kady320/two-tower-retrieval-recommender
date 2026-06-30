from pathlib import Path

from src.data.movielens import preprocess_movielens_1m


def main():
    raw_dir = Path("data/raw/ml-1m")
    processed_dir = Path("data/processed")

    processed_dir.mkdir(parents=True, exist_ok=True)

    preprocess_movielens_1m(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
    )


if __name__ == "__main__":
    main()