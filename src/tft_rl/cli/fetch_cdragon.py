from __future__ import annotations

from tft_rl.data_pipeline.cdragon_scraper import main as build_main


def main(argv: list[str] | None = None) -> None:
    build_main(argv)


if __name__ == "__main__":
    main()
