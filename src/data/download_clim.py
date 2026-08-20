from pathlib import Path

import hydra
import pyrootutils
import requests
from omegaconf import DictConfig

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)


def download_file(filename: str, base_url: str, output_dir: Path, timeout: int, chunk_size: int):

    outpath = output_dir / filename

    if outpath.exists():
        print(f"[SKIP] {filename}")
        return

    url = base_url + filename
    try:
        print(f"[DOWNLOAD] {filename}")

        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(outpath, "wb") as f:
                for chunk in r.iter_content(chunk_size):
                    if chunk:
                        f.write(chunk)

        print(f"[OK] {outpath}")

    except Exception as e:
        print(f"[ERROR] {filename}: {e}")


def download_dataset(cfg: DictConfig, dataset_cfg: DictConfig):

    output_dir = Path(dataset_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(dataset_cfg.file_list) as f:
        filenames = [line.strip() for line in f if line.strip()]

    print(f"Found {len(filenames)} files.")

    for filename in filenames:
        download_file(filename, dataset_cfg.base_url, output_dir, cfg.timeout, cfg.chunk_size)

    print(f"{output_dir.name} complete.")


@hydra.main(version_base="1.2", config_path=root / "configs", config_name="download_climatenet")
def main(cfg: DictConfig):

    for dataset_name, dataset_cfg in cfg.datasets.items():
        print(f"\n=== Downloading {dataset_name} ===")
        download_dataset(cfg, dataset_cfg)


if __name__ == "__main__":
    main()
