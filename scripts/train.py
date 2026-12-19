"""CLI wrapper around minigpt.train.

    python -m scripts.train --config configs/nano_char.yaml
    python -m scripts.train --config configs/tiny_tinystories.yaml --dry-run
"""
from minigpt.train import main

if __name__ == "__main__":
    main()
