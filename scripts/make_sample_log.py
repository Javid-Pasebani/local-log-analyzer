"""Create the small synthetic test log. It copies the BGL line format, not its data."""

import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

TARGET = Path(__file__).parents[1] / "tests" / "fixtures" / "sample_bgl.log"
NORMAL = [
    "INFO cache check finished in {n} ms",
    "INFO node heartbeat received, sequence {n}",
    "INFO job {n} started",
    "INFO job {n} completed",
]
ALERTS = [
    ("SAMPLEMEM", "FATAL memory error at address 0x{n:08x}"),
    ("SAMPLENET", "FATAL network link failed after {n} retries"),
]


def main() -> None:
    rng = random.Random(42)  # fixed seed: the file is the same every time
    time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    lines = []
    for i in range(500):
        time += timedelta(seconds=rng.randint(1, 30))
        label, text = rng.choice(ALERTS) if i % 25 == 24 else ("-", rng.choice(NORMAL))
        node = f"R00-M0-N{rng.randint(0, 9)}"
        message = text.format(n=rng.randint(1, 9999))
        lines.append(
            f"{label} {int(time.timestamp())} {time:%Y.%m.%d} {node} "
            f"{time:%Y-%m-%d-%H.%M.%S.%f} {node} RAS KERNEL {message}"
        )
    TARGET.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
