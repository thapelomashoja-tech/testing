"""Sample script: fetch numbers, compute stats, print a report."""

from dataclasses import dataclass
from statistics import mean, median, pstdev


@dataclass
class Stats:
    count: int
    total: float
    mean: float
    median: float
    stdev: float


def compute_stats(numbers: list[float]) -> Stats:
    if not numbers:
        raise ValueError("numbers must not be empty")
    return Stats(
        count=len(numbers),
        total=sum(numbers),
        mean=mean(numbers),
        median=median(numbers),
        stdev=pstdev(numbers) if len(numbers) > 1 else 0.0,
    )


def format_report(stats: Stats) -> str:
    return (
        f"count:  {stats.count}\n"
        f"total:  {stats.total:.2f}\n"
        f"mean:   {stats.mean:.2f}\n"
        f"median: {stats.median:.2f}\n"
        f"stdev:  {stats.stdev:.2f}"
    )


def main() -> None:
    numbers = [4, 8, 15, 16, 23, 42]
    stats = compute_stats(numbers)
    print(format_report(stats))


if __name__ == "__main__":
    main()
