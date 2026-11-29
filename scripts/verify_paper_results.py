"""Compare a recovered paper report with the published cohort sizes and table cells."""

import argparse
import csv
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare_table(reference, actual, key_columns):
    def index(path):
        rows = read_rows(path)
        result = {tuple(row[column] for column in key_columns): row for row in rows}
        if len(rows) != len(result):
            raise ValueError(f"{path} contains duplicate rows for {key_columns}.")
        return result

    expected, observed = index(reference), index(actual)
    if expected.keys() != observed.keys():
        raise ValueError(f"{actual} has different row keys from {reference.name}.")
    for key, row in expected.items():
        for column, value in row.items():
            got = observed[key].get(column)
            if got != value:
                raise ValueError(f"{actual.name}, {key}, {column}: expected {value!r}, found {got!r}.")


def verify(report, placement):
    tables = report / "tables" / "paper"
    for name, counts in [("dataset_composition", (117, 750)), ("mashqa_composition", (47, 187))]:
        rows = read_rows(tables / f"{name}.csv")
        observed = {(int(row["n_conversations"]), int(row["n_turns"])) for row in rows}
        if observed != {counts}:
            raise ValueError(f"{name}: expected {counts} conversations/turns, found {observed}.")
    lengths = read_rows(tables / "length_figure_cohort_counts.csv")
    expected = {(model, length): count for model in ("NousResearch/Hermes-4-14B", "google/gemma-4-26B-A4B-it")
                for length, count in [(4, 17), (6, 22), (8, 18)]}
    observed = {(r["model"], int(r["num_turns"])): int(r["n"]) for r in lengths}
    if observed != expected:
        raise ValueError(f"Figures 2–3 cohort counts differ. Expected {expected}, found {observed}.")
    long_cohort = {r["model"]: float(r["value"]) for r in read_rows(tables / "cohort_counts.csv")
                   if r["category"] == "rq3" and r["item"] == "ge_8"}
    if long_cohort != {model: 37 for model, _ in expected}:
        raise ValueError(f"Table 1 requires 37 long conversations for each model, found {long_cohort}.")
    compare_table(PAPER / "table1.csv", tables / "rq3_spotlight_scores_by_turn_combined.csv", ("dimension", "turn_id"))
    if placement:
        compare_table(PAPER / "table2.csv", placement, ("turns",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--placement-csv", type=Path, help="Table 2 output from --compare-wins --paper-table.")
    args = parser.parse_args()
    try:
        verify(args.report_dir, args.placement_csv)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, f"Paper verification failed: {exc}\n")
    print("Cohort counts and all published Table 1 cells match.")
    if args.placement_csv:
        print("All published Table 2 cells match.")


if __name__ == "__main__":
    main()
