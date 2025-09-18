#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
from frequent_motifs import (
    export_sequences,
    generate_fuzzy_queries,
    process_results,
    build_textual_report,
    plot_occurrences_3d,
    save_occurrences_matrix_to_csv,
    load_occurrences_matrix_from_csv,
)

import numpy as np
import json


def cmd_generate_queries(args):
    partition = args.partition
    n = args.n
    pitch_distance = args.pitch_distance
    duration_factor = args.duration_factor
    duration_gap = args.duration_gap

    # Check if sequences already exist
    safe_partition = partition.replace(".mei", "").replace(" ", "_")
    filename = f"sequences_in_{safe_partition}_of_length_{n}.json"

    if os.path.exists(filename) and not args.force:
        reuse = input(f"File {filename} already exists. Reuse it? (y/n): ").strip().lower()
        if reuse == "y":
            with open(filename, "r", encoding="utf-8") as f:
                sequences = json.load(f)
        else:
            sequences = export_sequences(partition, n, output_dir="./sequences")
    else:
        sequences = export_sequences(partition, n, output_dir="./sequences")

    # Generate queries
    queries = generate_fuzzy_queries(
        sequences,
        pitch_distance=pitch_distance,
        duration_factor=duration_factor,
        duration_gap=duration_gap
    )

    print(f"{len(queries)} fuzzy queries generated.")

    # Optionally save sequences
    if not os.path.exists(filename):
        save = input(f"Do you want to save sequences to {filename}? (y/n): ").strip().lower()
        if save == "y":
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(sequences, f, ensure_ascii=False, indent=2)
            print(f"Sequences saved to {filename}")


def cmd_run_analysis(args):
    partition = args.partition
    n = args.n
    duration_factor = args.duration_factor
    duration_gap = args.duration_gap
    pitch_min = args.pitch_min
    pitch_max = args.pitch_max
    pitch_step = args.pitch_step

    # Safe name for matrix file
    safe_partition = partition.replace(".mei", "").replace(" ", "_")
    matrix_file = f"./results/occ_matrix_{safe_partition}_n{n}.csv"

    if os.path.exists(matrix_file) and not args.force:
        reuse = input(f"File {matrix_file} already exists. Reuse it? (y/n): ").strip().lower()
        if reuse == "y":
            pitch_values, occurrences_matrix = load_occurrences_matrix_from_csv(matrix_file)
            plot_occurrences_3d(pitch_values, occurrences_matrix)
            return

    # Otherwise, recompute
    pitch_values = np.arange(pitch_min, pitch_max + 1e-9, pitch_step)
    sequences = export_sequences(partition, n, output_dir=None)
    occurrences_matrix = []

    for pd in pitch_values:
        queries = generate_fuzzy_queries(
            sequences,
            pitch_distance=pd,
            duration_factor=duration_factor,
            duration_gap=duration_gap
        )
        occ, avg, std = process_results(queries)
        occurrences_matrix.append(occ)

        # Build report for this pd
        report_file = f"./reports/report_{safe_partition}_n{n}_pd{pd}.txt"
        build_textual_report(
            partition, n, pd, duration_factor, duration_gap,
            sequences, occ, avg, std, report_file
        )

    # Save matrix
    save = input(f"Do you want to save occurrence matrix to {matrix_file}? (y/n): ").strip().lower()
    if save == "y":
        save_occurrences_matrix_to_csv(pitch_values, occurrences_matrix, matrix_file)

    # Plot results
    plot_occurrences_3d(pitch_values, occurrences_matrix)


def main():
    parser = argparse.ArgumentParser(
        description="CLI for frequent motif analysis in musical partitions (Neo4j + fuzzy queries).",
        formatter_class=argparse.RawTextHelpFormatter
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- generate-queries ---
    gen_parser = subparsers.add_parser(
        "generate-queries",
        help="Generate fuzzy queries for a given partition and motif length."
    )
    gen_parser.add_argument("--partition", required=True, help="Partition file name (e.g. my_song.mei)")
    gen_parser.add_argument("--n", type=int, required=True, help="Motif length (number of consecutive events)")
    gen_parser.add_argument("--pitch-distance", type=float, required=True, help="Pitch flexibility parameter")
    gen_parser.add_argument("--duration-factor", type=float, required=True, help="Duration factor parameter")
    gen_parser.add_argument("--duration-gap", type=float, required=True, help="Duration gap parameter")
    gen_parser.add_argument("--force", action="store_true", help="Force regeneration even if file exists")
    gen_parser.set_defaults(func=cmd_generate_queries)

    # --- run-analysis ---
    run_parser = subparsers.add_parser(
        "run-analysis",
        help="Run a full analysis: generate queries, execute them, save results, and visualize."
    )
    run_parser.add_argument("--partition", required=True, help="Partition file name (e.g. my_song.mei)")
    run_parser.add_argument("--n", type=int, required=True, help="Motif length")
    run_parser.add_argument("--duration-factor", type=float, required=True, help="Duration factor")
    run_parser.add_argument("--duration-gap", type=float, required=True, help="Duration gap")
    run_parser.add_argument("--pitch-min", type=float, default=0.0, help="Minimum pitch_distance (default: 0.0)")
    run_parser.add_argument("--pitch-max", type=float, default=3.0, help="Maximum pitch_distance (default: 3.0)")
    run_parser.add_argument("--pitch-step", type=float, default=0.5, help="Step for pitch_distance (default: 0.5)")
    run_parser.add_argument("--force", action="store_true", help="Force recomputation even if CSV exists")
    run_parser.set_defaults(func=cmd_run_analysis)

    # --- Examples shown in -h ---
    parser.epilog = """
Examples of usage:

  # Generate fuzzy queries for a partition with motif length 10
  python cli.py generate-queries --partition "10361_Belle.mei" --n 10 --pitch-distance 1.0 --duration-factor 1.0 --duration-gap 0.0

  # Run a full analysis on a partition, varying pitch_distance from 0 to 3 by 0.5
  python cli.py run-analysis --partition "10361_Belle.mei" --n 10 --duration-factor 1.0 --duration-gap 0.0 --pitch-min 0 --pitch-max 3 --pitch-step 0.5

"""

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
