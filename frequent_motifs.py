import requests
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from tqdm import tqdm
from pathlib import Path
import statistics
import matplotlib.pyplot as plt
import numpy as np
import math
import csv

def export_sequences(
    partition: str,
    n: int,
    output_dir: Optional[str] = "."
) -> List[List[Dict[str, object]]]:
    """
    Export all sequences of n consecutive facts for a given partition.

    Behavior:
        - Always return the list of sequences as Python objects.
        - If output_dir is provided (not None), also save sequences to a JSON file.

    Args:
        partition: name of the partition (MEI file)
        n: motif length
        output_dir: directory where to save JSON file, or None to skip saving

    Returns:
        List of sequences, each sequence is a list of dicts {class, octave, dur}.
    """
    url = "http://localhost:5000/execute-crisp-query"

    # Cypher query
    query = f"""
    WITH {n} AS k
    MATCH p=(start:Event {{source:"{partition}"}})-[:NEXT*]->(end:Event)
    WHERE 
        NOT ( (start)<-[:NEXT]-() )   // first event
        AND NOT ( (end)-[:NEXT]->() ) // last event
    WITH [e IN nodes(p) | head([(e)-[:IS]->(f:Fact) | {{class: f.class, octave: f.octave, dur: f.dur, dots: f.dots}}])] AS events, k
    WHERE size(events) >= k
    UNWIND range(0, size(events)-k) AS i
    RETURN events[i..i+k] AS seq
    """

    # Send request
    response = requests.post(url, json={"query": query})
    response.raise_for_status()
    results = response.json().get("results", [])

    # Extract sequences
    sequences = [r["seq"] for r in results]

    # Filter out sequences with any silence (class or octave is None)
    sequences = [
        seq for seq in sequences
        if all(
            isinstance(fact, dict)
            and fact.get("class") is not None
            and fact.get("octave") is not None
            for fact in seq
        )
    ]

    # If output_dir is provided, save JSON file
    if output_dir is not None:
        safe_partition = partition.replace(".mei", "").replace(" ", "_")
        filename = Path(output_dir) / f"sequences_in_{safe_partition}_of_length_{n}.json"
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(sequences, f, ensure_ascii=False, indent=2)
        print(f"Sequences saved to {filename}")

    return sequences

def generate_fuzzy_queries(
    sequences: List[List[Dict[str, Any]]],
    pitch_distance: float,
    duration_factor: float,
    duration_gap: float
) -> List[str]:
    """
    Génère une requête floue par séquence en appelant l'endpoint /generate-query.

    Args:
        sequences: liste de séquences (JSON déjà chargé), 
                   chaque séquence = liste de faits {"class", "octave", "dur"}.
        pitch_distance: paramètre flou (float)
        duration_factor: paramètre flou (float)
        duration_gap: paramètre flou (float)

    Returns:
        Liste de requêtes floues (une par séquence).
    """
    url = "http://localhost:5000/generate-query"
    queries = []

    for seq in sequences:
        # Construire la représentation des notes
        notes = [
            ([f"{fact['class']}/{fact['octave']}"], fact["dur"], fact["dots"])
            for fact in seq
        ]
        notes_str = str(notes)  # le backend attend une string, pas une liste Python

        payload = {
            "notes": notes_str,
            "pitch_distance": pitch_distance,
            "duration_factor": duration_factor,
            "duration_gap": duration_gap,
            "alpha": 0.0,
            "allow_transposition": True,
            "allow_homothety": False,
            "incipit_only": False
            # pas de "collection"
        }
        resp = requests.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

        queries.append(data["query"])

    return queries

def process_results(queries: List[str]) -> Tuple[List[int], List[float], List[float]]:
    """
    Execute fuzzy queries and process results.
    Returns:
      - occurrences: list of total number_of_occurrences per query
      - avg_degrees: list of average overall_degree per query
      - std_degrees: list of std deviation of overall_degree per query
    """
    url = "http://localhost:5000/execute-fuzzy-query"
    occurrences = []
    avg_degrees = []
    std_degrees = []

    for q in tqdm(queries, desc="Processing queries"):
        resp = requests.post(url, json={"query": q})
        resp.raise_for_status()
        data = resp.json()

        # results might be a string -> parse it
        raw_results = data.get("results", "[]")
        results = json.loads(raw_results) if isinstance(raw_results, str) else raw_results

        # --- occurrences (sum over all sources)
        total_occ = sum(r.get("number_of_occurrences", 0) for r in results)
        occurrences.append(total_occ)

        # --- degrees (overall_degree from matches)
        all_degrees = []
        for r in results:
            matches = r.get("matches", [])
            for m in matches:
                deg = m.get("overall_degree")
                if deg is not None:
                    all_degrees.append(deg)

        if all_degrees:
            avg_degree = statistics.mean(all_degrees)
            std_degree = statistics.pstdev(all_degrees)  # population std dev
        else:
            avg_degree = 0.0
            std_degree = 0.0

        avg_degrees.append(avg_degree)
        std_degrees.append(std_degree)

    return occurrences, avg_degrees, std_degrees

def build_textual_report(
    partition: str,
    n: int,
    pitch_distance: float,
    duration_factor: float,
    duration_gap: float,
    sequences: List[List[dict]],
    occurrences: List[int],
    avg_degrees: List[float],
    std_degrees: List[float],
    output_file: str
) -> None:
    """
    Build a textual report from fuzzy query results.
    The report is printed to stdout and saved into a text file.

    Args:
        partition: name of the musical source (partition file name)
        n: motif length
        pitch_distance, duration_factor, duration_gap: fuzzy parameters
        sequences: list of note sequences (JSON-style, list of dicts with class/octave/dur)
        occurrences: list of occurrence counts per sequence
        avg_degrees: list of average match scores per sequence
        std_degrees: list of std deviation of match scores per sequence
        output_file: path to the report file
    """
    header = (
        f"--- Fuzzy search results ---\n"
        f"Source: {partition}\n"
        f"Motif length: {n}\n"
        f"Parameters -> pitch_distance={pitch_distance}, "
        f"duration_factor={duration_factor}, duration_gap={duration_gap}\n"
        f"---------------------------------\n"
    )

    body_lines = []
    for seq, count, avg, std in zip(sequences, occurrences, avg_degrees, std_degrees):
        notes_repr = str([
            ([f"{fact['class']}/{fact['octave']}"], fact["dur"], fact["dots"])
            for fact in seq
        ])
        body_lines.append(
            f"{notes_repr} -> {count} occurrences, "
            f"average score {avg:.2f}, std {std:.2f}"
        )

    report = header + "\n".join(body_lines)

    # Print to stdout
    print(report)

    # Save to file
    Path(output_file).write_text(report, encoding="utf-8")
    print(f"Report saved to: {output_file}")

def plot_occurrences_3d(
    pitch_values: List[float],
    occurrences_matrix: List[List[int]]
) -> None:
    """
    Plot two 3D bar charts:
      1. Linear scale on Z (occurrences as is)
      2. Logarithmic scale on Z (log heights, ticks in real values)
    """
    num_pitch = len(pitch_values)
    num_seq = len(occurrences_matrix[0])

    # Flatten occurrences
    occurrences_flat = np.array(occurrences_matrix).T.ravel()

    # Coordinates
    xpos, ypos = np.meshgrid(np.arange(num_seq), np.arange(num_pitch), indexing="ij")
    xpos, ypos = xpos.ravel(), ypos.ravel()
    zpos = np.zeros_like(xpos)
    dx = dy = 0.8

    # --- 1. Linear scale ---
    dz_linear = occurrences_flat

    fig1 = plt.figure(figsize=(12, 8))
    ax1 = fig1.add_subplot(111, projection="3d")
    ax1.bar3d(xpos, ypos, zpos, dx, dy, dz_linear, shade=True)
    ax1.set_xlabel("Sequence index")
    ax1.set_ylabel("Pitch distance")
    ax1.set_zlabel("Occurrences (linear)")
    ax1.set_yticks(range(num_pitch))
    ax1.set_yticklabels([str(v) for v in pitch_values])
    plt.show()

    # --- 2. Logarithmic scale ---
    dz_log = [math.log(o + 1) for o in occurrences_flat]

    fig2 = plt.figure(figsize=(12, 8))
    ax2 = fig2.add_subplot(111, projection="3d")
    ax2.bar3d(xpos, ypos, zpos, dx, dy, dz_log, shade=True)
    ax2.set_xlabel("Sequence index")
    ax2.set_ylabel("Pitch distance")
    ax2.set_zlabel("Occurrences (log scale)")
    ax2.set_yticks(range(num_pitch))
    ax2.set_yticklabels([str(v) for v in pitch_values])

    # Configure log ticks
    max_occ = max(occurrences_flat)
    base = 10 if max_occ > 50 else 2
    tick_vals = []
    val = 1
    while val <= max_occ:
        tick_vals.append(val)
        val *= base
    ax2.set_zticks([math.log(v + 1) for v in tick_vals])
    ax2.set_zticklabels([str(v) for v in tick_vals])

    plt.show()

def save_occurrences_matrix_to_csv(
    pitch_values: List[float],
    occurrences_matrix: List[List[int]],
    output_file: str
) -> None:
    """
    Save the occurrences matrix to a CSV file.
    Rows correspond to sequences, columns to pitch distances.

    Args:
        pitch_values: list of pitch distance values (column headers)
        occurrences_matrix: 2D list of occurrences (rows=sequences, cols=pitch distances)
        output_file: path to the CSV file
    """
    with open(output_file, mode='w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        # Write header
        writer.writerow(["Sequence Index"] + [f"Pitch Distance {pd}" for pd in pitch_values])
        # Write data rows
        for seq_idx, row in enumerate(occurrences_matrix):
            writer.writerow([seq_idx] + row)
    print(f"Occurrences matrix saved to: {output_file}")

def load_occurrences_matrix_from_csv(
    input_file: str
) -> Tuple[List[float], List[List[int]]]:
    """
    Load the occurrences matrix from a CSV file.
    Returns pitch values and occurrences matrix.

    Args:
        input_file: path to the CSV file

    Returns:
        Tuple of (pitch_values, occurrences_matrix)
    """
    with open(input_file, mode='r', newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        header = next(reader)
        pitch_values = [float(h.split()[-1]) for h in header[1:]]  # Skip "Sequence Index"
        occurrences_matrix = []
        for row in reader:
            occurrences_matrix.append([int(val) for val in row[1:]])  # Skip sequence index
    return pitch_values, occurrences_matrix

# if __name__ == "__main__":
#     partition = "10361_Belle_nous_irons_dans_tes_verts_prs.mei"
#     n = 10
#     pitch_distance = 1.5
#     duration_factor = 1.0
#     duration_gap = 0.0

#     # Export sequences to JSON
#     file = export_sequences(partition=partition, n=n)
#     print(f"JSON generated: {file}")

#     # Load sequences from JSON
#     with open(file, "r", encoding="utf-8") as f:
#         sequences = json.load(f)

#     # Generate fuzzy queries
#     queries = generate_fuzzy_queries(
#         sequences,
#         pitch_distance=pitch_distance,
#         duration_factor=duration_factor,
#         duration_gap=duration_gap
#     )
#     print(f"{len(queries)} fuzzy queries generated.")

#     # Execute queries
#     occ, avg_deg, std_deg = process_results(queries)

#     build_textual_report(partition, n, pitch_distance, duration_factor, duration_gap, sequences, occ, avg_deg, std_deg, f"report_{Path(partition).stem}.txt")

if __name__ == "__main__":
    partition = "10000_Clergenton.mei"
    n = 10
    duration_factor = 1.0
    duration_gap = 0.0

    # Example pitch_distance sweep
    pitch_values = np.arange(0, 3.5, 0.5)

    occurrences_matrix = []
    for pd in pitch_values:
        # Generate queries for this pitch_distance
        sequences = export_sequences(partition=partition, n=n, output_dir="./sequences")
        queries = generate_fuzzy_queries(
            sequences,
            pitch_distance=pd,
            duration_factor=duration_factor,
            duration_gap=duration_gap
        )

        # Process results
        occ, avg_deg, std_deg = process_results(queries)

        # Save one textual report for this pitch_distance
        output_file = f"./reports/report_{partition.replace('.mei','')}_pd{pd}.txt"
        build_textual_report(
            partition, n, pd, duration_factor, duration_gap,
            sequences, occ, avg_deg, std_deg, output_file
        )

        occurrences_matrix.append(occ)

    # Visualize results
    plot_occurrences_3d(pitch_values, occurrences_matrix)