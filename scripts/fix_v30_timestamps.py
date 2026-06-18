#!/usr/bin/env python3
"""
Fix v3.0 dataset for lerobot 3.0:
1. data parquet: timestamp should be EPISODE-LOCAL (each ep starts from 0)
2. episodes parquet: from_timestamp / to_timestamp should be CHUNK-LOCAL offsets
3. episodes parquet: data/chunk_index, data/file_index, meta/episodes/*, videos/*/chunk_index,
   videos/*/file_index should be correctly reassigned based on chunk boundaries
4. stats.json: compute quantile stats (q01/q10/q50/q90/q99) for action/state
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=5000)
    args = parser.parse_args()

    input_dir = Path(args.input)
    fps = args.fps
    chunk_size = args.chunk_size
    print(f"Fixing dataset: {input_dir} @ {fps}fps, chunk_size={chunk_size}")

    # ------------------------------------------------------------------
    # Load episodes parquet
    # ------------------------------------------------------------------
    ep_path = input_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    ep_df = pq.read_table(str(ep_path)).to_pandas()

    # Find video_keys
    with open(input_dir / "meta" / "info.json") as f:
        info = json.load(f)
    video_keys = [k for k in info["features"] if k.startswith("observation.images.")]

    # ------------------------------------------------------------------
    # Step 1: reassign chunk_index, file_index, length based on chunk_size
    # ------------------------------------------------------------------
    print("Reassigning chunk_index and file_index...")

    # Sort by episode_index
    ep_df = ep_df.sort_values('episode_index').reset_index(drop=True)

    # Find actual video chunks on disk
    video_chunks = []
    for vk in video_keys:
        vid_dir = input_dir / "videos" / vk
        mp4s = sorted(vid_dir.glob("chunk-*/*.mp4"))
        for mp4 in mp4s:
            c_idx = int(mp4.parent.name.split("-")[1])
            f_idx = int(mp4.name.split("-")[1].replace(".mp4", ""))
            video_chunks.append((c_idx, f_idx))
    actual_chunks = sorted(set(video_chunks))
    print(f"  Actual video chunks on disk: {actual_chunks}")

    # Group episodes into chunks by cumulative frame count
    chunk_assignments = []  # list of dicts: {ep_idx, chunk_idx, file_idx, offset_in_chunk, length}
    cur_chunk_idx = 0
    cur_file_idx = 0
    cum_in_chunk = 0

    for _, row in ep_df.iterrows():
        ep_idx = int(row['episode_index'])
        n = int(row['length'])

        if cum_in_chunk + n > chunk_size and cum_in_chunk > 0:
            # New chunk
            cur_chunk_idx += 1
            cur_file_idx = cur_chunk_idx  # 1:1 mapping in our layout
            cum_in_chunk = 0

        chunk_assignments.append({
            'episode_index': ep_idx,
            'chunk_idx': cur_chunk_idx,
            'file_idx': cur_file_idx,
            'offset_in_chunk': cum_in_chunk,
            'length': n,
        })
        cum_in_chunk += n

    # Build assignment dict
    assign_map = {a['episode_index']: a for a in chunk_assignments}

    # Update ep_df columns
    for col in ['data/chunk_index', 'data/file_index', 'meta/episodes/chunk_index', 'meta/episodes/file_index']:
        ep_df[col] = ep_df['episode_index'].map(lambda e: assign_map[e]['chunk_idx'])

    for vk in video_keys:
        ep_df[f"videos/{vk}/chunk_index"] = ep_df['episode_index'].map(lambda e: assign_map[e]['chunk_idx'])
        ep_df[f"videos/{vk}/file_index"] = ep_df['episode_index'].map(lambda e: assign_map[e]['chunk_idx'])

    # Fix from/to_timestamp to be chunk-local
    for col_from, col_to in [(f"videos/{vk}/from_timestamp", f"videos/{vk}/to_timestamp") for vk in video_keys]:
        ep_df[col_from] = ep_df['episode_index'].map(
            lambda e: float(assign_map[e]['offset_in_chunk']) / fps
        ).astype(np.float64)
        ep_df[col_to] = ep_df['episode_index'].map(
            lambda e: float(assign_map[e]['offset_in_chunk'] + assign_map[e]['length']) / fps
        ).astype(np.float64)

    # Save episodes parquet
    # Need to preserve original schema — write with explicit schema
    orig_schema = pq.read_table(str(ep_path)).schema
    arrays = {}
    for fname in orig_schema.names:
        ftype = orig_schema.field(fname).type
        col = ep_df[fname].tolist()
        try:
            arrays[fname] = pa.array(col, type=ftype)
        except Exception as e:
            print(f"  WARN: {fname}: {e}")
            arrays[fname] = pa.array(col)
    new_t = pa.table(arrays, schema=orig_schema)
    pq.write_table(new_t, str(ep_path), compression='zstd')
    print(f"  Saved: {ep_path.relative_to(input_dir)}")

    # ------------------------------------------------------------------
    # Step 2: fix data parquet timestamp (ep-local)
    # ------------------------------------------------------------------
    print("Fixing data parquet timestamps (ep-local)...")
    data_paths = sorted((input_dir / "data").glob("*/*.parquet"))
    for dp in data_paths:
        t = pq.read_table(str(dp))
        df = t.to_pandas()
        df['timestamp'] = (df['frame_index'] / fps).astype(np.float32)
        new_t = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(new_t, str(dp), compression='zstd')
        print(f"  Fixed: {dp.relative_to(input_dir)} ({len(df)} rows)")

    # ------------------------------------------------------------------
    # Step 3: fix stats.json (timestamp stats + quantile stats for action/state)
    # ------------------------------------------------------------------
    print("Updating stats.json (timestamp + quantile stats)...")
    stats_path = input_dir / "meta" / "stats.json"
    with open(stats_path) as f:
        stats = json.load(f)

    all_timestamps = []
    all_state = []
    all_action = []
    for dp in data_paths:
        t = pq.read_table(str(dp))
        df = t.to_pandas()
        all_timestamps.extend(df["timestamp"].tolist())
        if "observation.state" in df.columns:
            all_state.append(np.asarray(df["observation.state"].tolist(), dtype=np.float64))
        if "action" in df.columns:
            all_action.append(np.asarray(df["action"].tolist(), dtype=np.float64))

    ts_arr = np.array(all_timestamps, dtype=np.float64)
    if ts_arr.size == 0:
        ts_arr = np.array([0.0])

    stats["timestamp"] = {
        "min": [float(ts_arr.min())],
        "max": [float(ts_arr.max())],
        "mean": [float(ts_arr.mean())],
        "std": [float(ts_arr.std())],
        "count": [int(ts_arr.shape[0])],
        "q01": [float(np.quantile(ts_arr, 0.01))],
        "q10": [float(np.quantile(ts_arr, 0.10))],
        "q50": [float(np.quantile(ts_arr, 0.50))],
        "q90": [float(np.quantile(ts_arr, 0.90))],
        "q99": [float(np.quantile(ts_arr, 0.99))],
    }

    QUANTILE_KEYS = {
        "observation.state": all_state,
        "action": all_action,
    }
    QUANTILES = [0.01, 0.10, 0.50, 0.90, 0.99]

    for key, chunks in QUANTILE_KEYS.items():
        if not chunks:
            print(f"  Skipping {key}: no data")
            continue
        arr = np.concatenate(chunks, axis=0)
        if np.isnan(arr).any():
            col_means = np.nanmean(arr, axis=0)
            idx = np.where(np.isnan(arr))
            arr[idx] = np.take(col_means, idx[1])
        qs = np.quantile(arr, QUANTILES, axis=0)
        for q, qname in zip(QUANTILES, ["q01", "q10", "q50", "q90", "q99"]):
            stats[key][qname] = qs[QUANTILES.index(q)].tolist()
        print(f"  {key}: computed q01/q10/q50/q90/q99 from {arr.shape[0]} samples")

    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=4)
    print(f"  Saved: {stats_path.relative_to(input_dir)}")

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------
    print()
    print("Verification:")
    new_ep_df = pq.read_table(str(ep_path)).to_pandas()
    for idx in [0, 21, 22, 43, 44, 49]:
        row = new_ep_df[new_ep_df['episode_index'] == idx].iloc[0]
        c = int(row['data/chunk_index'])
        from_ts = float(row[f'videos/{video_keys[0]}/from_timestamp'])
        to_ts = float(row[f'videos/{video_keys[0]}/to_timestamp'])
        print(f"  Ep {idx}: chunk={c}, from={from_ts:.2f}s, to={to_ts:.2f}s, len={int(row['length'])}")

    print()
    print("Done!")


if __name__ == "__main__":
    main()
