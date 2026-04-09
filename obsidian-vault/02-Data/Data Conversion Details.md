# Data Conversion Details

## What We Downloaded from HuggingFace

The `lehome/dataset_challenge_merged` dataset contains `four_types_merged/` — all 1000 episodes across 4 garment types in **LeRobot v3.0 format**.

### v3.0 Format: Concatenated Files

**Videos** — multiple episodes stitched into single large MP4s:
```
videos/observation.images.top_rgb/chunk-000/
    file-000.mp4    ← episodes 0-49 concatenated into one video
    file-001.mp4    ← episodes 50-99
    ...
    file-019.mp4    ← episodes 950-999
```

**Parquet data** — all 265,798 frames in a single file:
```
data/chunk-000/
    file-000.parquet    ← ALL rows for ALL 1000 episodes
```

**Episode metadata** — tells us where each episode starts/ends:
```json
{
    "episode_index": 0,
    "dataset_from_index": 0,        // parquet row range
    "dataset_to_index": 364,
    "videos/observation.images.top_rgb/from_timestamp": 0.0,    // video time range
    "videos/observation.images.top_rgb/to_timestamp": 12.133
}
```

## What the Conversion Produced

GR00T expects **v2.1 format**: one file per episode.

### Video Slicing
Used `ffmpeg -c copy` (stream copy, no re-encoding, no quality loss) to extract each episode's time segment:
```bash
ffmpeg -ss 0.0 -i file-000.mp4 -t 12.133 -c copy episode_000000.mp4
```

Result: 3000 MP4s (1000 episodes × 3 cameras)

### Parquet Slicing
Used PyArrow `table.slice(start, length)` to extract each episode's rows:
```python
table = pq.read_table("file-000.parquet")  # 265,798 rows
episode_table = table.slice(0, 364)         # rows 0-363 for episode 0
pq.write_table(episode_table, "episode_000000.parquet")
```

Result: 1000 parquet files, each with N rows where N = episode length

### Metadata Conversion
| v3.0 Format | v2.1 Format | How |
|-------------|-------------|-----|
| `meta/tasks.parquet` | `meta/tasks.jsonl` | Converted parquet → JSONL |
| `meta/episodes/chunk-000/file-000.parquet` | `meta/episodes.jsonl` | Extracted key fields to JSONL |
| `meta/info.json` (v3.0 schema) | `meta/info.json` (v2.1 schema) | Updated paths, removed v3 fields |
| (not present) | `meta/modality.json` | Created new for dual-arm config |
| `meta/stats.json` | `meta/stats.json` + `meta/relative_stats.json` | Regenerated with GR00T's stats tool |

### 1:1 Correspondence
For episode 0 (364 frames), the converted dataset has:
- 1 top_rgb MP4 with 364 video frames
- 1 left_rgb MP4 with 364 video frames
- 1 right_rgb MP4 with 364 video frames
- 1 parquet with 364 rows (each: 12D `observation.state` + 12D `action`)

Frame 0 of video = row 0 of parquet (same timestamp). GR00T's data loader reads both simultaneously.

## Conversion Script
Location: `/home/ubuntu/projects/lehome-groot-finetune/scripts/convert_lehome_to_groot.py`

```bash
python scripts/convert_lehome_to_groot.py \
    --src data/raw/dataset_challenge_merged/four_types_merged \
    --dst data/converted/four_types_v21
```

## Also Downloaded
The individual per-garment datasets at `data/raw/dataset_challenge/`:
- `record_top_long_release_10/` — 10 garments × 25 episodes each
- `record_top_short_release_10/`
- `record_pant_long_release_10/`
- `record_pant_short_release_10/`

These could be used for per-garment-type training experiments later.
