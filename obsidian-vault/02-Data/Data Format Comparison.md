# Data Format Comparison: LeHome vs GR00T

## Key Differences

| Aspect | LeHome Dataset | GR00T Expected | Conversion Needed |
|--------|---------------|----------------|-------------------|
| Images | PNG files in `images/` dirs | MP4 videos in `videos/` dirs | Encode frames to MP4 per episode |
| Parquet | Chunked across episodes | Per-episode files | Restructure parquets |
| State | `observation.state` (12,) | `observation.state` (12,) | Compatible |
| Action | `action` (12,) | `action` (12,) | Compatible |
| Depth | `observation.top_depth` (480,640) uint16 | Not used by GR00T | Drop |
| EE Pose | `observation.ee_pose` (16,) | Not needed | Drop |
| Tasks | `tasks.parquet` | `tasks.jsonl` | Convert format |
| Episodes | `episodes/` dir | `episodes.jsonl` | Convert format |
| Modality | Not present | `modality.json` required | Create new |
| Stats | `stats.json` | `stats.json` + `relative_stats.json` | Regenerate |
| Annotations | `task` column | `annotation.human.task_description` | Remap |

## LeHome Dataset Structure
```
dataset/
├── data/chunk-000/
│   ├── file-000.parquet
│   └── file-001.parquet
├── images/
│   ├── observation.images.top_rgb/
│   ├── observation.images.left_rgb/
│   └── observation.images.right_rgb/
├── meta/
│   ├── episodes/
│   ├── garment_info.json
│   ├── info.json
│   ├── stats.json
│   └── tasks.parquet
└── videos/ (optional)
```

## GR00T Expected Structure
```
dataset/
├── data/chunk-000/
│   ├── episode_000000.parquet
│   └── episode_000001.parquet
├── videos/chunk-000/
│   ├── observation.images.top_rgb/
│   │   ├── episode_000000.mp4
│   │   └── episode_000001.mp4
│   ├── observation.images.left_rgb/
│   │   └── ...
│   └── observation.images.right_rgb/
│       └── ...
├── meta/
│   ├── modality.json      (NEW - maps state/action fields)
│   ├── episodes.jsonl     (converted from episodes/)
│   ├── tasks.jsonl        (converted from tasks.parquet)
│   ├── info.json          (updated schema)
│   ├── stats.json         (regenerated)
│   └── relative_stats.json (NEW - for relative actions)
```

## Modality Mapping for SO101 Dual-Arm
```json
{
  "state": {
    "left_arm": {"start": 0, "end": 6},
    "right_arm": {"start": 6, "end": 12}
  },
  "action": {
    "left_arm": {"start": 0, "end": 6},
    "right_arm": {"start": 6, "end": 12}
  },
  "video": {
    "top": {"original_key": "observation.images.top_rgb"},
    "left_wrist": {"original_key": "observation.images.left_rgb"},
    "right_wrist": {"original_key": "observation.images.right_rgb"}
  },
  "annotation": {
    "human.task_description": {"original_key": "task_index"}
  }
}
```
