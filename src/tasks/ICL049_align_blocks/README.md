# ICL049_align_blocks

## Franka

Clean and Hard case 000 use the controller in
`collection_tools/franka/variants/local_clean/run_franka.py`.
Their separate frozen plans are registered in `configs/franka_collection.json`.
The Hard scene restores its original table appearance, lighting and distractors.

```bash
python scripts/collect.py --robot franka --task ICL049 --split clean --gpu 0
python scripts/collect.py --robot franka --task ICL049 --split hard --gpu 0
```

Hard case 000 passed a fresh rollout with 290 synchronized frames, seven
Parquet streams and five fully decoded videos. The source inventory records
the archived controller provenance. Each split has one tested sample.
