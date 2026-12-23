# ICL050_arrange_largest_number

## Franka

Clean and Hard case 000 use the controller in
`collection_tools/franka/variants/local_clean/run_franka.py`.
Their separate frozen plans are registered in `configs/franka_collection.json`.

```bash
python scripts/collect.py --robot franka --task ICL050 --split clean --gpu 0
python scripts/collect.py --robot franka --task ICL050 --split hard --gpu 0
```

Hard case 000 uses the demonstrated grasp profile 1. Its headphones wrapper
retains the original geometry and scale and translates the model to match its
bottom-centered catalog frame. The plan preserves the original asset hash
and placement metadata alongside the corrected bounds.

Hard case 000 passed a fresh rollout with 817 synchronized frames, seven
Parquet streams and five fully decoded videos. Each split has one tested sample.
