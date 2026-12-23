# Open and close laptop

The registered Franka samples use original Clean case000 and Hard case005 with
the shared robot, table and cameras. The recovered L20 controller uses laptop-link
mesh bounds for collision planning. Source hashes and runtime adaptations are
recorded in the frozen sample plans.

```bash
python scripts/collect.py --robot franka --task ICL018 --split clean --start-episode 0 --gpu 0
python scripts/collect.py --robot franka --task ICL018 --split hard --start-episode 5 --gpu 0
```

The new Hard005 rollout reached98.85 degrees and returned closed. It uses the
archived13mm pre-pinch opening and14.5mm backoff, adaptive wrist control and
a100-degree commanded opening. The independent measured opening threshold
remains92degrees. Clean retains its18mm pre-pinch opening.

Clean000 passed497 frames and Hard005 passed473 frames. Each passed seven
Parquet streams and full decoding of five videos. These are one tested sample
per split.
