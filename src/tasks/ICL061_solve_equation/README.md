# ICL061_solve_equation

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- clean `sim_franka/ICL061_solve_equation/clean/episode_000/source` → `native`.
- hard `sim_franka/ICL061_solve_equation/hard/episode000/source` → `variants/hard`.

The registered Franka Hard sample replays episode 000 with the source texture,
lighting, and distractors. The robot, table geometry, and cameras use the
shared Franka configuration.

```bash
python scripts/collect.py --robot franka --task ICL061 --split hard --gpu 0
```
