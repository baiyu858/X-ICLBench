# Task configuration files

Each task uses the same seven JSON filenames under `src/tasks/<task>/configs/`:

| File | Purpose |
| --- | --- |
| `collection.json` | Task registration, entry points, and supported collection splits |
| `scene.json` | Scene and task asset inputs |
| `randomization.json` | Seed, layout, and appearance randomization inputs |
| `motion.json` | Motion and planner settings |
| `success.json` | Task success evaluator and thresholds |
| `clean.json` | Clean scene and split settings |
| `hard.json` | Hard scene, distractor, and split settings |

Every file has a top-level integer `schema_version` and an object-valued `parameters` field. Repository-wide settings live in `src/configs/common.json`. The loader in `src/core/common/task_config.py` validates the common file and all seven task files before configuration is exposed to a caller.

Existing native entry points still consume some established task-specific configuration files while they are being migrated. The seven-file bundle records those sources and preserves the current collection contract. A configuration entry is not treated as a physical regression result.
