# ICL017 X5 task implementation

`task.py` contains the RoboDojo `TaskEnv` subclass from the task workspace. The shared repository entry and asset/config integration remain separate from the existing Franka implementation. The task-specific success evaluator is in `success.py`.

The workspace policy currently disables Hard collection and the asset manifest records pending physics review. This package addition does not trigger or claim a new collection run.
