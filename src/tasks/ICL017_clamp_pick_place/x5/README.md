# ICL017 X5 task implementation

`task.py` contains the RoboDojo `TaskEnv` subclass from the task workspace. The task is registered for Clean collection through its X5 task class and the shared asset/config integration. The task-specific success evaluator is in `success.py`.

Clean and Hard collection are registered through the X5 task class. This package update does not trigger or claim a new collection run.
