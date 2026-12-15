"""ICL036 task scope shared by scene validation and future collection."""

INSTRUCTION = (
    "Place the mouse on the mouse pad, place the keyboard into the frame, "
    "put the figurine on the stand, place the alarm clock on the drawer cabinet, "
    "then return the robot arms to their initial poses."
)


def task_factory(native_task):
    """Keep native reward semantics and align the instruction with them."""
    class OrganizeTableFranka(native_task):
        def gen_instruction(self, env_idx):
            return [INSTRUCTION]

    return OrganizeTableFranka
