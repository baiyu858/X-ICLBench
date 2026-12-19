"""Execute one native episode with task-specific imports isolated in a process."""
import argparse
from .task import load_task


def run(task, entry, arguments):
    load_task(task).run_native(entry, arguments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True)
    parser.add_argument('--entry', required=True)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    run(args.task, args.entry, arguments)


if __name__ == '__main__':
    main()
