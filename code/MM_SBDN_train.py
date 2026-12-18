"""Train the full-kernel SBDN model on MM."""

from training_cli import main as train, parse_args as parse_training_args


def parse_args(argv=None):
    return parse_training_args('MM', argv)


def main(argv=None):
    train('MM', argv)


if __name__ == '__main__':
    main()
