"""Train the full-kernel SBDN model on PROMISE12."""

from training_cli import main as train, parse_args as parse_training_args


def parse_args(argv=None):
    return parse_training_args('PROMISE12', argv)


def main(argv=None):
    train('PROMISE12', argv)


if __name__ == '__main__':
    main()
