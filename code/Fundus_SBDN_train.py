"""Train the full-kernel SBDN model on Fundus."""

from training_cli import main as train, parse_args as parse_training_args


def parse_args(argv=None):
    return parse_training_args('Fundus', argv)


def main(argv=None):
    train('Fundus', argv)


if __name__ == '__main__':
    main()
