import argparse
import logging
from pathlib import Path

import numpy as np

from source.data.DataGenerator import DataGenerator
from source.data.utils import visualise_data
from source.train.NaiveBayesTrainer import NaiveBayesClassifier
from source.evaluate.NaiveBayesEvaluator import NaiveBayesEvaluator

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / 'output'


def seed_packages(seed_val=666):
    logging.info('seed packages')
    np.random.seed(seed_val)


def create_labeled_dataset(sample_size=1000) -> np.ndarray:
    logging.info('create labeled dataset')
    data_arr_labeled = DataGenerator.create_data(sample_size)
    return data_arr_labeled


def setup_logger(verbose: bool = False):
    logging.basicConfig(format='%(asctime)s - %(message)s', datefmt='%d-%b-%yT%H:%M:%S',
                        level=logging.DEBUG if verbose else logging.INFO)
    # keep third-party debug output (matplotlib font search etc.) out of --verbose
    for name in ('matplotlib', 'PIL'):
        logging.getLogger(name).setLevel(logging.INFO)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog='python -m source.main',
                                     description='Train and evaluate a naive Bayes classifier on synthetic 2D data.')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR,
                        help='directory for the generated figures (default: %(default)s)')
    parser.add_argument('--no-plots', action='store_true', help='do not create any figures')
    parser.add_argument('--verbose', action='store_true', help='enable per-sample debug logging')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    setup_logger(args.verbose)
    seed_packages()
    dataset_training = create_labeled_dataset()
    dataset_evaluation = create_labeled_dataset(1500)

    if not args.no_plots:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        visualise_data(dataset_training, args.output_dir / 'training_data.png')

    x1_bins = [-1e-7, 0.2, 0.4, 0.6, 0.8, 1.0]
    x2_bins = [-1e-7, 0.2, 0.4, 0.6, 0.8, 1.0]

    classifier = NaiveBayesClassifier(x1_bins, x2_bins)
    classifier.learn(dataset_training)
    training_result = classifier.get_training_result()

    if not args.no_plots:
        visualise_data(dataset_evaluation, args.output_dir / 'evaluation_data.png')

    evaluator = NaiveBayesEvaluator(x1_bins, x2_bins, training_result)
    evaluator.evaluate(dataset_evaluation)


if __name__ == '__main__':
    main()
