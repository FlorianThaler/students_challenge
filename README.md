# Siemens Mobility AI-DA Student Challenge (2021): naive Bayes solution sketch

A solution sketch for the Siemens Mobility *AI Dependability Assessment Student Challenge*.
It trains a **naive Bayes classifier** on synthetic 2D data and evaluates it on an independent sample.

## Challenge

The task is binary classification of points in the unit square [0, 1]². A point gets one 
label if it lies in a set S and the other label otherwise. The implementation considers 
only building the classifier - the task of finding an upper bound on the probability that a new 
point is misclassified is not considered. 
The full problem statement is in [problem_definition/problem_formulation.pdf](problem_definition/problem_formulation.pdf).

## Approach

Entry point: [source/main.py](source/main.py). Write-up of method and results: [docs/main.pdf](docs/main.pdf).

- **Data** (`source/data/DataGenerator.py`): points are drawn as (f1(U1), f2(U2)) with independent
  U1, U2 ~ U(0, 1), f1(u) = (1 + cos(πu)) / 2 and f2(u) = sin(πu). S is the L1 ball of 
	radius 0.25 around (0.5, 0.5), i.e. |x1 − 0.5| + |x2 − 0.5| ≤ 0.25. Distribution 
	and S are fixed in the code.
- **Label convention as implemented**: the label is `1 - indicator_S(x)`, so 
	**label 0 = inside S** and **label 1 = outside S**. 
  In the plots, label 1 is drawn dark red and label 0 green.
- **Approach**: the unit square is split into a 5×5 grid of equal cells 
	(bin edges 0, 0.2, …, 1.0); each
  point is encoded as a one-hot vector of length 25 marking its cell.
- **Training** (`source/train/NaiveBayesTrainer.py`): Bernoulli naive Bayes with 
	class priors from the training frequencies and per-cell probabilities with 
	additive (Laplace) smoothing.
- **Evaluation** (`source/evaluate/NaiveBayesEvaluator.py`): an independent sample 
	from the same distribution, scored with a confusion matrix, accuracy, TPR and FNR.

## Usage

Run from the repository root; the code must be started as a module with `-m`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m source.main
```

Options (see `python -m source.main --help`):
- `--output-dir OUTPUT_DIR`: directory for the figures (default: `output/` in the repo root)
- `--no-plots`: do not create any figures
- `--verbose`: enable per-sample debug logging

Outputs: the metrics (accuracy, TPR, FNR) are printed in the log, and the figures are saved as
`output/training_data.png` and `output/evaluation_data.png`. Nothing is shown interactively.

## Results

Seed 666, 1000 training and 1500 evaluation samples: accuracy 0.956, TPR 0.9835, FNR 0.0165
(positive class = label 1 = outside S).

Confusion matrix on the evaluation sample (rows = ground truth, columns = prediction):

| ground truth \ prediction | 0 (inside S) | 1 (outside S) |
|---------------------------|-------------:|--------------:|
| **0 (inside S)**          |           59 |            43 |
| **1 (outside S)**         |           23 |          1375 |

## License

The code is under the MIT license (see [LICENSE](LICENSE)).
