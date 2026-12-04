##Task 5
# TODO: decide if remove the file or keep it
# To run on powershell
# Si necesita el path de nuevo, ponerlo como:
# $modelPath = (Get-Content .\models\latest_model.txt -Raw).Trim()
# $modelDir = Split-Path -Parent $modelPath

# For running es:
# py .\evaluate_detection.py --model-dir "$modelDir"

# Without --batch, validate the saved test evaluation and optionally prepare error
# paths. With --batch, evaluate those complete new imports using a frozen model.

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import psycopg

from evaluation_data import compute_metrics, load_evaluation, resolve_model_directory
from intrusion_detection import clean_features, connect, load_model


FLOW_COLUMNS = 'id, original_label, features'


def evaluate_batches(args, directory):
    bundle = load_model(directory / 'model.joblib')
    batches = sorted(set(args.batch))
    # This stable destination is refreshed on reruns, rather than creating a
    # timestamped folder for every evaluation of the same population.
    output = args.output or directory / 'evaluations' / ('batches-' + '-'.join(map(str, batches)))
    output = output.resolve()
    if (output / 'model.joblib').exists() or output == directory:
        raise ValueError('A batch evaluation must not overwrite a trained model folder.')
    if (output / 'evaluation.json').is_file():
        previous = json.loads((output / 'evaluation.json').read_text(encoding='utf-8-sig'))
        if previous.get('evaluation_kind') != 'new_import_batches' or previous.get('model_version') != bundle['model_version']:
            raise ValueError('This destination contains a different evaluation. Choose its matching batch folder.')
    predictions = []
    excluded = bundle['train_ids'] | bundle['test_ids']
    with connect(args) as connection:
        with connection.cursor() as cursor:
            cursor.execute('SELECT id, source_file, source_sha256, row_count FROM import_batches '
                           'WHERE id = ANY(%s) ORDER BY id', (batches,))
            imports = [dict(batch_id=r[0], source_file=r[1], source_sha256=r[2], row_count=r[3])
                       for r in cursor.fetchall()]
        if {item['batch_id'] for item in imports} != set(batches):
            raise ValueError('One or more requested import batches do not exist.')
        with connection.cursor(name='zeng_batch_evaluation') as cursor:
            cursor.itersize = 2000
            cursor.execute('SELECT ' + FLOW_COLUMNS + ' FROM network_flows '
                           'WHERE import_batch_id = ANY(%s) ORDER BY id', (batches,))
            while rows := cursor.fetchmany(2000):
                if any(row[0] in excluded for row in rows):
                    raise ValueError('These batches contain rows in the model training/test sample. '
                                     'Choose entirely new imports for an independent batch evaluation.')
                if any(not row[1] or not row[1].strip() for row in rows):
                    raise ValueError('Every evaluated flow needs a verified original ground-truth label.')
                inputs = np.stack([clean_features(row[2]) for row in rows])
                scores = bundle['pipeline'].predict_proba(inputs)[:, list(bundle['pipeline'].classes_).index(1)]
                for row, score in zip(rows, scores, strict=True):
                    label = row[1].strip()
                    actual = 'BENIGN' if label.upper() == 'BENIGN' else 'ATTACK'
                    predicted = 'ATTACK' if score >= bundle['threshold'] else 'BENIGN'
                    predictions.append(dict(network_flow_id=int(row[0]), source_label=label,
                                            actual_class=actual, predicted_class=predicted,
                                            attack_probability=float(score)))
    expected_count = sum(item['row_count'] for item in imports)
    if len(predictions) != expected_count or not predictions:
        raise ValueError('Import row counts differ from the database, or the selected batches are empty.')
    frame = pd.DataFrame(predictions)
    if set(frame.actual_class) != {'BENIGN', 'ATTACK'}:
        raise ValueError('The current evaluation dashboard requires both benign and attack ground-truth examples.')
    metadata = dict(model_version=bundle['model_version'], threshold=bundle['threshold'],
                    evaluation_kind='new_import_batches', test_flows=len(frame),
                    train_flows=bundle['report']['train_flows'],
                    train_labels=bundle['report'].get('train_labels', {}),
                    test_labels=dict(Counter(frame.source_label)), source_imports=imports,
                    split='Complete selected import batches, excluded from the saved model training/test IDs; no retraining',
                    metrics=compute_metrics(frame))
    # Validate exactly the same files the dashboard will read before publishing.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.evaluation-', dir=output.parent) as tmp:
        staging = Path(tmp)
        (staging / 'evaluation.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
        frame.to_csv(staging / 'test_predictions.csv', index=False)
        load_evaluation(str(staging))
        output.mkdir(parents=True, exist_ok=True)
        for name in ['evaluation.json', 'test_predictions.csv']:
            (staging / name).replace(output / name)
    return load_evaluation(str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True, help='Model folder, or models containing latest_model.txt')
    parser.add_argument('--batch', type=int, nargs='+', help='Evaluate complete NEW import batches using the unchanged model')
    parser.add_argument('--output', type=Path, help='Batch evaluation folder; default MODEL/evaluations/batches-IDS')
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', type=int, default=5432)
    parser.add_argument('--database', default='zeng_security')
    parser.add_argument('--username', default='postgres')
    args = parser.parse_args()
    if args.batch and any(value <= 0 for value in args.batch):
        parser.error('--batch IDs must be positive.')
    if args.output and not args.batch:
        parser.error('--output is only used with --batch.')
    try:
        directory = resolve_model_directory(str(args.model_dir))
        if args.batch:
            result = evaluate_batches(args, directory)
        else:
            result = load_evaluation(str(directory))
        print(json.dumps(result['metrics'], indent=2))
        print(f'Dashboard evaluation folder: {result["directory"]}')
        print('No model was retrained; no database predictions/events were changed; no HTML was generated.')
    except psycopg.Error as error:
        print(f'PostgreSQL error [{error.sqlstate}]: {error.diag.message_primary or "Connection failed"}', file=sys.stderr)
        raise SystemExit(1)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f'Evaluation failed: {error}', file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
