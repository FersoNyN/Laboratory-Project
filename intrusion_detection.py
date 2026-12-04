# Task 3

#installed:
# py -m pip install "joblib>=1.4,<2"
# py -m pip install "scikit-learn>=1.6,<2"


# To run training:  py .\intrusion_detection.py train

#To run prediction: $modelPath = Get-Content .\models\latest_model.txt 
#To run prediction:  py .\intrusion_detection.py predict --model "$modelPath"

#save predictions: py .\intrusion_detection.py predict --model "$modelPath" --save
import argparse
import csv
import getpass
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg
import sklearn
from psycopg.types.json import Jsonb
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                            confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

FEATURE_NAMES = (
    'ack_flag_count', 'act_data_pkt_fwd', 'active_max', 'active_mean', 'active_min', 'active_std',
    'average_packet_size', 'avg_bwd_segment_size', 'bwd_header_length', 'bwd_iat_max',
    'bwd_iat_mean', 'bwd_iat_min', 'bwd_iat_std', 'bwd_iat_total', 'bwd_packet_length_max',
    'bwd_packet_length_mean', 'bwd_packet_length_min', 'bwd_packet_length_std', 'bwd_packets_s',
    'down_up_ratio', 'ece_flag_count', 'fin_flag_count', 'flow_bytes_s', 'flow_duration',
    'flow_iat_max', 'flow_iat_mean', 'flow_iat_min', 'flow_iat_std', 'flow_packets_s',
    'fwd_header_length', 'fwd_iat_max', 'fwd_iat_mean', 'fwd_iat_min', 'fwd_iat_std',
    'fwd_iat_total', 'fwd_packet_length_max', 'fwd_packet_length_mean', 'fwd_packet_length_min',
    'fwd_packet_length_std', 'fwd_packets_s', 'fwd_psh_flags', 'idle_max', 'idle_mean',
    'idle_min', 'idle_std', 'init_win_bytes_backward', 'init_win_bytes_forward',
    'max_packet_length', 'min_packet_length', 'min_seg_size_forward', 'packet_length_mean',
    'packet_length_std', 'packet_length_variance', 'psh_flag_count', 'rst_flag_count',
    'subflow_bwd_bytes', 'syn_flag_count', 'total_backward_packets', 'total_fwd_packets',
    'total_length_of_bwd_packets', 'total_length_of_fwd_packets', 'urg_flag_count',
)
THRESHOLD = 0.5
SAMPLE_SQL = """
SELECT id, original_label, features FROM network_flows
WHERE original_label IS NOT NULL AND BTRIM(original_label) <> ''
  AND (('x' || SUBSTR(MD5(id::text || ':' || %s), 1, 8))::bit(32)::bigint < %s)
ORDER BY id LIMIT %s
"""
PREDICTION_SQL = """
INSERT INTO prediction_results
(network_flow_id, model_version, predicted_class, attack_probability, explanation)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (network_flow_id, model_version) DO NOTHING
RETURNING id
"""
EVENT_SQL = """
INSERT INTO security_events (prediction_id, severity, summary)
VALUES (%s, %s, %s) ON CONFLICT (prediction_id) DO NOTHING
"""


def clean_features(features, strict=True):
    if not isinstance(features, dict):
        raise ValueError('Expected a JSONB feature object.')
    if strict and set(features) != set(FEATURE_NAMES):
        missing = sorted(set(FEATURE_NAMES) - set(features))
        extra = sorted(set(features) - set(FEATURE_NAMES))
        raise ValueError(f'Expected your 62-feature schema. Missing: {missing}; extra: {extra}')
    values = np.full(len(FEATURE_NAMES), np.nan, dtype=np.float32)
    for i, name in enumerate(FEATURE_NAMES):
        raw = features.get(name)
        if raw is None or isinstance(raw, (bool, str)):
            continue
        try:
            value = float(raw)
            # Negative sentinel values and float32-unsafe magnitudes are unavailable.
            if math.isfinite(value) and 0 <= value <= 1e30:
                values[i] = value
        except (TypeError, ValueError, OverflowError):
            pass
    return values


def connect(args, readonly=True):
    connection = psycopg.connect(host=args.host, port=args.port, dbname=args.database,
                                user=args.username, password=getpass.getpass('PostgreSQL password: '),
                                connect_timeout=10, application_name='zeng_intrusion_detection',
                                options='-c statement_timeout=600000')
    connection.read_only = readonly
    connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    return connection


def collect_sample(connection, fraction, seed, max_rows, batches=None):
    X = np.empty((max_rows, len(FEATURE_NAMES)), dtype=np.float32)
    ids = np.empty(max_rows, dtype=np.int64)
    labels = []
    with connection.cursor(name='zeng_training_sample') as cursor:
        cursor.itersize = 2000
        sql = SAMPLE_SQL
        parameters = [str(seed), int(fraction * 2**32)]
        if batches:
            sql = sql.replace('ORDER BY id LIMIT %s', 'AND import_batch_id = ANY(%s) ORDER BY id LIMIT %s')
            parameters.append(batches)
        cursor.execute(sql, (*parameters, max_rows + 1))
        for n, (flow_id, label, features) in enumerate(cursor):
            if n == max_rows:
                raise ValueError(f'Sample exceeds {max_rows:,} flows. Lower --sample-fraction or increase --max-rows; no truncated model was trained.')
            X[n] = clean_features(features)
            ids[n] = flow_id
            labels.append(label.strip())
            if (n + 1) % 25000 == 0:
                print(f'Read {n + 1:,} sampled flows...', flush=True)
    n = len(labels)
    if n < 50:
        raise ValueError('Fewer than 50 labeled sampled flows; increase --sample-fraction.')
    return X[:n], ids[:n], np.array(labels, dtype=object)


def vector_groups(X):
    # Hash the cleaned model inputs, excluding labels and provenance.
    return np.array([hashlib.blake2b(row.tobytes(), digest_size=16).hexdigest() for row in X])


def fit_and_evaluate(X, ids, labels, seed=42):
    y = (np.char.upper(labels.astype(str)) != 'BENIGN').astype(np.int8)
    if len(np.unique(y)) != 2 or np.bincount(y).min() < 5:
        raise ValueError('Training needs both BENIGN and ATTACK, with at least five examples of each.')
    groups = vector_groups(X)
    if any(len(np.unique(groups[y == cls])) < 5 for cls in [0, 1]):
        raise ValueError('Need at least five distinct feature groups for each binary class.')
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train, test = next(splitter.split(X, y, groups))
    if any(len(np.unique(y[part])) < 2 for part in [train, test]):
        raise ValueError('The fixed grouped split does not contain both classes. Increase the sample; no scores were reported.')
    assert not set(groups[train]).intersection(groups[test])
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('tree', DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=seed)),
    ])
    pipeline.fit(X[train], y[train])
    probability = pipeline.predict_proba(X[test])[:, list(pipeline.classes_).index(1)]
    predicted = (probability >= THRESHOLD).astype(np.int8)
    matrix = confusion_matrix(y[test], predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel().tolist()
    metrics = dict(
        accuracy=float(accuracy_score(y[test], predicted)),
        balanced_accuracy=float(balanced_accuracy_score(y[test], predicted)),
        precision=float(precision_score(y[test], predicted, zero_division=0)),
        recall=float(recall_score(y[test], predicted, zero_division=0)),
        f1=float(f1_score(y[test], predicted, zero_division=0)),
        roc_auc=float(roc_auc_score(y[test], probability)),
        average_precision=float(average_precision_score(y[test], probability)),
        majority_baseline_accuracy=float(max(np.bincount(y[test])) / len(test)),
        confusion_matrix=matrix.tolist(), confusion_matrix_order=['BENIGN', 'ATTACK'],
        true_negative=tn, false_positive=fp, false_negative=fn, true_positive=tp,
    )
    report = dict(
        model='DecisionTreeClassifier', max_depth=8, min_samples_leaf=20, threshold=THRESHOLD,
        sampled_flows=len(X), train_flows=len(train), test_flows=len(test),
        distinct_feature_vectors=int(len(np.unique(groups))),
        missing_measurements=int(np.isnan(X).sum()),
        all_missing_training_features=[FEATURE_NAMES[i] for i in np.flatnonzero(np.isnan(X[train]).all(axis=0))],
        split='Fixed first fold of seeded 5-fold StratifiedGroupKFold, grouped by identical cleaned feature vectors',
        train_labels=dict(Counter(str(v) for v in labels[train])),
        test_labels=dict(Counter(str(v) for v in labels[test])),
        metrics=metrics,
        limitations=[
            'Within-dataset baseline, not an unseen-day or unseen-network evaluation.',
            'Identical cleaned vectors cannot cross the split; related sessions and near duplicates still may.',
            'Existing feature selection inspected the full dataset before this split.',
            'A uniform sample may omit rare attacks. Scores do not establish production detection quality.',
            'Leaf attack probabilities are uncalibrated model estimates, not real-world risk probabilities.',
            'Original nonempty labels other than BENIGN are treated as ATTACK.',
        ],
    )
    bundle = dict(pipeline=pipeline, feature_names=list(FEATURE_NAMES), threshold=THRESHOLD,
                  train_ids=set(int(v) for v in ids[train]), test_ids=set(int(v) for v in ids[test]),
                  sklearn_version=sklearn.__version__, report=report)
    evaluation = pd.DataFrame(dict(network_flow_id=ids[test], source_label=labels[test],
                                   actual_class=np.where(y[test], 'ATTACK', 'BENIGN'),
                                   predicted_class=np.where(predicted, 'ATTACK', 'BENIGN'),
                                   attack_probability=probability))
    return bundle, evaluation


def write_training_outputs(bundle, evaluation, root, fraction, seed):
    version = 'dt-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = root / version
    directory.mkdir(parents=True, exist_ok=False)
    bundle['model_version'] = version
    bundle['report'].update(model_version=version, sample_fraction=fraction, random_seed=seed,
                            python_version=platform.python_version(), sklearn_version=sklearn.__version__)
    joblib.dump(bundle, directory / 'model.joblib', compress=3)
    (directory / 'evaluation.json').write_text(json.dumps(bundle['report'], indent=2), encoding='utf-8')
    evaluation.to_csv(directory / 'test_predictions.csv', index=False)
    # A convenient pointer, not a copy of or replacement for the saved version.
    (root / 'latest_model.txt').write_text(str((directory / 'model.joblib').resolve()), encoding='utf-8')
    return directory


def explain_row(bundle, raw):
    transformed = bundle['pipeline']['imputer'].transform(raw.reshape(1, -1)).astype(np.float32)[0]
    estimator = bundle['pipeline']['tree']
    tree = estimator.tree_
    path = []
    node = 0
    while tree.children_left[node] != tree.children_right[node]:
        index = int(tree.feature[node])
        threshold = float(tree.threshold[node])
        goes_left = bool(transformed[index] <= threshold)
        path.append(dict(feature=bundle['feature_names'][index], value=float(transformed[index]),
                         operator='<=' if goes_left else '>', threshold=threshold,
                         imputed=bool(np.isnan(raw[index]))))
        node = int(tree.children_left[node] if goes_left else tree.children_right[node])
    return dict(method='decision_tree_path', rules=path, leaf_id=node,
                leaf_training_samples=int(tree.n_node_samples[node]),
                missing_feature_count=int(np.isnan(raw).sum()),
                probability_note='Uncalibrated training-leaf attack fraction; not a calibrated real-world risk.',
                threshold=bundle['threshold'])


def predict_records(bundle, records):
    if not records:
        return []
    X = np.stack([clean_features(row[1]) for row in records])
    probabilities = bundle['pipeline'].predict_proba(X)[:, list(bundle['pipeline'].classes_).index(1)]
    output = []
    for (flow_id, _), raw, probability in zip(records, X, probabilities, strict=True):
        explanation = explain_row(bundle, raw)
        explanation['data_split'] = ('train' if flow_id in bundle['train_ids'] else
                                     'test' if flow_id in bundle['test_ids'] else 'not_in_training_sample')
        output.append(dict(network_flow_id=int(flow_id), model_version=bundle['model_version'],
                           predicted_class='ATTACK' if probability >= bundle['threshold'] else 'BENIGN',
                           attack_probability=float(probability), explanation=explanation))
    return output


def store_predictions(cursor, predictions):
    inserted, events = 0, 0
    for row in predictions:
        cursor.execute(PREDICTION_SQL, (row['network_flow_id'], row['model_version'], row['predicted_class'],
                                       row['attack_probability'], Jsonb(row['explanation'])))
        result = cursor.fetchone()
        if result is None:
            continue
        inserted += 1
        if row['predicted_class'] == 'ATTACK':
            severity = 'HIGH' if row['attack_probability'] >= 0.8 else 'MEDIUM'
            cursor.execute(EVENT_SQL, (result[0], severity,
                           f"Model {row['model_version']} flagged flow {row['network_flow_id']}; review required."))
            events += 1
    return inserted, events


def train(args):
    with connect(args) as connection:
        X, ids, labels = collect_sample(connection, args.sample_fraction, args.seed, args.max_rows, args.batch)
        with connection.cursor() as cursor:
            query = 'SELECT id, source_file, source_sha256, row_count FROM import_batches'
            cursor.execute(query + (' WHERE id = ANY(%s)' if args.batch else '') + ' ORDER BY id',
                           (args.batch,) if args.batch else ())
            imports = [dict(batch_id=row[0], source_file=row[1], source_sha256=row[2], row_count=row[3]) for row in cursor.fetchall()]
            if args.batch and {item['batch_id'] for item in imports} != set(args.batch):
                raise ValueError('One or more requested training import batches do not exist.')
    print(f'Training and evaluating on {len(ids):,} sampled flows...', flush=True)
    bundle, evaluation = fit_and_evaluate(X, ids, labels, args.seed)
    bundle['report']['source_imports'] = imports
    directory = write_training_outputs(bundle, evaluation, args.output, args.sample_fraction, args.seed)
    print(json.dumps(bundle['report']['metrics'], indent=2))
    print(f'Outputs: {directory.resolve()}\nModel: {(directory / "model.joblib").resolve()}')
    print('No database predictions or events were written by training.')


def load_model(path):
    # Only load model files you created: joblib uses Python pickle internally.
    bundle = joblib.load(path)
    if bundle.get('sklearn_version') != sklearn.__version__:
        raise ValueError('The scikit-learn version differs from training. Use the training version or retrain.')
    if bundle.get('feature_names') != list(FEATURE_NAMES):
        raise ValueError('Model feature schema differs from this module.')
    return bundle


def predict(args):
    bundle = load_model(args.model)
    clauses, parameters = ['id > %s'], [args.after_id]
    if args.batch:
        clauses.append('import_batch_id = ANY(%s)'); parameters.append(args.batch)
    if args.scope == 'test':
        clauses.append('id = ANY(%s)'); parameters.append(sorted(bundle['test_ids']))
    elif args.scope == 'unseen':
        clauses.append('NOT (id = ANY(%s))'); parameters.append(sorted(bundle['train_ids'] | bundle['test_ids']))
    where = ' AND '.join(clauses)
    query = f'SELECT id, features FROM network_flows WHERE {where} ORDER BY id LIMIT %s'
    parameters.append(args.limit)
    # One transaction covers this bounded prediction run and all linked events.
    with connect(args, readonly=not args.save) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, parameters)
            records = cursor.fetchall()
            predictions = predict_records(bundle, records)
            if args.save:
                inserted, events = store_predictions(cursor, predictions)
                print(f'Saved {inserted:,} new predictions and {events:,} new review events.')
    counts = Counter(row['predicted_class'] for row in predictions)
    print(f'Predicted {len(predictions):,} flows: {counts["BENIGN"]:,} BENIGN; {counts["ATTACK"]:,} ATTACK.')
    if not args.save:
        for row in predictions[:10]:
            print(f'Flow {row["network_flow_id"]}: {row["predicted_class"]} · attack score {row["attack_probability"]:.2%}')
    if records:
        print(f'Last flow ID: {records[-1][0]}. Use --after-id {records[-1][0]} to continue the same scope.')
    print('Database writes enabled.' if args.save else 'Preview only: no predictions or events were saved to PostgreSQL.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ['train', 'predict']:
        sub = commands.add_parser(name)
        sub.add_argument('--host', default='localhost')
        sub.add_argument('--port', type=int, default=5432)
        sub.add_argument('--database', default='zeng_security')
        sub.add_argument('--username', default='postgres')
        sub.add_argument('--batch', type=int, nargs='+', help='Restrict to these import batch IDs; omit to include all eligible batches')
        if name == 'train':
            sub.add_argument('--sample-fraction', type=float, default=0.1)
            sub.add_argument('--max-rows', type=int, default=300000)
            sub.add_argument('--seed', type=int, default=42)
            sub.add_argument('--output', type=Path, default=Path('models'))
        else:
            sub.add_argument('--model', type=Path, required=True)
            sub.add_argument('--scope', choices=['test', 'unseen', 'all'], default='test')
            sub.add_argument('--after-id', type=int, default=0)
            sub.add_argument('--limit', type=int, default=1000)
            sub.add_argument('--save', action='store_true')
    args = parser.parse_args()
    if args.batch and any(value <= 0 for value in args.batch):
        parser.error('--batch IDs must be positive.')
    if args.command == 'train' and (not 0 < args.sample_fraction <= 1 or args.max_rows < 50):
        parser.error('Use 0 < --sample-fraction <= 1 and --max-rows >= 50.')
    if args.command == 'predict' and (not 1 <= args.limit <= 10000 or args.after_id < 0):
        parser.error('Use 1 <= --limit <= 10000 and --after-id >= 0.')
    try:
        train(args) if args.command == 'train' else predict(args)
    except psycopg.Error as error:
        print(f'PostgreSQL error [{error.sqlstate}]: {error.diag.message_primary or "Connection failed"}', file=sys.stderr)
        sys.exit(1)
    except (ValueError, OSError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
