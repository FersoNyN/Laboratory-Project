# task 5
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                            brier_score_loss, confusion_matrix, f1_score, precision_score,
                            recall_score, roc_auc_score)

REQUIRED = ['network_flow_id', 'source_label', 'actual_class', 'predicted_class', 'attack_probability']


def resolve_model_directory(path):
    path = Path(path.strip().strip('"')).expanduser()
    if path.is_file() and path.name == 'latest_model.txt':
        pointer = path
    elif path.is_dir() and (path / 'evaluation.json').is_file():
        return path.resolve()
    elif path.is_file() and path.suffix == '.joblib':
        return path.parent.resolve()
    else:
        pointer = path / 'latest_model.txt'
    if not pointer.is_file():
        raise ValueError('Choose a model folder containing evaluation.json and test_predictions.csv, or the models folder containing latest_model.txt.')
    target = Path(pointer.read_text(encoding='utf-8-sig').strip().strip('"')).expanduser()
    if not target.is_absolute() and not target.exists():
        target = pointer.parent / target
    directory = target.parent if target.suffix == '.joblib' else target
    if not (directory / 'evaluation.json').is_file():
        raise ValueError('The latest-model pointer does not resolve to an evaluation folder on this computer. Enter that folder directly.')
    return directory.resolve()


def compute_metrics(frame):
    actual = frame.actual_class.eq('ATTACK').astype(int)
    predicted = frame.predicted_class.eq('ATTACK').astype(int)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in matrix.ravel()]
    metrics = dict(accuracy=float(accuracy_score(actual, predicted)),
                   precision=float(precision_score(actual, predicted, zero_division=0)),
                   recall=float(recall_score(actual, predicted, zero_division=0)),
                   f1=float(f1_score(actual, predicted, zero_division=0)),
                   balanced_accuracy=float(balanced_accuracy_score(actual, predicted)),
                   roc_auc=float(roc_auc_score(actual, frame.attack_probability)),
                   average_precision=float(average_precision_score(actual, frame.attack_probability)),
                   majority_baseline_accuracy=float(max(tn + fp, tp + fn) / len(frame)),
                   brier_score=float(brier_score_loss(actual, frame.attack_probability)),
                   false_positive_rate=fp / (tn + fp), false_negative_rate=fn / (tp + fn),
                   true_negative=tn, false_positive=fp, false_negative=fn, true_positive=tp,
                   confusion_matrix=matrix.tolist(), confusion_matrix_order=['BENIGN', 'ATTACK'])
    return metrics


def load_evaluation(path):
    directory = resolve_model_directory(path)
    metadata = json.loads((directory / 'evaluation.json').read_text(encoding='utf-8-sig'))
    frame = pd.read_csv(directory / 'test_predictions.csv', keep_default_na=False)
    if any(column not in frame for column in REQUIRED) or frame.empty:
        raise ValueError('The saved full-test CSV is empty or lacks required columns.')
    frame = frame[REQUIRED].copy()
    ids = pd.to_numeric(frame.network_flow_id, errors='raise')
    if not np.isfinite(ids).all() or (ids <= 0).any() or (ids % 1 != 0).any() or ids.duplicated().any():
        raise ValueError('Test flow IDs must be unique positive integers.')
    frame['network_flow_id'] = ids.astype('int64')
    for key in ['actual_class', 'predicted_class']:
        if not frame[key].isin(['BENIGN', 'ATTACK']).all():
            raise ValueError('Unexpected class name in the saved test CSV.')
    source = frame.source_label.astype(str).str.strip()
    if source.eq('').any() or not np.array_equal(np.where(source.str.upper() == 'BENIGN', 'BENIGN', 'ATTACK'), frame.actual_class):
        raise ValueError('Original source labels disagree with binary ground truth.')
    frame['attack_probability'] = pd.to_numeric(frame.attack_probability, errors='raise')
    if not np.isfinite(frame.attack_probability).all() or not frame.attack_probability.between(0, 1).all():
        raise ValueError('Attack scores must be finite values between 0 and 1.')
    threshold = float(metadata['threshold'])
    if not 0 < threshold < 1:
        raise ValueError('Invalid saved classification threshold.')
    if not np.array_equal(np.where(frame.attack_probability >= threshold, 'ATTACK', 'BENIGN'), frame.predicted_class):
        raise ValueError('Predictions disagree with the model threshold. Use the original test CSV.')
    if len(frame) != metadata.get('test_flows') or set(frame.actual_class) != {'BENIGN', 'ATTACK'}:
        raise ValueError('Use the complete held-out test CSV with both classes, not the dashboard prediction preview.')
    metrics = compute_metrics(frame)
    for key, expected in metadata.get('metrics', {}).items():
        if key not in metrics:
            continue
        matches = np.isclose(metrics[key], expected, rtol=1e-9, atol=1e-10) if isinstance(expected, (int, float)) else metrics[key] == expected
        if not matches:
            raise ValueError(f'The test CSV and evaluation.json disagree on {key}; select files from the same model run.')
    counts = {str(k): int(v) for k, v in frame.groupby('source_label').size().items()}
    if metadata.get('test_labels') is not None and counts != metadata['test_labels']:
        raise ValueError('The source-label counts do not match the recorded full test set.')
    actual = frame.actual_class.eq('ATTACK').astype(int)
    predicted = frame.predicted_class.eq('ATTACK').astype(int)
    frame['outcome'] = np.select([(actual == 0) & (predicted == 0), (actual == 0) & (predicted == 1),
                                 (actual == 1) & (predicted == 0)], ['TN', 'FP', 'FN'], default='TP')
    label_rows = []
    for label in sorted(set(metadata.get('train_labels', {})) | set(counts)):
        rows = frame.loc[frame.source_label == label]
        n = len(rows)
        false_positive = int(rows.outcome.eq('FP').sum())
        false_negative = int(rows.outcome.eq('FN').sum())
        correct = n - false_positive - false_negative
        label_rows.append(dict(source_label=label, test_flows=n, detected=correct if label.strip().upper() != 'BENIGN' else None,
                               correct=correct, false_positive=false_positive, false_negative=false_negative,
                               correct_rate=correct / n if n else None,
                               error_rate=(false_positive + false_negative) / n if n else None,
                               support='Not tested' if not n else ('Small sample (<20)' if n < 20 else 'Tested')))
    return dict(directory=str(directory), metadata=metadata, frame=frame, metrics=metrics, labels=pd.DataFrame(label_rows))


def load_error_details(directory, errors):
    """Optional stored paths are accepted only when they match the displayed test errors."""
    path = Path(directory) / 'error_explanations.jsonl'
    if not path.is_file():
        # Read older results without requiring them to be regenerated.
        path = Path(directory) / 'task5_evaluation' / 'error_explanations.jsonl'
    if not path.is_file():
        return {}, 'No saved error paths found. The metrics and error analysis are complete without this optional file.'
    expected = errors.set_index('network_flow_id')
    details, rejected = {}, 0
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError('Invalid stored error explanation.')
            flow_id = item.get('network_flow_id')
            if flow_id not in expected.index:
                rejected += 1
                continue
            row = expected.loc[flow_id]
            matches = (item.get('source_label') == row.source_label and item.get('outcome') == row.outcome
                       and item.get('predicted_class') == row.predicted_class and item.get('actual_class') == row.actual_class)
            try:
                matches = matches and bool(np.isclose(float(item['attack_probability']), row.attack_probability, rtol=1e-9, atol=1e-10))
            except (TypeError, ValueError, KeyError):
                matches = False
            if matches and isinstance(item.get('explanation'), dict):
                details[int(flow_id)] = item
            else:
                rejected += 1
    message = f'{rejected:,} mismatched explanation records were ignored.' if rejected else ''
    return details, message
