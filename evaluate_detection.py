##Task 5
# To run on powershell
# Cada run necesita un nuevo directory asi que toca estar cambiando el nombre del output con: 
# py .\evaluate_detection.py --model-dir "$modelDir" --error-details --output .\task5_report_v2

import argparse
import hashlib
import html
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                            brier_score_loss, confusion_matrix, f1_score, precision_score,
                            recall_score, roc_auc_score)

REQUIRED = ['network_flow_id', 'source_label', 'actual_class', 'predicted_class', 'attack_probability']
LIMITATIONS = [
    'Identical cleaned feature vectors were grouped during the original split, but related sessions and near duplicates can still cross partitions.',
    'The retained feature set was chosen after examining the full dataset. This prior inspection limits the claim of a completely untouched test set.',
    'Uniform sampling can omit rare attacks. A label with no test examples has unknown detection performance; even high recall with very few examples is weak evidence.',
    'The data was collected in a controlled environment in 2017. Network behavior, applications and attack techniques change over time.',
    'The evaluation treats the dataset labels as ground truth. Labeling or flow-extraction errors can affect apparent false positives and false negatives.',
    'Binary classification identifies BENIGN versus ATTACK; per-label analysis below measures detection coverage, not attack-type classification.',
    'Leaf attack scores are uncalibrated model estimates. Neither a high score nor a HIGH review priority confirms an incident or its severity.',
    'Feature importance and decision paths describe model behavior, not causal proof of malicious activity. Correlated or dataset-specific features can look useful.',
    'Observed test prevalence affects precision. The same detector can generate a much larger fraction of false alerts in a lower-attack operational environment.',
    'A flow-based offline classifier is not a validated live intrusion prevention system. These tests do not measure live latency, throughput or resistance to evasion.',
    'Do not tune feature selection, tree parameters or score thresholds against these inspected test results and then report them as a fresh final evaluation. Use separate validation data and a new untouched final test.',
]


def read_inputs(directory):
    metadata = json.loads((directory / 'evaluation.json').read_text(encoding='utf-8'))
    frame = pd.read_csv(directory / 'test_predictions.csv', keep_default_na=False)
    if any(name not in frame for name in REQUIRED):
        raise ValueError('test_predictions.csv does not contain the expected task-3 columns.')
    if frame.empty:
        raise ValueError('Test predictions file is empty.')
    ids = pd.to_numeric(frame.network_flow_id, errors='raise')
    if not np.isfinite(ids).all() or (ids <= 0).any() or (ids % 1 != 0).any() or ids.duplicated().any():
        raise ValueError('Flow IDs must be unique positive integers.')
    frame['network_flow_id'] = ids.astype('int64')
    for column in ['actual_class', 'predicted_class']:
        if not frame[column].isin(['BENIGN', 'ATTACK']).all():
            raise ValueError(f'Unexpected binary label in {column}.')
    source = frame.source_label.astype(str).str.strip()
    if source.eq('').any():
        raise ValueError('Empty source label in held-out data.')
    if not np.array_equal(np.where(source.str.upper() == 'BENIGN', 'BENIGN', 'ATTACK'), frame.actual_class):
        raise ValueError('Source labels disagree with saved binary ground truth.')
    frame['attack_probability'] = pd.to_numeric(frame.attack_probability, errors='raise')
    if not np.isfinite(frame.attack_probability).all() or not frame.attack_probability.between(0, 1).all():
        raise ValueError('Attack scores must be finite and between 0 and 1.')
    threshold = float(metadata['threshold'])
    if not 0 < threshold < 1:
        raise ValueError('Unsupported classification threshold.')
    expected = np.where(frame.attack_probability >= threshold, 'ATTACK', 'BENIGN')
    if not np.array_equal(expected, frame.predicted_class):
        raise ValueError('Predictions disagree with the saved threshold. Use the original unedited CSV.')
    if len(frame) != metadata.get('test_flows'):
        raise ValueError('CSV size differs from the recorded full test set. Do not use the 1,000-flow dashboard preview.')
    if set(frame.actual_class) != {'BENIGN', 'ATTACK'}:
        raise ValueError('This evaluation requires both classes in the held-out test set.')
    frame['outcome'] = np.select([
        (frame.actual_class == 'BENIGN') & (frame.predicted_class == 'BENIGN'),
        (frame.actual_class == 'BENIGN') & (frame.predicted_class == 'ATTACK'),
        (frame.actual_class == 'ATTACK') & (frame.predicted_class == 'BENIGN'),
    ], ['TN', 'FP', 'FN'], default='TP')
    return metadata, frame


def compute_metrics(frame):
    actual = (frame.actual_class == 'ATTACK').astype(int)
    predicted = (frame.predicted_class == 'ATTACK').astype(int)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in matrix.ravel()]
    return dict(accuracy=float(accuracy_score(actual, predicted)),
                balanced_accuracy=float(balanced_accuracy_score(actual, predicted)),
                precision=float(precision_score(actual, predicted, zero_division=0)),
                recall=float(recall_score(actual, predicted, zero_division=0)),
                f1=float(f1_score(actual, predicted, zero_division=0)),
                roc_auc=float(roc_auc_score(actual, frame.attack_probability)),
                average_precision=float(average_precision_score(actual, frame.attack_probability)),
                majority_baseline_accuracy=float(max(tn + fp, tp + fn) / len(frame)),
                brier_score=float(brier_score_loss(actual, frame.attack_probability)),
                false_positive_rate=fp / (tn + fp), false_negative_rate=fn / (tp + fn),
                true_negative=tn, false_positive=fp, false_negative=fn, true_positive=tp,
                confusion_matrix=matrix.tolist(), confusion_matrix_order=['BENIGN', 'ATTACK'])


def verify_saved_metrics(metadata, metrics):
    for key, expected in metadata['metrics'].items():
        if key not in metrics:
            continue
        if isinstance(expected, (int, float)):
            if not np.isclose(expected, metrics[key], rtol=1e-9, atol=1e-10):
                raise ValueError(f'Recomputed {key} differs from evaluation.json; input files may be mixed.')
        elif expected != metrics[key]:
            raise ValueError(f'Recomputed {key} differs from evaluation.json.')

def per_label_analysis(metadata, frame):
    labels = sorted(set(metadata.get('train_labels', {})) | set(metadata.get('test_labels', {})) | set(frame.source_label))
    records = []
    for label in labels:
        rows = frame.loc[frame.source_label == label]
        n = len(rows)
        correct = int((rows.actual_class == rows.predicted_class).sum())
        fp = int(rows.outcome.eq('FP').sum())
        fn = int(rows.outcome.eq('FN').sum())
        records.append(dict(source_label=label, test_flows=n, correct=correct, false_positive=fp,
                            false_negative=fn, binary_correct_rate=correct / n if n else None,
                            error_rate=(fp + fn) / n if n else None,
                            interpretation='No held-out evidence' if not n else
                                           ('Very small test support (<20)' if n < 20 else 'Observed within-dataset performance')))
    return pd.DataFrame(records)


def enrich_errors(args, frame, metadata):
    import getpass
    import joblib
    import psycopg
    import sklearn
    module_path = args.classifier.resolve()
    spec = importlib.util.spec_from_file_location('task3_classifier', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bundle = joblib.load(args.model_dir / 'model.joblib')
    if bundle.get('model_version') != metadata.get('model_version') or bundle.get('sklearn_version') != sklearn.__version__:
        raise ValueError('Model version or scikit-learn version differs from the saved training report.')
    if set(frame.network_flow_id) != bundle['test_ids'] or set(frame.network_flow_id) & bundle['train_ids']:
        raise ValueError('The CSV is not the exact saved held-out set.')
    errors = frame.loc[frame.outcome.isin(['FP', 'FN'])].copy()
    found = {}
    settings = dict(host=args.host, port=args.port, dbname=args.database, user=args.username,
                    password=getpass.getpass('PostgreSQL password: '), connect_timeout=10,
                    options='-c statement_timeout=120000')
    with psycopg.connect(**settings) as connection:
        connection.read_only = True
        connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        with connection.cursor() as cursor:
            ids = [int(v) for v in errors.network_flow_id]
            for offset in range(0, len(ids), 500):
                cursor.execute('SELECT id, original_label, observed_at, source_ip::text, source_port, '
                               'destination_ip::text, destination_port, protocol, features '
                               'FROM network_flows WHERE id = ANY(%s)', (ids[offset:offset + 500],))
                for row in cursor.fetchall():
                    found[int(row[0])] = row
    details = []
    for error in errors.itertuples(index=False):
        row = found.get(int(error.network_flow_id))
        if row is None:
            raise ValueError(f'Flow {error.network_flow_id} is missing from the current database.')
        raw = module.clean_features(row[-1])
        score = float(bundle['pipeline'].predict_proba(raw.reshape(1, -1))[0, list(bundle['pipeline'].classes_).index(1)])
        if row[1].strip() != str(error.source_label).strip() or not np.isclose(score, error.attack_probability, rtol=1e-9, atol=1e-10):
            raise ValueError(f'Flow {error.network_flow_id} no longer reproduces its saved label/score; database or model may have changed.')
        details.append(dict(network_flow_id=int(error.network_flow_id), outcome=error.outcome,
                            actual_class=error.actual_class, source_label=error.source_label,
                            predicted_class=error.predicted_class, attack_probability=score,
                            observed_at=str(row[2]), source_ip=row[3], source_port=row[4],
                            destination_ip=row[5], destination_port=row[6], protocol=row[7],
                            explanation=module.explain_row(bundle, raw)))
    return details


def build_report(metadata, frame, metrics, labels, importance, details=None):
    def escape(value):
        return html.escape(str(value))
    charts = []
    matrix = np.array(metrics['confusion_matrix'])
    fig = go.Figure(go.Heatmap(z=matrix, x=['Predicted BENIGN', 'Predicted ATTACK'],
                              y=['Actual BENIGN', 'Actual ATTACK'], colorscale='Blues',
                              text=matrix, texttemplate='%{text:,}', showscale=False))
    fig.update_layout(title='Confusion matrix — full held-out test set', yaxis_autorange='reversed')
    charts.append(fig)
    present = labels.loc[labels.test_flows > 0].copy()
    present['error_percent'] = present.error_rate * 100
    fig = px.bar(present, x='error_percent', y='source_label', orientation='h',
                 hover_data=['test_flows', 'false_positive', 'false_negative'],
                 labels={'error_percent': 'Misclassified test flows (%)', 'source_label': 'Original dataset label'},
                 title='Error rate by original label — inspect support counts')
    fig.update_layout(height=max(350, len(present) * 30 + 100))
    charts.append(fig)
    if not importance.empty:
        charts.append(px.bar(importance.head(15).sort_values('importance'), x='importance', y='feature',
                             orientation='h', title='Top training-tree feature importances (descriptive, not causal)'))
    chart_html = ''.join(fig.to_html(full_html=False, include_plotlyjs=True if i == 0 else False)
                         for i, fig in enumerate(charts))
    fp = frame.loc[frame.outcome == 'FP'].sort_values('attack_probability', ascending=False)
    fn = frame.loc[frame.outcome == 'FN'].sort_values('attack_probability')
    rates = pd.DataFrame([(key, metrics[key]) for key in ['accuracy', 'precision', 'recall', 'f1',
                         'balanced_accuracy', 'roc_auc', 'average_precision', 'majority_baseline_accuracy',
                         'false_positive_rate', 'false_negative_rate', 'brier_score']], columns=['metric', 'value'])
    rates['value'] = rates.value.map(lambda v: f'{v:.6f}')
    missed = labels.loc[labels.false_negative > 0].sort_values('false_negative', ascending=False)
    missed_text = '; '.join(f'{r.source_label}: {int(r.false_negative):,} missed of {int(r.test_flows):,} test flows'
                            for r in missed.head(5).itertuples()) or 'No missed attacks in this test set.'
    absent = labels.loc[labels.test_flows == 0, 'source_label'].tolist()
    fp_high = int((fp.attack_probability >= .9).sum())
    fn_high = int((fn.attack_probability <= .1).sum())
    path_html = ''
    if details is not None:
        path_html = '<h2>Example error decision paths (up to 10 of each type)</h2>'
        for kind in ['FP', 'FN']:
            examples = [item for item in details if item['outcome'] == kind][:10]
            for item in examples:
                rules = pd.DataFrame(item['explanation'].get('rules', []))
                path_html += ('<details><summary>' + escape(kind) + ' · flow ' + escape(item['network_flow_id'])
                              + ' · source label ' + escape(item['source_label']) + ' · score '
                              + escape(f"{item['attack_probability']:.2%}") + '</summary><p>'
                              + escape(f"{item['source_ip']}:{item['source_port']} → {item['destination_ip']}:{item['destination_port']}")
                              + '</p><div class="scroll">' + rules.to_html(index=False) + '</div></details>')
    else:
        path_html = '<p>Decision paths were not retrieved. Rerun with --error-details and a new output directory to inspect why individual mistakes followed particular branches.</p>'
    limitations = list(dict.fromkeys(LIMITATIONS + metadata.get('limitations', [])))
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Z-ENG evaluation</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1120px;margin:35px auto;padding:0 24px;color:#172033;line-height:1.6}}h1,h2{{line-height:1.2}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}}td,th{{padding:8px;border:1px solid #ccd4df;text-align:left}}th{{background:#edf3fa}}.notice{{padding:16px;background:#fff3d9;border-left:4px solid #bc7800}}.scroll{{overflow:auto}}code{{overflow-wrap:anywhere}}</style>
<h1>Z-ENG: Testing &amp; Evaluation</h1>
<p>Model: <code>{escape(metadata.get('model_version', 'unknown'))}</code><br>
Generated: {escape(datetime.now(timezone.utc).isoformat())}<br>
Dataset: CIC-IDS2017 · sample: {escape(metadata.get('sampled_flows'))} · training: {escape(metadata.get('train_flows'))} · test: {len(frame):,}</p>
<p>Split: {escape(metadata.get('split'))}<br>Seed: {escape(metadata.get('random_seed'))} · sample fraction: {escape(metadata.get('sample_fraction'))} · threshold: {escape(metadata['threshold'])}</p>
<h2>Held-out metrics</h2>{rates.to_html(index=False)}
{chart_html}
<h2>False-positive and false-negative analysis</h2>
<ul><li>False positives: {len(fp):,} / {metrics['true_negative'] + len(fp):,} benign test flows ({metrics['false_positive_rate']:.2%}).</li>
<li>False negatives: {len(fn):,} / {metrics['true_positive'] + len(fn):,} attack test flows ({metrics['false_negative_rate']:.2%}).</li>
<li>High-score false positives (score ≥ 0.9): {fp_high:,}.</li>
<li>Low-score missed attacks (score ≤ 0.1): {fn_high:,}.</li></ul>
<p>Largest missed-attack counts: {escape(missed_text)}</p>
<p>Labels seen in the sample but absent from testing: {escape(', '.join(absent) or 'None recorded')}.</p>
<h2>Per-label detection coverage</h2><p>These are binary detection results grouped by original attack label, not multiclass predictions.
Rare-label rates require caution; zero-support labels have no measured rate.</p><div class="scroll">{labels.to_html(index=False, na_rep='Not measured', float_format=lambda v: f'{v:.4f}')}</div>
<h2>False positives with highest attack scores (up to 20)</h2><div class="scroll">{fp.head(20).to_html(index=False)}</div>
<h2>Missed attacks with lowest scores (up to 20)</h2><div class="scroll">{fn.head(20).to_html(index=False)}</div>
{path_html}<h2>Limitations and further testing</h2><ul>{''.join('<li>' + escape(item) + '</li>' for item in limitations)}</ul> </html>'''

def analyze(args):
    directory = args.model_dir.resolve()
    metadata, frame = read_inputs(directory)
    metrics = compute_metrics(frame)
    verify_saved_metrics(metadata, metrics)
    if metadata.get('test_labels') is not None:
        observed = {str(k): int(v) for k, v in frame.groupby('source_label').size().items()}
        if observed != {str(k): int(v) for k, v in metadata['test_labels'].items()}:
            raise ValueError('CSV source-label counts disagree with evaluation.json.')
    labels = per_label_analysis(metadata, frame)
    importance_path = directory / 'feature_importance.csv'
    importance = pd.read_csv(importance_path) if importance_path.exists() else pd.DataFrame()
    if not importance.empty:
        if not {'feature', 'importance'}.issubset(importance.columns):
            raise ValueError('Invalid feature_importance.csv.')
        importance = importance.sort_values('importance', ascending=False)
    details = enrich_errors(args, frame, metadata) if args.error_details else None
    output = args.output or directory / 'task5_evaluation'
    output.mkdir(parents=True, exist_ok=False)
    errors = frame.loc[frame.outcome.isin(['FP', 'FN'])].copy()
    errors.to_csv(output / 'all_test_errors.csv', index=False)
    frame.loc[frame.outcome == 'FP'].sort_values('attack_probability', ascending=False).to_csv(output / 'false_positives.csv', index=False)
    frame.loc[frame.outcome == 'FN'].sort_values('attack_probability').to_csv(output / 'false_negatives.csv', index=False)
    labels.to_csv(output / 'per_label_detection.csv', index=False)
    payload = dict(model_version=metadata.get('model_version'), test_flows=len(frame), metrics=metrics,
                   original_evaluation=metadata, limitations=LIMITATIONS,
                   input_sha256={name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                                 for name in ['evaluation.json', 'test_predictions.csv']})
    (output / 'evaluation_summary.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    (output / 'evaluation_report.html').write_text(build_report(metadata, frame, metrics, labels, importance, details), encoding='utf-8')
    if details is not None:
        with (output / 'error_explanations.jsonl').open('w', encoding='utf-8') as stream:
            for item in details:
                stream.write(json.dumps(item, allow_nan=False) + '\n')
    print(json.dumps(metrics, indent=2))
    print(f'Report: {(output / "evaluation_report.html").resolve()}')
    print(f'False positives: {metrics["false_positive"]:,}; false negatives: {metrics["false_negative"]:,}')
    print('No model was retrained and no database predictions or events were changed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True, help='Directory containing evaluation.json and test_predictions.csv')
    parser.add_argument('--output', type=Path, help='New output directory; defaults to MODEL_DIR/task5_evaluation')
    parser.add_argument('--error-details', action='store_true', help='Read current feature values from PostgreSQL and reproduce error paths')
    parser.add_argument('--classifier', type=Path, default=Path('intrusion_detection.py'))
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', type=int, default=5432)
    parser.add_argument('--database', default='zeng_security')
    parser.add_argument('--username', default='postgres')
    args = parser.parse_args()
    try:
        analyze(args)
    except Exception as error:
        # Includes optional PostgreSQL errors; do not print connection parameters/password.
        print(f'Evaluation failed: {type(error).__name__}: {error}')
        raise SystemExit(1)


if __name__ == '__main__':
    main()
