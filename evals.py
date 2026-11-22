"""OpalCode extraction-eval exercise, Python standard library only.

Run: python3 evals.py
Inspired by OpalCode's public AI internship emphasis on practical experiments,
performance evaluation and documentation:
https://internshala.com/internship/detail/work-from-home-artificial-intelligence-ai-internship-at-opalcode1795169660
http://opalcode.in/

A tiny offline benchmark for extracting a synthetic support-ticket category.
Expected and predicted labels are fixture data, not real model outputs. A fixed
case denominator prevents a missing or malformed output from improving the score.
Abstention is reported separately. Unknown/duplicate predictions are rejected.
Exact accuracy is task-specific, not an LLM quality or semantic-safety metric.
No models, external calls, customer data or paid services. A production eval needs
representative held-out data, leakage controls and measured model runs.
"""
import json
import unittest

LABELS = {'billing', 'access', 'bug'}


def evaluate(cases, predictions):
    """Evaluate one prediction per case, retaining every expected case in denominator.

    cases: [{id: str, expected: one of LABELS}]
    predictions: [{id: str, output: JSON string of {category: label|null}}]
    null is abstention. Fields beyond category are treated as schema errors.
    """
    if not cases:
        raise ValueError('empty benchmark')
    expected = {}
    for case in cases:
        if not isinstance(case.get('id'), str) or not case['id'] or case['id'] in expected:
            raise ValueError('bad or duplicate case id')
        if case.get('expected') not in LABELS:
            raise ValueError('bad expected label')
        expected[case['id']] = case['expected']
    seen = {}
    for prediction in predictions:
        key = prediction.get('id')
        if key not in expected or key in seen:
            raise ValueError('unknown or duplicate prediction id')
        seen[key] = prediction.get('output')
    totals = dict(correct=0, incorrect=0, missing=0, schema_error=0, abstained=0)
    rows = []
    for key, truth in expected.items():
        if key not in seen:
            result = 'missing'
        else:
            try:
                # Detect duplicate JSON fields instead of accepting last-wins.
                pairs = json.loads(seen[key], object_pairs_hook=lambda x: x)
                if not isinstance(pairs, list) or len(pairs) != 1 or not isinstance(pairs[0], tuple) or pairs[0][0] != 'category':
                    raise ValueError('bad output schema')
                label = pairs[0][1]
                if label is None:
                    result = 'abstained'
                elif isinstance(label, str) and label in LABELS:
                    result = 'correct' if label == truth else 'incorrect'
                else:
                    raise ValueError('bad predicted label')
            except (ValueError, TypeError, IndexError):
                result = 'schema_error'
        totals[result] += 1
        rows.append({'id': key, 'status': result})
    total = len(expected)
    return dict(total=total, accuracy=totals['correct'] / total,
                coverage=(totals['correct'] + totals['incorrect']) / total,
                counts=totals, rows=rows)


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.cases = [{'id': 'a', 'expected': 'billing'}, {'id': 'b', 'expected': 'access'}]

    def pred(self, key='a', output='{"category":"billing"}'):
        return {'id': key, 'output': output}

    def test_fixed_denominator(self):
        r = evaluate(self.cases, [self.pred()])
        self.assertEqual(r['accuracy'], 0.5)
        self.assertEqual(r['counts']['missing'], 1)

    def test_empty_predictions(self):
        self.assertEqual(evaluate(self.cases, [])['accuracy'], 0)

    def test_correct(self):
        r = evaluate(self.cases, [self.pred(), self.pred('b', '{"category":"access"}')])
        self.assertEqual(r['accuracy'], 1)

    def test_incorrect(self):
        self.assertEqual(evaluate(self.cases, [self.pred('a', '{"category":"bug"}')])['counts']['incorrect'], 1)

    def test_malformed_json(self):
        self.assertEqual(evaluate(self.cases, [self.pred(output='not json')])['counts']['schema_error'], 1)

    def test_null_abstains(self):
        r = evaluate(self.cases, [self.pred(output='{"category":null}')])
        self.assertEqual(r['counts']['abstained'], 1)
        self.assertEqual(r['accuracy'], 0)
        self.assertEqual(r['coverage'], 0)

    def test_duplicate_prediction(self):
        with self.assertRaises(ValueError):
            evaluate(self.cases, [self.pred(), self.pred()])

    def test_unknown_prediction(self):
        with self.assertRaises(ValueError):
            evaluate(self.cases, [self.pred('x')])

    def test_duplicate_cases(self):
        with self.assertRaises(ValueError):
            evaluate(self.cases + self.cases, [])

    def test_bad_schemas(self):
        for output in ['[]', '{}', 'null', '{"category":"other"}', '{"category":true}', '{"category":["billing"]}', '{"category":"billing","extra":1}', '{"category":"billing","category":"bug"}']:
            with self.subTest(output=output):
                self.assertEqual(evaluate(self.cases, [self.pred(output=output)])['counts']['schema_error'], 1)

    def test_empty_cases(self):
        with self.assertRaises(ValueError):
            evaluate([], [])

    def test_counts_reconcile(self):
        r = evaluate(self.cases, [self.pred()])
        self.assertEqual(sum(r['counts'].values()), r['total'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
