"""CPU-only checks for sample identity, metric direction, and frozen scoring code."""
import copy
import contextlib
import io
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import reproduce_protein as protein


class ProteinReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((protein.ROOT / 'manifest.json').read_text())
        cls.inputs = protein.load_inputs(cls.manifest)
        cls.predictions = protein.read_csv(protein.ROOT / 'results/predictions.csv')

    def test_full_release_alignment_and_signed_metrics(self):
        metrics, summary = protein.evaluate(self.manifest, self.inputs,
                                            self.predictions, list(self.inputs))
        self.assertEqual(summary['datasets'], 20)
        self.assertEqual(summary['n'], 13701)
        self.assertLess(summary['maximum_absolute_difference'], 1e-12)
        self.assertAlmostEqual(summary['mean_signed'], 0.4373987710252544)
        self.assertAlmostEqual(summary['mean_absolute'], 0.4579141415697003)
        self.assertTrue(any(r['spearman'] < 0 for r in metrics))
        cohort = [d for d in self.manifest['datasets'] if d['group'] == 'DomainOne']
        self.assertEqual(sum(d['n'] for d in cohort), 1284)

    def test_missing_duplicate_and_nonfinite_predictions_rejected(self):
        for invalid in (self.predictions[:-1], self.predictions + self.predictions[:1],
                        [dict(self.predictions[0], model_score='nan')] + self.predictions[1:]):
            with self.subTest(length=len(invalid)), self.assertRaises(ValueError):
                protein.evaluate(self.manifest, self.inputs, invalid, list(self.inputs))

    def test_scoring_source_is_bound_to_verified_function(self):
        source = protein.scoring_source(self.manifest)
        self.assertEqual(hashlib.sha256(source.encode()).hexdigest(),
                         self.manifest['scoring_worker']['adapted_function_sha256'])
        invalid = copy.deepcopy(self.manifest)
        invalid['scoring_worker']['adapted_function_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            protein.scoring_source(invalid)

    def test_cli_reports_reference_mismatch_as_exit_two(self):
        with patch.object(sys, 'argv', ['reproduce_protein.py', 'verify']), \
             patch.object(protein, 'evaluate', return_value=([], {'maximum_absolute_difference': 0.1})), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(protein.main(), 2)
        report = json.loads(output.getvalue())
        self.assertEqual(report['comparison_status'], 'DIFFERENCE')

    def test_spearman_ties_and_direction(self):
        self.assertAlmostEqual(protein.spearman([1, 2, 2, 4], [4, 3, 3, 1]), -1)
        with self.assertRaises(ValueError):
            protein.spearman([1, 1, 1], [1, 2, 3])


if __name__ == '__main__':
    unittest.main()
