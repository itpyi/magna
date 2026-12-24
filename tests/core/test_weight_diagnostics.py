"""A diagnostic prefix shares the estimator's draws, including zeros and failures."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from magna import ControllerRegistry, compare_samplers, compile_circuit, parse_circuit, run
from magna.file_api import main


class WeightDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.trace = []
        self.registry = ControllerRegistry()

        def parity(bits, config):
            self.trace.append(tuple(bits))
            return (sum(bits) % 2,)
        self.registry.register('parity', parity, version='1')

    def plan(self, text, records=(), importance=True, target=True, sampler='affine_support'):
        circuit = parse_circuit('I 3\n'+text, controllers=self.registry)
        ideal = dict(circuit=parse_circuit('I 0\nH 1'), outputs=[0], postselection={1: 0})
        return compile_circuit(circuit, task={'outputs': [3], 'observables': [[0, 1], [1, 0]],
                                              'sample_records': list(records)},
                               ideal_state=ideal if target else None, options={'history_sampler': sampler},
                               sampling={'method': 'importance', 'proposal_scale': '3'} if importance else None)

    def compare(self, plan, shots=83):
        def draw(n, **kwargs):
            self.trace.clear()
            result = run(plan, shots=n, seed=7, **kwargs)
            self.assertEqual(result['status'], 'complete', result['failures'])
            return result, self.trace.copy()
        full, trace = draw(shots, weight_diagnostics_shots=shots)
        for count in (0, 13, shots+1):
            result, seen = draw(shots, weight_diagnostics_shots=count)
            self.assertEqual(seen, trace)
            for key in ('completed', 'estimates', 'standard_errors', 'estimates_scientific',
                        'standard_errors_scientific', 'sampled_records', 'numerics'):
                self.assertEqual(result[key], full[key], key)
            for key in ('weights', 'efficiency'):
                self.assertEqual(result[key]['completed'], min(count, shots))
            if count:
                prefix, _ = draw(min(count, shots), weight_diagnostics_shots=shots)
                for key in ('weights', 'efficiency'):
                    self.assertEqual(result[key], prefix[key])
            else:
                self.assertEqual(result['efficiency']['status'], 'disabled')
                for key in ('ess', 'mean', 'mean_scientific'):
                    self.assertIsNone(result['weights'][key])
                for key in ('ess', 'ess_scientific', 'kappa', 'mean_weight', 'zero_weights', 'rho'):
                    self.assertIsNone(result['efficiency'][key])
        return full

    def test_exact_weights_records_and_guarded_feedback(self):
        for sampler in ('affine_support', 'exact_marginal'):
            for gate in ('CX ctrl[0] 1', 'X_ERROR(1/4) ctrl[0] 1'):
                text = ('H 0\nT 0\nMX(1/8) 0\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\n'
                        +gate+'\nM 1\nDETECTOR rec[-1]\nPOSTSELECT !det[1]\n'
                        'CONTROL[parity] det[1] -> ctrl[1]\nCX ctrl[1] 3\nX_ERROR(1/11) 3\nX_ERROR(1/11) 3')
                self.compare(self.plan(text, records=(0, 1), sampler=sampler))

    def test_zero_contributions_count_and_nonzero_draws_keep_their_likelihood(self):
        text = 'M(1/9) 0\nDETECTOR rec[-1]\nPOSTSELECT !det[0]\nCONTROL[parity] det[0] -> ctrl[0]\nCX ctrl[0] 3'
        # A requested record forces all callbacks and exposes every proposed readout flip.
        reference = run(self.plan(text, records=(0,)), shots=257, seed=42, weight_diagnostics_shots=17)
        self.assertEqual(len(self.trace), 257)
        accepted = [bits for bits in self.trace if bits[0]]
        self.assertTrue(0 < len(accepted) < 257)
        self.trace.clear()
        result = run(self.plan(text), shots=257, seed=42, weight_diagnostics_shots=17)
        self.assertEqual(self.trace, accepted)
        self.assertEqual(result['completed'], 257)
        for key in ('weights', 'efficiency', 'estimates', 'standard_errors'):
            self.assertEqual(result[key], reference[key])
        # Each accepted readout flip has likelihood (1/9)/(3/9).
        self.assertAlmostEqual(result['estimates']['acceptance'], len(accepted)/(3*257))
        self.assertEqual(result['estimates']['conditional_error'], 1)
        for text in ('M(1/9) 0', 'H 0\nM(1/9) 0', 'M(1) 0'):
            for target in (False, True):
                self.compare(self.plan('Y_ERROR(1/7) 3\n'+text+'\nDETECTOR rec[-1]\nPOSTSELECT det[0]', target=target))

    def test_default_and_non_aligned_cutoff(self):
        p = self.plan('H 0\nT 0\nMX 0', records=(0,), importance=False)
        full = run(p, shots=4111, weight_diagnostics_shots=4111)
        for kwargs, n in (({}, 1024), ({'weight_diagnostics_shots': 4099}, 4099)):
            r = run(p, shots=4111, **kwargs)
            prefix = run(p, shots=n, weight_diagnostics_shots=n)
            for key in ('weights', 'efficiency'):
                self.assertEqual(r[key], prefix[key])
            self.assertEqual(r['sampled_records'], full['sampled_records'])
            self.assertEqual(r['estimates'], full['estimates'])
            self.assertEqual(r['standard_errors'], full['standard_errors'])
            self.assertEqual(full['resources']['queries']-r['resources']['queries'], 4111-n)
        for n in (-1, 1.5, True, None):
            with self.assertRaisesRegex(ValueError, 'weight_diagnostics_shots'):
                run(p, weight_diagnostics_shots=n)

    def test_zero_history_mass_and_recovery(self):
        text = ('H 0 1 2 4\nCCZ 0 1 2\nCCZ 0 1 4\nCCZ 0 2 4\nH 0 1 2 4\nM 0 1 2 4')
        r = self.compare(self.plan(text, records=(0, 1, 2, 3), importance=False))
        self.assertGreater(r['efficiency']['zero_weights'], 0)
        physical = parse_circuit('H 0\nM(1/10) 0\nDETECTOR rec[-1]\nPOSTSELECT det[0]\n'
                                 'CONTROL[parity] det[0] -> ctrl[0]\nCX ctrl[0] 1', controllers=self.registry)
        recovery = parse_circuit('M 0\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\nCX ctrl[0] 0',
                                 controllers=self.registry)
        self.compare(compile_circuit(physical, recovery=recovery, ideal_state=parse_circuit('I 0'),
                                     task={'outputs': [1]}, sampling={'method': 'importance', 'proposal_scale': '3'}))

    def test_query_limit_counts_real_work(self):
        # Each affine draw uses one acceptance query plus one unselected
        # mass query only while collecting diagnostics.
        p = compile_circuit(parse_circuit('H 0\nT 0\nMX 0'), task={'sample_records': [0]},
                            options={'max_queries': 10})
        for checks, completed in ((0, 10), (3, 7), (20, 5)):
            r = run(p, shots=20, seed=17, weight_diagnostics_shots=checks)
            self.assertEqual(r['completed'], completed)
            self.assertEqual(r['failures'][0]['shot'], completed)
            self.assertEqual(r['resources']['queries'], 10)
            self.assertEqual(r['weights']['completed'], min(checks, completed))

    def test_failure_before_and_after_cutoff(self):
        def fail(bits, config):
            self.trace.append(bits)
            if len(self.trace) == 13:
                raise RuntimeError('test decoder error')
            return bits
        self.registry.register('fail', fail, version='1')
        p = self.plan('H 0\nM(1/8) 0\nDETECTOR rec[-1]\nCONTROL[fail] det[0] -> ctrl[0]\nCX ctrl[0] 3')
        expected = run(p, shots=12, seed=34)
        for count in (0, 7, 13):
            self.trace.clear()
            r = run(p, shots=100, seed=34, weight_diagnostics_shots=count)
            self.assertEqual((r['status'], r['completed'], r['failures'][0]['shot']), ('failed', 12, 12))
            for key in ('weights', 'efficiency'):
                self.assertEqual(r[key]['completed'], min(12, count))
            for key in ('estimates', 'standard_errors'):
                self.assertEqual(r['partial_statistics'][key], expected[key])

    def test_cli_reports_once_at_cutoff_without_shifting_progress(self):
        with tempfile.TemporaryDirectory() as folder:
            circuit = Path(folder)/'physical.magna'
            circuit.write_text('X_ERROR(1/8) 0\n')
            def cli(*args):
                out, err = StringIO(), StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = main(['run', str(circuit), '--shots', '11', '--json', *args])
                self.assertEqual(code, 0, out.getvalue())
                return json.loads(out.getvalue()), err.getvalue()
            full, err = cli()
            self.assertIn('Weight diagnostics completed (11 of 11 shots)', err)
            self.assertIn('N/A (no_error_metric)', err)
            result, err = cli('--progress-every', '4', '--weight-diagnostics-shots', '6')
            self.assertEqual(result['estimates'], full['estimates'])
            self.assertEqual(result['weights']['completed'], 6)
            self.assertEqual(err.count('Weight diagnostics completed'), 1)
            self.assertLess(err.index('[4/11]'), err.index('Weight diagnostics completed'))
            self.assertLess(err.index('Weight diagnostics completed'), err.index('[8/11]'))
            self.assertIn('[11/11]', err)
            self.assertNotIn('kappa=', err[err.index('[8/11]'):])
            result, err = cli('--progress-every', '4', '--weight-diagnostics-shots', '0')
            self.assertTrue(err.startswith('Weight diagnostics disabled (0 shots)'))
            self.assertEqual(result['efficiency']['status'], 'disabled')

    def test_pilots_cover_all_shots(self):
        r = compare_samplers(parse_circuit('X_ERROR(1/5) 0'), ideal_state=parse_circuit('I 0'), pilot_shots=1050)
        for pilot in r['pilots'].values():
            self.assertEqual(pilot['efficiency']['completed'], 1050)
