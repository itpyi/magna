"""Analytic no-fault contributions in aggregate CPU runs."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import math
import unittest

from magna import ControllerRegistry, compare_samplers, compile_circuit, parse_circuit, run


ON = {'integrate_fault_free': True}


class FaultFreeTests(unittest.TestCase):
    def test_original_denominator_likelihood_and_covariance(self):
        # Only the single fault produces an error. Both residual columns
        # equal its indicator times the importance weight.
        for mode in ('scan', 'skip'):
            circuit = parse_circuit('X_ERROR(1/8) 0')
            args = dict(shots=4099, seed=81, ideal_state=parse_circuit('I 0'),
                        sampling={'method': 'importance', 'proposal_scale': '2'})
            ordinary = run(circuit, options={'noise_sampler': mode}, **args)
            plan = compile_circuit(circuit, options=dict(ON, noise_sampler=mode),
                                   ideal_state=args['ideal_state'], sampling=args['sampling'])
            n = args['shots']
            j = ordinary['estimates']['error']
            a = .875 + j
            se = math.sqrt(j * (.5 - j) / (n - 1))
            for cutoff in (0, 1024, n):
                result = run(plan, shots=n, seed=81, weight_diagnostics_shots=cutoff)
                self.assertEqual(result['completed'], n)
                for key, estimate, error in [('acceptance', a, se), ('error', j, se),
                                              ('conditional_error', j / a, .875 * se / a**2)]:
                    self.assertAlmostEqual(result['estimates'][key], estimate, places=12)
                    self.assertAlmostEqual(result['standard_errors'][key], error, places=12)
                if cutoff == 1024:
                    for key in ('weights', 'efficiency'):
                        self.assertEqual(result[key], ordinary[key])
                if not cutoff:
                    self.assertLess(result['resources']['queries'], ordinary['resources']['queries'])

    def test_small_conditional_standard_error(self):
        fault = 'X_ERROR(1099511627775/1099511627776) 0'
        selected = fault + '\nX_ERROR(1/2) 1\nM 1\nDETECTOR rec[-1]\nPOSTSELECT det[0]'
        for text, sampling in ((fault, {'method': 'importance', 'proposal_scale': '1/2'}),
                               (selected, None)):
            with self.subTest(sampling=sampling):
                result = run(parse_circuit(text), task={'outputs': [0]}, ideal_state=parse_circuit('I 0'),
                             sampling=sampling, shots=2, seed=0, weight_diagnostics_shots=0,
                             options=dict(ON, noise_sampler='scan'))
                # The paired rows are (w, w) and (0, 0). The exact term
                # adds w * d / 2 to acceptance alone in both examples.
                d = 2**-40
                expected = d / (1 + d)**2
                sci = result['standard_errors_scientific']['conditional_error']
                for se in (result['standard_errors']['conditional_error'],
                           math.ldexp(sci['mantissa'], sci['exponent2'])):
                    self.assertGreater(se, 0)
                    self.assertTrue(math.isclose(se, expected, rel_tol=1e-10), se)

    @staticmethod
    def scalar_echo():
        registry = ControllerRegistry()
        registry.register('echo', lambda bits, config: bits, version='1')
        circuit = parse_circuit('H 0\nT 0\nMX 0\nDETECTOR rec[-1]\n'
                                'CONTROL[echo] det[0] -> ctrl[0]\nCX ctrl[0] 1',
                                controllers=registry)
        return dict(circuit=circuit, task={'outputs': [1]}, ideal_state=parse_circuit('I 0'))

    def test_scalar_history_query_budget(self):
        args = dict(self.scalar_echo(), shots=8, seed=44, weight_diagnostics_shots=0)
        for sampler in ('affine_support', 'exact_marginal'):
            with self.subTest(sampler=sampler):
                options = dict(ON, history_sampler=sampler)
                reference = run(**args, options=options)
                limit = reference['resources']['queries']
                exact = run(**args, options=dict(options, max_queries=limit))
                self.assertEqual(exact['status'], 'complete', exact['failures'])
                self.assertEqual(exact['completed'], args['shots'])
                self.assertEqual(exact['estimates'], reference['estimates'])
                self.assertEqual(exact['resources']['queries'], limit)
                short = run(**args, options=dict(options, max_queries=limit - 1))
                self.assertEqual(short['status'], 'failed')
                self.assertEqual(short['resources']['queries'], limit - 1)
                self.assertEqual(short['completed'], 0 if sampler == 'affine_support' else args['shots'] - 1)

    def test_integrated_pilot_preserves_diagnostics_without_recommending(self):
        pilot = compare_samplers(**self.scalar_echo(), options=ON, pilot_shots=1024)
        for result in pilot['pilots'].values():
            self.assertEqual(result['standard_errors']['conditional_error'], 0)
        self.assertGreater(pilot['pilots']['affine_support']['efficiency']['kappa'], 0)
        self.assertEqual(pilot['status'], 'inconclusive')
        self.assertEqual(pilot['reason'], 'integrate_fault_free')
        self.assertIsNone(pilot['gamma'])
        self.assertIsNone(pilot['recommended_sampler'])

    def test_exact_term_smaller_than_mean_precision(self):
        # The restored ratio rounds to one, but the correction still
        # determines the entire paired standard error.
        for power in (60, 1150):
            with self.subTest(power=power):
                d = 1 << power
                result = run(parse_circuit(f'X_ERROR({d-1}/{d}) 0'), ideal_state=parse_circuit('I 0'),
                             sampling={'method': 'importance', 'proposal_scale': '1/2'},
                             shots=2, seed=0, weight_diagnostics_shots=0, options=dict(ON, noise_sampler='scan'))
                sci = result['standard_errors_scientific']['conditional_error']
                self.assertAlmostEqual(math.ldexp(sci['mantissa'], sci['exponent2'] + power), 1)

    def test_replay_stops_before_callback_if_another_marginal_is_required(self):
        calls = []
        registry = ControllerRegistry()
        registry.register('echo', lambda bits, config: calls.append(bits) or bits, version='1')
        circuit = parse_circuit('H 0 1\nT 0 1\nMX 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n'
                                'CONTROL[echo] det[0] -> ctrl[0]\nCX ctrl[0] 2\n'
                                'CONTROL[echo] det[1] -> ctrl[1]\nCX ctrl[1] 2', controllers=registry)
        args = dict(task={'outputs': [2]}, ideal_state=parse_circuit('I 0'), shots=1, weight_diagnostics_shots=0)
        options = dict(ON, history_sampler='exact_marginal')
        reference = run(circuit, **args, options=options)
        setup_calls = len(calls) - 2
        calls.clear()
        limit = reference['resources']['queries'] - 1
        short = run(circuit, **args, options=dict(options, max_queries=limit))
        self.assertEqual(short['status'], 'failed')
        self.assertEqual(len(calls), setup_calls)

    def test_progress_explains_preintegration_kappa(self):
        with redirect_stderr(StringIO()) as progress:
            run(**self.scalar_echo(), options=ON, shots=16, progress_every=16)
        self.assertIn('before fault-free integration', progress.getvalue())
        self.assertNotIn('consider --history-sampler', progress.getvalue())

    def test_invisible_and_cancelling_events_are_not_empty(self):
        # Even if the accepted mass is always one, the residual has variance.
        for text in ('Z_ERROR(1/2) 0', 'X_ERROR(1/2) 0\nX_ERROR(1/2) 0'):
            circuit = parse_circuit(text)
            p0 = .5 ** len(text.splitlines())
            r = run(circuit, shots=2048, options=ON, ideal_state=parse_circuit('I 0'),
                    weight_diagnostics_shots=0)
            fraction = r['estimates']['acceptance'] - p0
            self.assertAlmostEqual(fraction, 1 - p0, delta=.04)
            self.assertAlmostEqual(r['standard_errors']['acceptance'],
                                   math.sqrt(fraction * (1 - fraction) / 2047))
            self.assertGreater(r['standard_errors']['acceptance'], 0)

    def test_fractional_acceptance_and_nonunit_target(self):
        circuit = parse_circuit('X 0\nH 1\nM 1\nDETECTOR rec[-1]\nPOSTSELECT det[0]')
        target = dict(circuit=parse_circuit('I 0\nH 1'), outputs=[0], postselection={1: 0})
        for ideal in (target, None):
            r = run(circuit, task={'outputs': [0]}, ideal_state=ideal, shots=16, options=ON,
                    weight_diagnostics_shots=0)
            self.assertEqual(r['estimates']['acceptance'], .5)
            self.assertEqual(r['estimates']['error'], .5 if ideal else None)
            self.assertEqual(r['estimates']['conditional_error'], 1 if ideal else None)
            self.assertEqual(r['standard_errors']['conditional_error'], 0 if ideal else None)
            self.assertLessEqual(r['resources']['queries'], 2)

    def test_decoder_history_sum_and_diagnostic_prefix(self):
        for batch in (False, True):
            registry = ControllerRegistry()
            if batch:
                registry.register('echo', batch=lambda rows: rows.copy(), version='1')
            else:
                registry.register('echo', lambda bits, config: bits, version='1')
            for noise in ('', 'X_ERROR(1/7) 1\n'):
                circuit = parse_circuit(noise + 'H 0\nT 0\nMX 0\nDETECTOR rec[-1]\n'
                                        'CONTROL[echo] det[0] -> ctrl[0]\nCX ctrl[0] 1',
                                        controllers=registry)
                task = dict(task={'outputs': [1]}, ideal_state=parse_circuit('I 0'))
                for sampler in ('affine_support', 'exact_marginal'):
                    for mode in ('skip', 'scan'):
                        options = dict(ON, noise_sampler=mode, history_sampler=sampler)
                        plan = compile_circuit(circuit, options=options, **task)
                        reference = run(plan, shots=129, seed=44, weight_diagnostics_shots=0)
                        self.assertEqual(reference['status'], 'complete', reference['failures'])
                        if not noise:
                            self.assertAlmostEqual(reference['estimates']['error'], (2 - math.sqrt(2)) / 4)
                            self.assertEqual(reference['standard_errors']['error'], 0)
                        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                            checked = run(plan, shots=129, seed=44, weight_diagnostics_shots=71, progress_every=13)
                        for key in ('estimates', 'standard_errors'):
                            self.assertEqual(reference[key], checked[key])
                        ordinary = run(circuit, options=dict(options, integrate_fault_free=False),
                                       shots=129, seed=44, weight_diagnostics_shots=71, **task)
                        for key in ('weights', 'efficiency'):
                            self.assertEqual(ordinary[key], checked[key])

    def test_bounded_fallback(self):
        def unchanged(circuit, **kwargs):
            plain = run(circuit, seed=9, shots=41, weight_diagnostics_shots=0, **kwargs)
            enabled = run(circuit, seed=9, shots=41, options=ON, weight_diagnostics_shots=0, **kwargs)
            self.assertEqual(enabled['status'], 'complete', enabled['failures'])
            for key in ('estimates', 'standard_errors', 'sampled_records'):
                self.assertEqual(enabled[key], plain[key])
        target = parse_circuit('I 0')
        unchanged(parse_circuit('X_ERROR(1) 0'), ideal_state=target)
        unchanged(parse_circuit('H 1\nM 1\nX_ERROR(1/5) rec[-1] 0'), task={'outputs': [0]}, ideal_state=target)
        unchanged(parse_circuit('X_ERROR(1/8) 0\nM 0'), task={'sample_records': [0]})
        unchanged(parse_circuit('X_ERROR(1/8) 0'), task={'outputs': [0], 'observables': [[0, 1]]})
        reg = ControllerRegistry()
        reg.register('first', lambda bits, config: bits[:1], version='1')
        lines = ['H 0 1 2 3 4 5 6', 'M 0 1 2 3 4 5 6']
        lines.extend(f'DETECTOR rec[-{k}]' for k in range(1, 8))
        lines.extend(['CONTROL[first] ' + ' '.join(f'det[{k}]' for k in range(7)) + ' -> ctrl[0]',
                      'CX ctrl[0] 7'])
        unchanged(parse_circuit('\n'.join(lines), controllers=reg), task={'outputs': [7]}, ideal_state=target)

    def test_query_budget_restores_only_completed_prefix(self):
        circuit = parse_circuit('X_ERROR(1/4) 0')
        for limit in (1, 2):
            result = run(circuit, shots=20, seed=1, ideal_state=parse_circuit('I 0'),
                         options=dict(ON, max_queries=limit), weight_diagnostics_shots=0)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['resources']['queries'], limit)
            self.assertEqual(result['completed'], 0 if limit == 1 else 2)
            if limit == 2:
                self.assertEqual(result['partial_statistics']['estimates']['acceptance'], .75)
                self.assertEqual(result['partial_statistics']['standard_errors']['acceptance'], 0)

    def test_option_validation(self):
        for value in (1, 0, 'true', None):
            with self.assertRaisesRegex(ValueError, 'integrate_fault_free'):
                compile_circuit(parse_circuit('I 0'), options={'integrate_fault_free': value})

    def test_readout_and_exclusive_channels_use_physical_zero_mass(self):
        # Each physical event sets a distinct detector. In this circuit
        # postselection leaves only the analytic term, for either proposal.
        circuit = parse_circuit(
            'PAULI_CHANNEL_1(1/8,1/16,0) 0\nCORRELATED_ERROR(1/10) X1\n'
            'ELSE_CORRELATED_ERROR(2/9) Y1\nM 0 1\nM(1/5) 2\n'
            'DETECTOR rec[-1]\nDETECTOR rec[-2]\nDETECTOR rec[-3]\nPOSTSELECT det[0] det[1] det[2]')
        for sampling in (None, {'method': 'importance', 'proposal_scale': '2'}):
            r = run(circuit, shots=257, seed=1, options=ON, sampling=sampling)
            self.assertEqual(r['status'], 'complete', r['failures'])
            self.assertAlmostEqual(r['estimates']['acceptance'], 13/16 * 7/10 * 4/5)
            self.assertEqual(r['standard_errors']['acceptance'], 0)
            self.assertIsNone(r['estimates']['conditional_error'])

    def test_scientific_zero_term_survives_underflow(self):
        d = 1 << 1150
        circuit = parse_circuit(f'X_ERROR({d-1}/{d}) 0\nM 0\nDETECTOR rec[-1]\nPOSTSELECT det[0]\nX 1')
        r = run(circuit, task={'outputs': [1]}, ideal_state=parse_circuit('I 0'),
                shots=10, options=ON, weight_diagnostics_shots=0)
        for key in ('acceptance', 'error'):
            self.assertIsNone(r['estimates'][key])
            self.assertEqual(r['estimates_scientific'][key], {'mantissa': .5, 'exponent2': -1149})
        self.assertEqual(r['estimates']['conditional_error'], 1)
        self.assertEqual(r['standard_errors']['conditional_error'], 0)

    def test_decoder_failure_during_setup_is_not_a_fallback(self):
        calls = []
        def fail(bits, config):
            calls.append(bits)
            raise RuntimeError('decoder failed during setup')
        reg = ControllerRegistry()
        reg.register('fail', fail, version='1')
        circuit = parse_circuit('M 0\nDETECTOR rec[-1]\nCONTROL[fail] det[0] -> ctrl[0]\nCX ctrl[0] 1',
                                controllers=reg)
        r = run(circuit, shots=100, options=ON, task={'outputs': [1]}, ideal_state=parse_circuit('I 0'))
        self.assertEqual(r['status'], 'failed')
        self.assertIn('decoder failed during setup', r['failures'][0]['message'])
        self.assertEqual(r['completed'], 0)
        self.assertEqual(len(calls), 1)
