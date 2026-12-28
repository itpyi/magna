"""Early rejection without changing the compiled networks or history proposal."""
from itertools import product
from math import sqrt
from random import Random
import unittest

from magna import ControllerRegistry, ResourceLimit, compile_circuit, enumerate_errors, parse_circuit, run


class SelectionSupportTests(unittest.TestCase):
    def setUp(self):
        self.seen = []
        self.registry = ControllerRegistry()
        def parity(bits, config):
            self.seen.append(bits)
            return (sum(bits) % 2,)
        self.registry.register('parity', parity, version='1')

    def compile(self, text, records=(), sampler='affine_support'):
        return compile_circuit(parse_circuit('I 3\n'+text, controllers=self.registry),
                               task={'outputs': [3], 'sample_records': list(records)},
                               ideal_state=parse_circuit('I 0'), options={'history_sampler': sampler})

    def purposes(self, plan):
        return {row['purpose'] for group in plan.inspect()['compilation']['query_families'].values()
                for row in group}

    def test_postselection_keeps_sampling_network_and_capped_acceptance(self):
        # Opening even the history label here can increase the term count.
        text = ('H 0 1\nT 0\nH 0\nT 0 1\nCX 0 1\nT_DAG 1\nCX 0 1\nM 0\nMX 1\n'
                'DETECTOR rec[-2]\nDETECTOR rec[-1]\nPOSTSELECT det[1]\n'
                'CONTROL[parity] det[0] -> ctrl[0]\nCX ctrl[0] 3')
        plan = self.compile(text)
        resources = {row['purpose']: (row['retained_labels'], row['reference_outcomes'],
                                      row['reference_phase_coordinates'], row['reference_terms'])
                     for group in plan.inspect()['compilation']['query_families'].values() for row in group}
        self.assertEqual(resources, {'acceptance': (0, (0, 0), 2, 2),
                                     'sampling_capped': (0, (), 2, 2),
                                     'fidelity': (0, (0, 0, 0), 2, 2)})

    def test_selection_flags_stay_fixed_during_elimination(self):
        # With open flags the acceptance network would have 16 terms,
        # hidden by the same maximum over all networks.
        gates = ''.join(f'T {j} {j+4}\nCX {j} {j+4}\nT_DAG {j+4}\nCX {j} {j+4}\n' for j in range(4))
        flags = ''.join(f'DETECTOR rec[-{j}]\n' for j in range(8, 0, -1))
        circuit = parse_circuit('H 0 1 2 3 4 5 6 7\n'+gates+'M 0 1 2 3\nMX 4 5 6 7\n'+flags+
                                'POSTSELECT det[0] det[1] det[2] det[3]\n'
                                'CONTROL[parity] det[4] det[5] det[6] det[7] -> ctrl[0]\nCX ctrl[0] 8',
                                controllers=self.registry)
        plan = compile_circuit(circuit, task={'outputs': [8]}, ideal_state=parse_circuit('I 0'),
                               options={'max_quotient_rank': 12, 'max_terms': 4096})
        sizes = {row['purpose']: (row['reference_phase_coordinates'], row['reference_terms'])
                 for group in plan.inspect()['compilation']['query_families'].values() for row in group}
        self.assertEqual(sizes, {'acceptance': (0, 1), 'sampling_capped': (12, 16), 'fidelity': (0, 1)})

    def test_phase_zero_needs_scoring_and_individual_draws_keep_calls(self):
        # The event equations alone cannot see the cancellation on qubit 0.
        for measurement, calls in [('H 0\nT 0\nT_DAG 0\nMX 0', 8), ('M 0', 0)]:
            plan = self.compile(measurement+'\nDETECTOR rec[-1]\nPOSTSELECT !det[0]\n'
                                'CONTROL[parity] det[0] -> ctrl[0]\nCX ctrl[0] 3')
            self.seen.clear()
            result = run(plan, shots=8, seed=4)
            self.assertEqual(result['completed'], 8)
            self.assertEqual(result['estimates']['acceptance'], 0)
            self.assertEqual(result['estimates']['error'], 0)
            self.assertEqual(self.seen, [(0,)]*calls)
            self.assertEqual(result['weights']['mean'], 1)
            draw = plan.sample(Random(0))
            self.assertEqual(draw['decoder_calls'], 1)
            self.assertEqual(len(self.seen), calls+1)
            self.assertEqual(draw['weight_scientific'], (.5, 1))

    def test_no_history_cancelling_faults_and_dependent_selection(self):
        # Unknown m0 makes either flag individually possible. The flags
        # require the same m0 precisely when the three flips cancel.
        for first, second, report in product(range(2), repeat=3):
            text = (f'H 0\nM 0\nX_ERROR({first}) 1\nX_ERROR({second}) 1\nM({report}) 1\n'
                    'DETECTOR rec[-2]\nDETECTOR rec[-2] rec[-1]\nPOSTSELECT det[0] det[1]')
            plan = self.compile(text)
            result = run(plan, shots=7, seed=23)
            passes = 1 ^ first ^ second ^ report
            self.assertEqual(result['completed'], 7)
            self.assertEqual(result['weights']['mean'], 1)
            self.assertEqual(result['estimates']['acceptance'], passes/2)
            self.assertEqual(result['resources']['queries'], 14*passes)
            self.assertEqual(plan.sample(Random(23))['acceptance'], passes/2)

    def test_no_history_phase_cancellation_still_requires_evaluation(self):
        plan = self.compile('H 0\nT 0\nT_DAG 0\nMX 0\nDETECTOR rec[-1]\nPOSTSELECT !det[0]')
        result = run(plan, shots=4, seed=9)
        self.assertEqual(result['resources']['queries'], 4)
        self.assertEqual(result['estimates']['acceptance'], 0)
        self.assertEqual(result['estimates']['error'], 0)

    def test_last_query_allows_later_zero_query_draws(self):
        circuit = parse_circuit('X_ERROR(1/2) 0\nM 0\nDETECTOR rec[-1]\nPOSTSELECT det[0]')
        # The first five draws accept, reject three times, then accept again.
        for shots in (4, 5):
            result = run(circuit, task={'outputs': []}, shots=shots, seed=11, options={'max_queries': 1})
            self.assertEqual(result['completed'], 4)
            self.assertEqual(result['resources']['queries'], 1)
            self.assertEqual(result['status'], 'complete' if shots == 4 else 'failed')
            stats = result if shots == 4 else result['partial_statistics']
            self.assertEqual(stats['estimates']['acceptance'], .25)

    def test_unrelated_feedback_cannot_delay_a_known_check(self):
        def first(bits, config):
            self.seen.append(('A', bits[0]))
            if bits[0]:
                raise ValueError('unexpected A(1)')
            return bits
        def second(bits, config):
            self.seen.append(('B', bits[0]))
            return bits
        self.registry.register('first', first, version='1')
        self.registry.register('second', second, version='1')
        text = ('M 3\nDETECTOR rec[-1]\nPOSTSELECT det[0]\nH 0 1\nT 0\nMX 0\n'
                'DETECTOR rec[-1]\nCONTROL[first] det[1] -> ctrl[0]\nCX ctrl[0] 1\n'
                'T 1\nMX 1\nDETECTOR rec[-1]\nCONTROL[second] det[2] -> ctrl[1]\nCX ctrl[1] 2')
        for prefix in ('', 'X 3\n'):
            with self.subTest(prefix=prefix):
                self.seen.clear()
                plan = compile_circuit(parse_circuit(prefix+text, controllers=self.registry),
                                       task={'outputs': [2]}, options={'max_queries': 1})
                self.assertEqual(self.seen, [])
                result = run(plan, shots=2, seed=4, weight_diagnostics_shots=0)
                self.assertEqual(self.seen, [] if prefix else [('A', 0), ('B', 0)])
                self.assertEqual(result['completed'], 2 if prefix else 1)
                self.assertEqual(result['resources']['queries'], 0 if prefix else 1)
                if prefix:
                    self.assertEqual(result['status'], 'complete')
                    self.assertEqual(result['estimates']['acceptance'], 0)
                    self.assertEqual(plan._execution.state()['support_updates'], 0)
                else:
                    self.assertEqual(result['failures'][0]['type'], 'ResourceLimit')

    def test_compilation_prepares_checks_and_symbols_once(self):
        plan = self.compile('M(1/3) 0\nDETECTOR rec[-1]\nPOSTSELECT det[0]\nH 1\nT 1\nMX 1\n'
                            'DETECTOR rec[-1]\nCONTROL[parity] det[1] -> ctrl[0]\nCX ctrl[0] 3')
        self.assertEqual(self.seen, [])
        self.assertEqual(plan.queries, 0)
        before = plan._execution.state(True)
        report = plan.inspect()['compilation']
        for key in ('proposal_arithmetic_payload_bytes', 'network_arithmetic_payload_bytes'):
            self.assertEqual(report['resource_summary'][key], before[key])
        for _ in range(2):
            result = run(plan, shots=33, seed=4)
            self.assertEqual(result['resources']['compilation'], report)
            self.assertEqual(result['completed'], 33)
            self.assertEqual(result['timings']['compile_seconds'], 0)
            after = plan._execution.state(True)
            for key in ('compilations', 'reference_network_preparations', 'compile_seconds',
                        'proposal_arithmetic_payload_bytes', 'network_arithmetic_payload_bytes'):
                self.assertEqual(after[key], before[key], key)

    def test_exhausted_budget_stops_before_sector_and_decoder(self):
        def fail_on_one(bits, config):
            self.seen.append(bits)
            if bits[0]:
                raise ValueError('unexpected callback')
            return bits
        self.registry.register('fail_on_one', fail_on_one, version='1')
        for decoder, task, sampler, budget, seed in (
                ('fail_on_one', {'outputs': []}, 'affine_support', 2, 11),
                ('parity', {'outputs': [1]}, 'exact_marginal', 1, 9),
                ('parity', {'outputs': [1], 'sample_records': [0]}, 'exact_marginal', 1, 9)):
            circuit = parse_circuit(f'H 0\nM 0\nDETECTOR rec[-1]\nCONTROL[{decoder}] det[0] -> ctrl[0]\n'
                                    'CX ctrl[0] 1', controllers=self.registry)
            options = {'history_sampler': sampler, 'max_queries': budget}
            with self.subTest(api='run', sampler=sampler, task=task):
                self.seen.clear()
                result = run(circuit, task=task, options=options, shots=2, seed=seed)
                self.assertEqual(result['completed'], 1)
                self.assertEqual(result['resources']['queries'], budget)
                self.assertEqual(result['failures'][0]['type'], 'ResourceLimit')
                self.assertEqual(self.seen, [(0,)])
            with self.subTest(api='sample', sampler=sampler, task=task):
                self.seen.clear()
                plan = compile_circuit(circuit, task=task, options=options)
                rng = Random(seed)
                plan.sample(rng)
                state = rng.getstate()
                with self.assertRaisesRegex(ResourceLimit, 'max_queries'):
                    plan.sample(rng)
                self.assertEqual(rng.getstate(), state)
                self.assertEqual(self.seen, [(0,)])

    def test_individual_draw_checks_budget_before_drawing_noise(self):
        plan = compile_circuit(parse_circuit('X_ERROR(1/2) 0\nM 0'), task={'outputs': []},
                               options={'max_queries': 1})
        rng = Random(11)
        plan.sample(rng)
        state = rng.getstate()
        with self.assertRaisesRegex(ResourceLimit, 'max_queries'):
            plan.sample(rng)
        self.assertEqual(rng.getstate(), state)

    def test_last_query_used_for_decoder_input(self):
        # The exact marginal consumes the budget. Acceptance still needs a
        # query regardless of the bit drawn or the decoder's response.
        circuit = parse_circuit('H 0\nT 0\nMX 0\nDETECTOR rec[-1]\n'
                                'CONTROL[parity] det[0] -> ctrl[0]\nCX ctrl[0] 1', controllers=self.registry)
        result = run(circuit, task={'outputs': [1]}, shots=1, seed=5,
                     options={'history_sampler': 'exact_marginal', 'max_queries': 1})
        self.assertEqual(result['completed'], 0)
        self.assertEqual(result['resources']['queries'], 1)
        self.assertEqual(result['failures'][0]['type'], 'ResourceLimit')
        self.assertEqual(self.seen, [])

    def test_rejection_after_a_decoder_can_also_cost_no_queries(self):
        circuit = parse_circuit(
            'H 0 1\nT 0 1\nMX 0\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\n'
            'POSTSELECT !ctrl[0]\nMX 1\nDETECTOR rec[-1]\nCONTROL[parity] det[1] -> ctrl[1]\nCX ctrl[1] 3',
            controllers=self.registry)
        # The first draw stops after one proposal. The second passes, and
        # the third needs a query once its first decision is known. With
        # diagnostics even a rejected prefix needs a history mass query.
        for diagnostics, completed, calls in ((0, 2, [0, 1, 1, 1]), (1, 1, [0, 1]), (7, 1, [0])):
            with self.subTest(diagnostics=diagnostics):
                self.seen.clear()
                result = run(circuit, task={'outputs': []}, shots=7, seed=11,
                             options={'max_queries': 1}, weight_diagnostics_shots=diagnostics)
                self.assertEqual(result['completed'], completed)
                self.assertEqual(result['resources']['queries'], 1)
                self.assertEqual(result['failures'][0]['type'], 'ResourceLimit')
                self.assertEqual([bit for bit, in self.seen], calls)

    def test_final_decision_can_reject_after_the_last_query(self):
        circuit = parse_circuit('H 0\nT 0\nMX 0\nDETECTOR rec[-1]\n'
                                'CONTROL[parity] det[0] -> ctrl[0]\nPOSTSELECT !ctrl[0]', controllers=self.registry)
        # Only the first and fifth decisions require an acceptance query.
        result = run(circuit, task={'outputs': []}, shots=5, seed=3, options={'max_queries': 1},
                     weight_diagnostics_shots=0)
        self.assertEqual(self.seen, [(1,), (0,), (0,), (0,), (1,)])
        self.assertEqual(result['completed'], 4)
        self.assertEqual(result['resources']['queries'], 1)
        self.assertEqual(result['failures'][0]['type'], 'ResourceLimit')
        self.assertAlmostEqual(result['partial_statistics']['estimates']['acceptance'], (1-1/sqrt(2))/4)

    def test_recovery_does_not_prevent_rejection_before_the_first_call(self):
        physical = parse_circuit('I 3\nM(1) 0\nDETECTOR rec[-1]\nPOSTSELECT det[0]')
        for terminal in ('I 0', 'M 0\nDETECTOR rec[-1]\nCONTROL[parity] det[-1] -> ctrl[0]\nCX ctrl[0] 0',
                         'H 1\nT 1\nMX 1\nDETECTOR rec[-1]\nCONTROL[parity] det[-1] -> ctrl[0]\nCX ctrl[0] 0'):
            plan = compile_circuit(physical, task={'outputs': [3]}, ideal_state=parse_circuit('I 0'),
                                   recovery=parse_circuit(terminal, controllers=self.registry),
                                   options={'max_queries': 1})
            result = run(plan, shots=7)
            self.assertEqual(result['completed'], 7)
            self.assertEqual(result['resources']['queries'], 0)
            self.assertEqual(result['estimates']['acceptance'], 0)
            self.assertEqual(result['estimates']['error'], 0)
            self.assertEqual(result['weights']['mean'], 1)
            for key in ('convention', 'ess_scope'):
                self.assertIn('sampled prefix', result['weights'][key])
            self.assertEqual(self.seen, [])

    def test_last_protocol_decision_can_skip_recovery(self):
        # The selection first becomes decidable between the two files.
        # Both files use ctrl[0], with distinct effects on different output wires.
        protocol = ('H 2\nT 2\nMX 2\nDETECTOR rec[-1]\nCONTROL[parity] det[-1] -> ctrl[0]\n'
                    'CX ctrl[0] 0\nPOSTSELECT !ctrl[0]\nX_ERROR(1/5) 1\n')
        terminal = ('H 1\nT 1\nMX 1\nDETECTOR rec[-1]\nCONTROL[parity] det[-1] -> ctrl[0]\n'
                    'CX ctrl[0] 1\nT 1')
        def simulate(split, diagnostics):
            self.seen.clear()
            text = protocol if split else protocol + terminal.replace('ctrl[0]', 'ctrl[1]')
            result = run(parse_circuit(text, controllers=self.registry), shots=137, seed=53,
                         recovery=parse_circuit(terminal, controllers=self.registry) if split else None,
                         task={'outputs': [0, 1], 'observables': [[0, 1], [2, 0]]},
                         ideal_state=parse_circuit('X 0\nH 1\nT 1'),
                         sampling={'method': 'importance', 'proposal_scale': '2'},
                         weight_diagnostics_shots=diagnostics)
            self.assertEqual(result['completed'], 137, result['failures'])
            return (self.seen.copy(), result['resources']['queries'], result['estimates'],
                    result['standard_errors'], result['weights'], result['efficiency'])
        for diagnostics in (0, 19, 137):
            expected = simulate(False, diagnostics)
            self.assertTrue(137 < len(expected[0]) < 274)
            self.assertEqual(simulate(True, diagnostics), expected)

    def test_checks_follow_calls_across_files_with_multiple_outputs(self):
        # Two calls per file, three decision columns each. The first check
        # depends on the second output, the next on the third.
        def pair(bits, config):
            self.seen.append(bits)
            return (1-bits[0], bits[0])
        self.registry.register('pair', pair, version='1')
        recovery = parse_circuit(
            'M 0\nDETECTOR rec[-1]\nCONTROL[pair] det[-1] -> ctrl[0] ctrl[1]\nCX ctrl[1] 1\n'
            'M 1\nDETECTOR rec[-1]\nCONTROL[parity] det[-1] ctrl[0] -> ctrl[2]\nCX ctrl[2] 1',
            controllers=self.registry)
        for first, second in product(range(2), repeat=2):
            protocol = parse_circuit(
                f'I 0 1\nM({first}) 2\nDETECTOR rec[-1]\nCONTROL[pair] det[-1] -> ctrl[0] ctrl[1]\n'
                f'POSTSELECT !ctrl[1]\nM({second}) 3\nDETECTOR rec[-1]\n'
                'CONTROL[parity] det[-1] ctrl[0] -> ctrl[2]\nCX ctrl[2] 0\nPOSTSELECT !ctrl[2]',
                controllers=self.registry)
            self.seen.clear()
            result = run(protocol, shots=3, task={'outputs': [0, 1]}, recovery=recovery,
                         ideal_state=parse_circuit('X 0\nI 1'))
            expected = [(first,)] + [(second, 0)]*first + [(1,), (1, 0)]*(first*second)
            self.assertEqual(self.seen, expected*3)
            self.assertEqual(result['estimates']['acceptance'], first*second)
            self.assertEqual(result['estimates']['error'], 0)

    def test_recovery_keeps_required_calls_and_single_draws(self):
        physical = parse_circuit('I 1\nM(1) 0\nDETECTOR rec[-1]\nPOSTSELECT det[0]')
        first = 'M 0\nDETECTOR rec[-1]\nCONTROL[parity] det[-1] -> ctrl[0]\nCX ctrl[0] 0'
        known = '\nCONTROL[parity] ctrl[0] -> ctrl[1]\nCX ctrl[1] 0'
        for extra, records, sampler in (('', [], 'exact_marginal'), ('', [0], 'affine_support'),
                                        (known, [], 'affine_support'), ('', [], 'affine_support')):
            plan = compile_circuit(physical, task={'outputs': [1], 'sample_records': records},
                                   ideal_state=parse_circuit('I 0'), options={'history_sampler': sampler},
                                   recovery=parse_circuit(first + extra, controllers=self.registry))
            self.seen.clear()
            result = run(plan, shots=5)
            self.assertEqual(result['completed'], 5)
            count = 2 if extra else 1
            self.assertEqual(len(self.seen), 5*count if extra or records or sampler == 'exact_marginal' else 0)
            self.assertEqual(plan.sample(Random(7))['recovery_decoder_calls'], count)

    def test_rejected_prefix_uses_its_unselected_mass(self):
        # The first MX has probabilities (2 +/- sqrt(2))/4 and proposal 1/2.
        # A second independent MX must contribute no factor on a stopped draw.
        plan = self.compile('H 0 1\nT 0 1\nMX 0\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\n'
                            'POSTSELECT !ctrl[0]\nMX 1\nDETECTOR rec[-1]\n'
                            'CONTROL[parity] det[1] -> ctrl[1]\nCX ctrl[1] 3')
        lengths = set()
        for seed in range(32):
            self.seen.clear()
            result = run(plan, shots=1, seed=seed)
            first = self.seen[0][0]
            self.assertEqual(len(self.seen), 1+first)
            lengths.add(len(self.seen))
            weight = 1
            for bit, in self.seen:
                weight *= 1+(1-2*bit)/sqrt(2)
            self.assertAlmostEqual(result['weights']['mean'], weight)
            self.assertAlmostEqual(result['estimates']['acceptance'], first*weight)
        self.assertEqual(lengths, {1, 2})

    def test_stopped_proposal_tree_against_exact_enumeration(self):
        physical = 'I 0\nM(1/4) 1\nDETECTOR rec[-1]\nPOSTSELECT det[0]'
        extra = ('\nH 2\nT 2\nMX 2\nDETECTOR rec[-1]\n'
                 'CONTROL[parity] det[1] -> ctrl[0]\nPOSTSELECT !ctrl[0]')
        recovery = parse_circuit('H 1\nT 1\nMX 1\nDETECTOR rec[-1]\n'
                                 'CONTROL[parity] det[0] -> ctrl[0]\nCX ctrl[0] 0', controllers=self.registry)
        task = dict(task={'outputs': [0]}, ideal_state=parse_circuit('I 0'), recovery=recovery)
        for delayed in (False, True):
            circuit = parse_circuit(physical + (extra if delayed else ''), controllers=self.registry)
            exact = enumerate_errors(circuit, max_weight=1, **task)
            self.assertEqual(exact['status'], 'complete')
            totals = exact['totals']
            self.assertEqual(totals['covered_probability'], 1)
            for scale in (1, 2):
                sampling = None if scale == 1 else {'method': 'importance', 'proposal_scale': '2'}
                plan = compile_circuit(circuit, sampling=sampling, **task)
                # Noise decides the first stop. Each subsequent MX has a
                # uniform proposal even though its physical law is biased.
                q = scale/4
                leaves = {(): q}
                if delayed:
                    leaves.update({(0,): (1-q)/2, (1, 0): (1-q)/4, (1, 1): (1-q)/4})
                else:
                    leaves.update({(0,): (1-q)/2, (1,): (1-q)/2})
                # Visit every leaf and sum with its exact proposal mass.
                rows = {}
                for seed in range(128):
                    self.seen.clear()
                    draw = run(plan, shots=1, seed=seed)
                    path = tuple(bit for bit, in self.seen)
                    self.assertIn(path, leaves)
                    rows[path] = draw['estimates']
                    if rows.keys() == leaves.keys():
                        break
                self.assertEqual(rows.keys(), leaves.keys())
                for key in ('acceptance', 'error'):
                    self.assertAlmostEqual(sum(q*rows[path][key] for path, q in leaves.items()), totals[key], places=13)
                # Check actual sampling as well as the contribution at each leaf.
                self.seen.clear()
                n = 4096
                result = run(plan, shots=n, seed=417)
                self.assertEqual(result['completed'], n)
                expected_calls = sum(len(path)*mass for path, mass in leaves.items())
                variance = sum((len(path)-expected_calls)**2*mass for path, mass in leaves.items())
                self.assertAlmostEqual(len(self.seen), n*expected_calls, delta=6*sqrt(n*variance))
                for key in ('acceptance', 'error'):
                    self.assertAlmostEqual(result['estimates'][key], totals[key], delta=6*result['standard_errors'][key])

    def test_fractional_acceptance_and_independent_decoders(self):
        plan = self.compile('H 0 1 2\nT 0 1\nT_DAG 0 1\nMX 0 1\nM 2\n'
                            'DETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nPOSTSELECT det[2]\n'
                            'CONTROL[parity] det[0] -> ctrl[0]\nCX ctrl[0] 3\n'
                            'CONTROL[parity] det[1] -> ctrl[1]\nCX ctrl[1] 3')
        self.assertEqual(self.purposes(plan), {'acceptance', 'sampling_capped', 'fidelity'})
        result = run(plan, shots=8)
        self.assertEqual(result['estimates']['acceptance'], .5)
        self.assertEqual(result['weights']['mean'], 1)
        self.assertEqual(self.seen, [(0,)]*16)

    def test_unresolved_decision_can_make_selection_true(self):
        for action, required in product(range(2), repeat=2):
            plan = self.compile(f'M({action}) 0\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\n'
                                f'CX ctrl[0] 1\nM 1\nDETECTOR rec[-1]\nPOSTSELECT {"!" if required else ""}det[1]')
            self.assertEqual(run(plan, shots=4)['estimates']['acceptance'], int(action == required))

    def test_single_decoder_that_changes_selection_is_scored_after_feedback(self):
        # With decision zero the required flag is impossible. With decision
        # one it is certain for a bit flip and fair for the phase change.
        for gates, probability in [('CX ctrl[0] 1\nM 1', 1),
                                   ('H 1\nT 1\nCS ctrl[0] 1\nT_DAG 1\nMX 1', .5)]:
            plan = self.compile('H 0\nT 0\nT 0\nMX 0\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\n'
                                f'CX ctrl[0] 3\n{gates}\nDETECTOR rec[-1]\nPOSTSELECT !det[1]')
            self.seen.clear()
            result = run(plan, shots=64, seed=1)
            self.assertEqual(len(self.seen), 64)
            self.assertEqual(set(self.seen), {(0,), (1,)})
            expected = probability*sum(x for x, in self.seen)/64
            self.assertAlmostEqual(result['estimates']['acceptance'], expected)
            self.assertAlmostEqual(result['estimates']['error'], expected)
            # Only the Pauli correction shifts the measured flag linearly.
            evaluations = plan._execution.state()['reference_network_evaluations']
            self.assertEqual(evaluations['acceptance'], sum(x for x, in self.seen) if probability == 1 else 64)

    def test_unselected_requests_and_guarded_faults(self):
        text = ('M(1) 0\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\n'
                'CX ctrl[0] 3\nPOSTSELECT det[0]')
        for plan, purpose in [(self.compile(text, [0]), 'sampling_capped'),
                              (self.compile(text, sampler='exact_marginal'), 'sampling')]:
            self.seen.clear()
            self.assertIn(purpose, self.purposes(plan))
            result = run(plan, shots=4)
            self.assertEqual(self.seen, [(1,)]*4)
            self.assertEqual(result['estimates']['acceptance'], 0)
            self.assertEqual(result['sampled_records'], [[1]]*4 if purpose == 'sampling_capped' else None)
        guarded = self.compile('M(1) 0\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\n'
                               'X_ERROR(1) ctrl[0] 1\nM 1\nDETECTOR rec[-1]\nPOSTSELECT !det[1]')
        self.assertIn('sampling_capped', self.purposes(guarded))
        self.assertEqual(run(guarded, shots=8)['estimates']['acceptance'], 1)

    def test_release_decision_check_before_next_decoder(self):
        # The first external output may satisfy the flag. Only after that
        # decision can the flag rule out every input of the second call.
        for bit in (0, 1):
            plan = self.compile(f'M({bit}) 0\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\n'
                                'POSTSELECT !ctrl[0]\nH 1\nT 1\nMX 1\nDETECTOR rec[-1]\n'
                                'CONTROL[parity] det[1] -> ctrl[1]\nCX ctrl[1] 3')
            self.seen.clear()
            result = run(plan, shots=8)
            self.assertEqual(len(self.seen), 8*(1+bit))
            if bit == 0:
                self.assertEqual(result['estimates']['acceptance'], 0)
                self.assertEqual(result['weights']['mean'], 1)
            else:
                self.assertGreater(result['estimates']['acceptance'], 0)

    def test_two_unknown_decisions_and_a_readout_flip(self):
        # Neither of the first two decoders alone fixes the last flag.
        for a, b, flip in product(range(2), repeat=3):
            plan = self.compile(f'M({a}) 0\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\n'
                                f'M({b}) 1\nDETECTOR rec[-1]\nCONTROL[parity] det[1] -> ctrl[1]\n'
                                f'CX ctrl[0] 2\nCX ctrl[1] 2\nM({flip}) 2\nDETECTOR rec[-1]\n'
                                'POSTSELECT !det[2]\nCONTROL[parity] det[2] -> ctrl[2]\nCX ctrl[2] 3')
            self.seen.clear()
            result = run(plan, shots=1)
            accepted = a ^ b ^ flip
            self.assertEqual(result['estimates']['acceptance'], accepted)
            self.assertEqual(self.seen, [(a,), (b,)]+[(1,)]*accepted)

    def test_dependent_flags_static_rejection_and_importance_likelihood(self):
        # Opposite requirements on two copies of a random bit. Eliminating
        # the unknown report proves a contradiction for every fault pattern.
        text = ('H 0\nT 0\nMX(1/8) 0\nDETECTOR rec[-1]\nDETECTOR rec[-1]\n'
                'POSTSELECT det[0] !det[1]\nCONTROL[parity] det[0] -> ctrl[0]\nCX ctrl[0] 3')
        plan = compile_circuit(parse_circuit(text, controllers=self.registry), task={'outputs': [3]},
                               sampling={'method': 'importance', 'proposal_scale': '2'})
        weights = set()
        for seed in range(32):
            result = run(plan, shots=1, seed=seed)
            self.assertEqual(result['completed'], 1)
            self.assertEqual(result['estimates']['acceptance'], 0)
            weights.add(result['weights']['mean'])
        self.assertEqual(self.seen, [])
        self.assertEqual(plan._execution.state()['support_updates'], 0)
        self.assertEqual(weights, {1/2, 7/6})

    def test_diagnostic_cutoff_never_changes_proposals_or_callbacks(self):
        for flags in ('det[0] det[1]', 'det[0] !det[1]'):
            text = ('H 0\nT 0\nX_ERROR(1/5) 0\nT 0\nMX(1/9) 0\nM(1/9) 1\n'
                    'DETECTOR rec[-2]\nDETECTOR rec[-1]\nPOSTSELECT '+flags+'\n'
                    'CONTROL[parity] det[0] det[1] -> ctrl[0]\nCX ctrl[0] 3')
            plan = compile_circuit(parse_circuit(text, controllers=self.registry), task={'outputs': [3]},
                                   ideal_state=parse_circuit('I 0'),
                                   sampling={'method': 'importance', 'proposal_scale': '3'})
            def draw(n, checked):
                self.seen.clear()
                r = run(plan, shots=n, seed=77, weight_diagnostics_shots=checked)
                self.assertEqual(r['completed'], n)
                return r, self.seen.copy()
            full, trace = draw(257, 257)
            self.assertTrue(0 < len(trace) < 257)
            for cutoff in (0, 17, 194):
                result, actual = draw(257, cutoff)
                self.assertEqual(actual, trace)
                for key in ('estimates', 'standard_errors', 'estimates_scientific', 'standard_errors_scientific'):
                    self.assertEqual(result[key], full[key])
                if cutoff:
                    prefix, _ = draw(cutoff, cutoff)
                    for key in ('weights', 'efficiency'):
                        self.assertEqual(result[key], prefix[key])
