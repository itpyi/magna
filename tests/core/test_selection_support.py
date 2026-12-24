"""Conditional terminal proposals and the unselected history diagnostics."""
from itertools import product
from math import sqrt
from random import Random
import unittest

from magna import ControllerRegistry, compile_circuit, enumerate_errors, parse_circuit, run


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

    def test_phase_zero_and_readout_flip(self):
        # T followed by its inverse leaves the X eigenstate unchanged.
        # The event equations alone allow either sign.
        for flip, required in product(range(2), repeat=2):
            text = (f'H 0\nT 0\nT_DAG 0\nMX({flip}) 0\nDETECTOR rec[-1]\n'
                    f'POSTSELECT {"!" if required else ""}det[0]\n'
                    'CONTROL[parity] det[0] -> ctrl[0]\nCX ctrl[0] 3')
            plan = self.compile(text)
            self.assertEqual(self.purposes(plan), {'acceptance', 'fidelity'})
            self.seen.clear()
            result = run(plan, shots=8, seed=4)
            accepted = int(flip == required)
            self.assertEqual(result['completed'], 8)
            self.assertEqual(result['estimates']['acceptance'], accepted)
            self.assertEqual(result['estimates']['error'], flip*accepted)
            self.assertEqual(self.seen, [(flip,)]*(8*accepted))
            self.assertEqual(result['weights']['mean'], 1)
            self.assertEqual(plan._execution.state()['support_updates'], 8)
            # Explicit draws still return a full history and call the decoder.
            draw = plan.sample(Random(0))
            self.assertEqual(draw['decoder_calls'], 1)
            self.assertEqual(self.seen[-1], (flip,))
            self.assertEqual(draw['weight_scientific'], (.5, 1))

    def test_conditional_proposal_and_complement_weights(self):
        # Two open history bits. Selection keeps 11. The proposal has
        # probabilities 1/2, 1/6, 1/6, 1/6, including for a multi-term parent.
        for second, p in [('T 0 1\n', .5), ('', (2-sqrt(2))/4)]:
            plan = self.compile('H 0 1\nT 0 1\n'+second+'MX 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n'
                                'POSTSELECT !det[0] !det[1]\nCONTROL[parity] det[0] det[1] -> ctrl[0]\nCX ctrl[0] 3')
            found = {}
            for seed in range(64):
                self.seen.clear()
                result = run(plan, seed=seed, shots=1)
                word, = self.seen
                selected = word == (1, 1)
                mass = p**sum(word) * (1-p)**(2-sum(word))
                inverse = 2 if selected else 6
                self.assertAlmostEqual(result['weights']['mean'], inverse*mass)
                value = result['estimates']['acceptance']
                self.assertAlmostEqual(value, inverse*mass if selected else 0)
                found[word] = value/inverse
            self.assertEqual(set(found), set(product(range(2), repeat=2)))
            self.assertAlmostEqual(sum(found.values()), p*p)

    def test_fractional_acceptance_and_independent_decoders(self):
        plan = self.compile('H 0 1 2\nT 0 1\nT_DAG 0 1\nMX 0 1\nM 2\n'
                            'DETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nPOSTSELECT det[2]\n'
                            'CONTROL[parity] det[0] -> ctrl[0]\nCX ctrl[0] 3\n'
                            'CONTROL[parity] det[1] -> ctrl[1]\nCX ctrl[1] 3')
        self.assertEqual(self.purposes(plan), {'acceptance', 'fidelity'})
        result = run(plan, shots=8)
        self.assertEqual(result['estimates']['acceptance'], .5)
        self.assertEqual(result['weights']['mean'], 1)
        self.assertEqual(self.seen, [(0,)]*16)

    def test_single_projection_counts_once_and_keeps_fidelity_separate(self):
        # An independent flag halves the mass of either report. The decoder
        # can change fidelity, but neither the report nor the flag.
        circuit = parse_circuit('H 0 1\nT 0\nT 0\nMX 0\nM 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n'
                                'POSTSELECT det[1]\nCONTROL[parity] det[0] -> ctrl[0]\nCX ctrl[0] 3',
                                controllers=self.registry)
        plan = compile_circuit(circuit, task={'outputs': [3]}, ideal_state=parse_circuit('I 0'),
                               options={'max_queries': 2})
        for seed in range(8):
            self.seen.clear()
            result = run(plan, shots=2, seed=seed)
            self.assertEqual(result['completed'], 1)
            self.assertEqual(result['resources']['queries'], 2)
            self.assertEqual(len(self.seen), 1)
            self.assertIn('max_queries', result['failures'][0]['message'])
        self.assertEqual(plan._execution.state()['reference_network_evaluations'],
                         {'acceptance': 8, 'fidelity': 8})

    def test_projection_tracks_changed_phase_geometry_and_sector(self):
        # An X between the two T gates changes a fair X measurement to
        # deterministic zero. A separate reported bit is a random sector.
        for fault, flip in product(range(2), repeat=2):
            plan = self.compile(f'H 0 1 2\nT 0\nX_ERROR({fault}) 0\nT 0\nMX({flip}) 0\nM 1 2\n'
                                'DETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n'
                                'POSTSELECT det[2]\nCONTROL[parity] det[0] det[1] -> ctrl[0]\nCX ctrl[0] 3')
            self.seen.clear()
            result = run(plan, shots=64, seed=43)
            state = plan._execution.state()
            self.assertEqual(state['affine_control_dimension'], 1)
            self.assertEqual(state['support_geometry_updates'], 64*fault)
            self.assertEqual(state['reference_network_evaluations'], {'acceptance': 64, 'fidelity': 64})
            self.assertEqual(set(self.seen), set(product([flip] if fault else range(2), range(2))))
            self.assertEqual(result['weights']['mean'], 1)
            self.assertEqual(result['estimates']['acceptance'], .5)
            self.assertAlmostEqual(result['estimates']['error'], sum(x ^ y for x, y in self.seen)/128)

    def test_earlier_feedback_changes_next_support(self):
        for gate, probability in [('CX', .5), ('CH', .25)]:
            text = ('H 0\nM 0\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\n'
                    f'{gate} ctrl[0] 1\nH 1\nT 1\nT_DAG 1\nMX 1\nDETECTOR rec[-1]\nPOSTSELECT !det[1]\n'
                    'CONTROL[parity] det[1] -> ctrl[1]\nCX ctrl[1] 3')
            plan = self.compile(text)
            self.assertIn('sampling_capped', self.purposes(plan))
            exact = enumerate_errors(parse_circuit(text, controllers=self.registry), max_weight=0,
                                     task={'outputs': [3]}, ideal_state=parse_circuit('I 0'))
            self.assertEqual(exact['totals']['acceptance'], probability)
            results = set()
            for seed in range(64):
                self.seen.clear()
                result = run(plan, shots=1, seed=seed)
                first = self.seen[0][0]
                self.assertEqual(len(self.seen), 1+first)
                self.assertEqual(result['weights']['mean'], 1)
                value = result['estimates']['acceptance']
                self.assertEqual(value, result['estimates']['error'])
                results.add((first, value))
            expected = {(0, 0), (1, 1)}
            if gate == 'CH':
                expected.add((1, 0))
            self.assertEqual(results, expected)

    def test_terminal_feedback_reuses_the_proposed_joint_support(self):
        # The first decision changes the second measurement. The last
        # decision only acts on the output and cannot change the proposal.
        plan = self.compile('H 0\nM 0\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\n'
                            'CH ctrl[0] 1\nH 1\nT 1\nT_DAG 1\nMX 1\nDETECTOR rec[-1]\nPOSTSELECT !det[1]\n'
                            'CONTROL[parity] det[1] -> ctrl[1]\nCX ctrl[1] 3')
        result = run(plan, shots=64, seed=21)
        self.assertEqual(result['completed'], 64)
        self.assertEqual(result['estimates']['conditional_error'], 1)
        state = plan._execution.state()
        self.assertEqual(state['reference_network_preparations'], 3)
        counts = state['reference_network_evaluations']
        self.assertGreater(counts['acceptance'], 0)
        # Each active CH changes both parents once. Scoring the accepted
        # draw must not apply the same update a third time.
        self.assertEqual(state['support_geometry_updates'], 2 * counts['acceptance'])
        # Count the SN requests, the joint proposal and both mass queries.
        self.assertEqual(state['support_geometry_updates'] + state['support_geometry_reuses'],
                         state['support_updates'] + counts['acceptance'] + counts['sampling_capped'])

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
            self.assertEqual(plan._execution.state()['reference_network_evaluations']['acceptance'], 128)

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
            text = ('H 0 1\nT 0 1\nX_ERROR(1/5) 0\nT 0 1\nMX(1/9) 0 1\n'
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
            for cutoff in (0, 17, 194):
                result, actual = draw(257, cutoff)
                self.assertEqual(actual, trace)
                for key in ('estimates', 'standard_errors', 'estimates_scientific', 'standard_errors_scientific'):
                    self.assertEqual(result[key], full[key])
                if cutoff:
                    prefix, _ = draw(cutoff, cutoff)
                    for key in ('weights', 'efficiency'):
                        self.assertEqual(result[key], prefix[key])
