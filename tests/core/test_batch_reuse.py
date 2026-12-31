"""Batched draws take their seeds natively and reuse evaluated frames, without changing any result."""
from pathlib import Path
from random import Random
import unittest

from magna import _native, compile_circuit, parse_circuit, run, ControllerRegistry
from magna.file_api import NoiseDraw
from tests.support import file_hooks, native_testing
from tests.support.readout_target import ZERO_TARGET

ROOT = Path(__file__).resolve().parents[2]


class PythonRandom(Random):
    """A subclass, so a batch calls its getrandbits instead of generating the stream natively."""


def batch(compiled, rng, count):
    compiled._configure_execution()
    handle = _native.make_file_batch()
    try:
        _native.advance_file_batch(compiled._execution.handle, handle, rng, count)
    finally:
        compiled._sync_execution()
    return _native.file_batch_summary(handle)


def example(name):
    folder = ROOT / 'examples' / name
    return compile_circuit(folder / 'physical.magna', task=folder / 'task.json')


def decoder_task(decode):
    registry = ControllerRegistry()
    registry.register('echo', decode, version='1')
    circuit = parse_circuit('H 0\nM 0\nDETECTOR rec[-1]\nCONTROL[echo] det[-1] -> ctrl[0]\n'
                            'CX ctrl[0] 1\nX_ERROR(1/2) ctrl[0] 1\nM 1', controllers=registry)
    return compile_circuit(circuit, task={'outputs': [1], 'ideal_state': ZERO_TARGET})


class BatchReuseTests(unittest.TestCase):
    def test_native_seeds_follow_the_python_stream(self):
        # Offsets of 0, 1 and 623 words start the batch at, just after and just before a regeneration.
        for compile_task in (lambda: example('bh10-T'), lambda: decoder_task(lambda bits, config: bits)):
            for offset in (0, 1, 623):
                native, python = Random(7), PythonRandom(7)
                for rng in (native, python):
                    if offset: rng.getrandbits(32 * offset)
                expected = batch(compile_task(), python, 700)
                self.assertEqual(batch(compile_task(), native, 700), expected)
                self.assertEqual(native.getstate(), python.getstate())

    def test_failed_batch_leaves_the_generator_where_python_calls_would(self):
        states = []
        for rng in (Random(3), PythonRandom(3)):
            calls = []
            def decode(bits, config):
                calls.append(bits)
                if len(calls) == 50: raise RuntimeError('decoder failed')
                return bits
            with self.assertRaisesRegex(ValueError, 'decoder failed'):
                batch(decoder_task(decode), rng, 100)
            states.append(rng.getstate())
        self.assertEqual(states[0], states[1])
        self.assertNotEqual(states[0], Random(3).getstate())

    def test_projected_noise_preserves_the_stream_across_feedback_and_stops(self):
        traces = []
        def simulate(rng, chunks, fail=False):
            seen = []
            registry = ControllerRegistry()
            def parity(bits, config):
                seen.append(tuple(bits))
                if fail and len(seen) == 19:
                    raise RuntimeError('prefix failure')
                return (sum(bits) % 2,)
            registry.register('parity', parity, version='1')
            circuit = parse_circuit(
                'M(1/7) 0\nH 1 2\nT 1\nMX(1/8) 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n'
                'POSTSELECT det[0]\nCONTROL[parity] det[1] -> ctrl[0]\nPOSTSELECT !ctrl[0]\n'
                'CX ctrl[0] 2\nT 2\nMX 2\nDETECTOR rec[-1]\n'
                'CONTROL[parity] det[2] ctrl[0] -> ctrl[1]\nCX ctrl[1] 3\nZ_ERROR(1/10) 4',
                controllers=registry)
            plan = compile_circuit(circuit, task={'outputs': [3]}, ideal_state=parse_circuit('I 0'),
                                   sampling={'method': 'importance', 'proposal_scale': '2'})
            plan._configure_execution()
            handle = _native.make_file_batch()
            try:
                for count in chunks:
                    _native.advance_file_batch(plan._execution.handle, handle, rng, count)
            except ValueError as exc:
                self.assertTrue(fail)
                self.assertIn('prefix failure', str(exc))
            finally:
                plan._sync_execution()
            summary = _native.file_batch_summary(handle)
            if fail:
                self.assertEqual(len(seen), 19)
            else:
                self.assertEqual(summary['completed'], 129)
                self.assertTrue(any(len(bits) == 2 for bits in seen))
            traces.append((summary, seen, rng.getstate()))
        for fail in (False, True):
            traces.clear()
            simulate(PythonRandom(42), [1]*129, fail)
            simulate(Random(42), [129], fail)
            simulate(Random(42), [17, 0, 31, 33, 48], fail)
            self.assertEqual(traces[0], traces[1])
            self.assertEqual(traces[0], traces[2])

    def test_skipped_recovery_consumes_only_the_noise_seed(self):
        # A fixed flag can stop a draw before either recovery call.
        # The second call also reads a local decision from the first.
        seen = []
        registry = ControllerRegistry()
        def parity(bits, config):
            seen.append(bits)
            return (sum(bits) % 2,)
        registry.register('parity', parity, version='1')
        circuit = parse_circuit('I 3\nM(1/3) 1\nDETECTOR rec[-1]\nPOSTSELECT det[0]')
        recovery = parse_circuit(
            'H 1 2\nT 1 2\nMX 1\nDETECTOR rec[-1]\nCONTROL[parity] det[0] -> ctrl[0]\n'
            'CZ ctrl[0] 2\nMX 2\nDETECTOR rec[-1]\nCONTROL[parity] det[1] ctrl[0] -> ctrl[1]\nCX ctrl[1] 0',
            controllers=registry)
        plan = compile_circuit(circuit, task={'outputs': [3]}, recovery=recovery, ideal_state=parse_circuit('I 0'))
        reference, batched = Random(71), Random(71)
        expected = []
        for _ in range(129):
            seen.clear()
            full = Random()
            full.setstate(reference.getstate())
            draw = plan.sample(full)
            self.assertEqual(len(seen), 2)
            if draw['acceptance']:
                expected.extend(seen)
                reference.setstate(full.getstate())
            else:
                reference.getrandbits(64)
        self.assertTrue(0 < len(expected) < 258)
        seen.clear()
        self.assertEqual(batch(plan, batched, 129)['completed'], 129)
        self.assertEqual(seen, expected)
        self.assertEqual(batched.getstate(), reference.getstate())

    def test_skipped_recovery_never_probes_interference_zeros(self):
        calls = []
        def parity(bits, config):
            calls.append(bits)
            return (sum(bits) % 2,)
        registry = ControllerRegistry()
        registry.register('parity', parity, version='1')
        physical = parse_circuit('I 0\nM(1/2) 1\nDETECTOR rec[-1]\nPOSTSELECT det[0]')
        # The first proposal can land outside every term's support.
        recovery = (
            'H 1 2 3 4\nCCZ 1 2 3\nCCZ 1 2 4\nCCZ 1 3 4\nH 1 2 3 4\nM 1 2 3 4\n'
            'DETECTOR rec[-1]\nDETECTOR rec[-2]\nDETECTOR rec[-3]\nDETECTOR rec[-4]\n'
            'CONTROL[parity] det[0] det[1] det[2] det[3] -> ctrl[0]\nCX ctrl[0] 0\n'
            'H 5\n{}T 5\nMX 5\nDETECTOR rec[-1]\nCONTROL[parity] det[-1] -> ctrl[1]\nCX ctrl[1] 0')
        for feedback in ('', 'CX ctrl[0] 5\n'):
            terminal = parse_circuit(recovery.format(feedback), controllers=registry)
            plan = compile_circuit(physical, task={'outputs': [0]}, recovery=terminal, ideal_state=parse_circuit('I 0'))
            with self.subTest(feedback=feedback):
                batched, expected = Random(4), Random(4)
                expected.getrandbits(64)
                calls.clear()
                summary = batch(plan, batched, 1)
                self.assertEqual(calls, [])
                self.assertEqual(plan._execution.state()['support_updates'], 0)
                self.assertEqual(batched.getstate(), expected.getstate())
                self.assertEqual(summary['completed'], 1)
                self.assertEqual(summary['estimates']['acceptance'], 0)
                self.assertEqual(summary['estimates']['error'], 0)
                self.assertEqual(plan.sample(Random(4))['weight_scientific'], (0, 0))

    def test_dense_rotation_columns_respect_the_projection_budget(self):
        circuit = parse_circuit('H 0\nREPEAT 256 {\nX_ERROR(1/10) 0\nT 0\n}\n'
                                'MX 0\nDETECTOR rec[-1]\nPOSTSELECT det[0]')
        sizes = []
        for budget in (8192, 65536):
            with self.subTest(budget=budget):
                # This reference replays individual sample() calls, which always scan.
                plan = compile_circuit(circuit, task={'outputs': []},
                                       options={'max_table_bytes': budget, 'noise_sampler': 'scan'})
                before = plan._execution.state(True)['proposal_arithmetic_payload_bytes']
                result = run(plan, shots=33, seed=4)
                self.assertEqual(plan._execution.state(True)['proposal_arithmetic_payload_bytes'], before)
                self.assertLessEqual(before, budget)
                sizes.append(before)
                rng = Random(4)
                expected = file_hooks.summary([plan.sample(rng) for _ in range(33)])
                self.assertEqual(result['estimates'], expected['estimates'])
        self.assertLess(sizes[0], sizes[1])
        for index, budget in enumerate((8192, 65536)):
            plan.options['max_table_bytes'] = budget
            updated = run(plan, shots=33, seed=4)
            self.assertEqual(updated['estimates'], expected['estimates'])
            report = updated['resources']['compilation']
            self.assertEqual(report['status'], 'complete')
            self.assertEqual(report['resource_summary']['proposal_arithmetic_payload_bytes'], sizes[index])
            self.assertGreater(updated['timings']['compile_seconds'], 0)
            plan.options['max_queries'] = 200 + index
            self.assertEqual(run(plan, shots=33, seed=4)['timings']['compile_seconds'], 0)

    def test_failed_reconfiguration_discards_old_report_and_can_recover(self):
        plan = compile_circuit(parse_circuit('H 0\nT 0\nH 0\nM 0'), task={'outputs': [0]},
                               ideal_state=parse_circuit('I 0'))
        original = dict(plan.options)
        expected = run(plan, shots=2, seed=1)
        plan.options.update(max_quotient_rank=0, max_terms=0)
        failed = run(plan, shots=2, seed=1)
        self.assertEqual(failed['completed'], 0)
        self.assertEqual(failed['failures'][0]['phase'], 'preparation')
        self.assertEqual(failed['resources']['compilation']['status'], 'failed')
        self.assertNotIn('resource_summary', failed['resources']['compilation'])
        plan.options = original
        recovered = run(plan, shots=2, seed=1)
        self.assertEqual(recovered['estimates'], expected['estimates'])
        self.assertEqual(recovered['resources']['compilation']['status'], 'complete')

    def test_chunked_batches_preserve_the_stream_and_cached_gaussian(self):
        summaries, states = [], []
        for rng in (Random(19), PythonRandom(19)):
            rng.gauss(0, 1)
            compiled = example('bh10-T')
            compiled._configure_execution()
            handle = _native.make_file_batch()
            for count in (0, 1, 311, 312, 313, 0, 700):
                _native.advance_file_batch(compiled._execution.handle, handle, rng, count)
            summaries.append(_native.file_batch_summary(handle))
            states.append(rng.getstate())
        self.assertEqual(summaries[0], summaries[1])
        self.assertEqual(states[0], states[1])
        self.assertIsNotNone(states[0][2])

    def test_cached_masses_preserve_weights_moments_and_target_normalization(self):
        testing = native_testing.load()
        circuit = parse_circuit('H 0\nT 0\nDEPOLARIZE1(1/5) 0\n'
                                'X_ERROR(1/4) 1\nM 1\nDETECTOR rec[-1]\nPOSTSELECT det[0]')
        target = dict(circuit=parse_circuit('H 0 1\nT 0'), outputs=[0], postselection={1: 0})
        for ideal in (None, target):
            for sampling in (None, {'method': 'importance', 'proposal_scale': '2'}):
                with self.subTest(target=ideal is not None, sampling=sampling):
                    results = []
                    for budget in (0, 16 << 20):
                        compiled = compile_circuit(circuit,
                            task={'outputs': [0], 'observables': [[1, 0], [0, 1]]},
                            recovery=parse_circuit('X 0') if ideal is not None else None,
                            ideal_state=ideal, sampling=sampling)
                        testing.frame_table(compiled._execution.handle, budget)
                        # Reusing one frame must not reuse a previous draw's importance weight.
                        supplied = [compiled.sample(Random(4), noise=NoiseDraw({}, (), weight))
                                    for weight in ((1, 1), (1, 7), (9, 1), (0, 1), (1, 1))]
                        rng = Random(9)
                        summary = batch(compiled, rng, 200)
                        results.append((supplied, summary, compiled.queries, rng.getstate()))
                    self.assertEqual(results[0], results[1])
                    self.assertGreater(testing.frame_table(compiled._execution.handle, None)[1], 1)

    def test_cold_cache_keeps_the_draw_that_uses_the_last_query(self):
        circuit = parse_circuit('H 0')
        for shots in (1, 2):
            with self.subTest(shots=shots):
                result = run(circuit, task={'outputs': [0], 'ideal_state': ZERO_TARGET},
                             shots=shots, options={'max_queries': 2})
                self.assertEqual(result['resources']['queries'], 2)
                self.assertEqual(result['completed'], 1)
                self.assertEqual(result['status'], 'complete' if shots == 1 else 'failed')
                stats = result if shots == 1 else result['partial_statistics']
                self.assertEqual(stats['estimates']['error'], 0.5)

    def test_cached_unit_contribution_rejects_invalid_weights(self):
        compiled = compile_circuit(parse_circuit('H 0'))
        rng = Random(7)
        compiled.sample(rng, noise=NoiseDraw({}, (), (1, 1)))
        for weight in ((0, 0), (-1, -1)):
            with self.subTest(weight=weight):
                with self.assertRaisesRegex(ValueError, 'invalid nonnegative importance weight'):
                    compiled.sample(rng, noise=NoiseDraw({}, (), weight))

    def test_warm_cache_preserves_query_limit_failures_and_completed_prefix(self):
        testing = native_testing.load()
        circuit = parse_circuit('X_ERROR(1/3) 0\nM 0')
        for limit in (1, 2, 3, 11):
            with self.subTest(max_queries=limit):
                results = []
                for budget in (0, 16 << 20):
                    compiled = compile_circuit(circuit, task={'outputs': [0], 'ideal_state': ZERO_TARGET})
                    testing.frame_table(compiled._execution.handle, budget)
                    batch(compiled, Random(7), 50)
                    compiled.options['max_queries'] = limit
                    result = run(compiled, shots=20, seed=99)
                    self.assertEqual(result['status'], 'failed')
                    self.assertEqual(result['resources']['queries'], limit)
                    results.append({key: result[key] for key in
                                    ('status', 'completed', 'failed', 'not_attempted', 'failures',
                                     'partial_statistics', 'weights', 'efficiency')})
                self.assertEqual(results[0], results[1])

    def test_results_and_query_counts_do_not_depend_on_the_frame_table_budget(self):
        testing = native_testing.load()
        def measured(budget):
            compiled = example('bh10-T')
            compiled._configure_execution()
            if budget is not None: testing.frame_table(compiled._execution.handle, budget)
            result = batch(compiled, Random(11), 3000)
            return (result, compiled.queries), testing.frame_table(compiled._execution.handle, None)
        expected, (full_bytes, full_values) = measured(None)
        self.assertGreater(full_values, 3)
        small = full_bytes // 3
        actual, (small_bytes, small_values) = measured(small)
        self.assertEqual(actual, expected)
        self.assertLessEqual(small_bytes, small)
        self.assertTrue(0 < small_values < full_values)
        actual, used = measured(0)
        self.assertEqual(actual, expected)
        self.assertEqual(used, (0, 0))


if __name__ == '__main__':
    unittest.main()
