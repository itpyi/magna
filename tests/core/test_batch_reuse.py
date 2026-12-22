"""Batched draws take their seeds natively and reuse evaluated frames, without changing any result."""
from pathlib import Path
from random import Random
import unittest

from magna import _native, compile_circuit, parse_circuit, run, ControllerRegistry
from magna.file_api import NoiseDraw
from tests.support import native_testing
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
