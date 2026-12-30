"""CPU decoder batching, causal feedback and draw-indexed scalar reference."""
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from magna import ControllerRegistry, compile_circuit, load_controllers, parse_circuit, run, _native
from magna.file_api import main
from tests.support.cuda_reference import PhiloxStream


class DrawWords:
    def __init__(self, key, draw):
        self.words = PhiloxStream(key, draw)

    def getrandbits(self, n):
        assert n == 64
        return self.words()


def simulate(plan, chunks, diagnostics, scalar=False):
    rng = Random(204)
    key = Random(204).getrandbits(64)
    batch = _native.make_file_batch()
    for i, n in enumerate(chunks):
        src = DrawWords(key, i) if scalar else rng
        _native.advance_file_batch(plan._execution.handle, batch, src, n, diagnostics)
    return _native.file_batch_summary(batch), _native.file_batch_efficiency(batch)


def factory(config):
    factory.calls.append(config.copy())
    return lambda shots: shots ^ config['flip']


class DecoderBatchTests(unittest.TestCase):
    def test_skipped_noise_across_decoder_batches(self):
        def experiment(chunks):
            calls = []
            reg = ControllerRegistry()
            def echo(rows):
                calls.extend(rows[:, 0].tolist())
                return rows.copy()
            reg.register('echo', batch=echo, version='1')
            circuit = parse_circuit(
                'REPEAT 65 {\nX_ERROR(1/97) 0\n}\nM(1/11) 0\nDETECTOR rec[-1]\n'
                'CONTROL[echo] det[0] -> ctrl[0]\nCX ctrl[0] 1\nM 1\nOBSERVABLE_INCLUDE(0) rec[-1]',
                controllers=reg)
            plan = compile_circuit(circuit, task={'error_observables': [0]}, options={'noise_sampler': 'skip'})
            data = simulate(plan, chunks, True)
            self.assertEqual(len(calls), 137)
            self.assertEqual(set(calls), {0, 1})
            return data, calls

        reference = experiment([137])
        for chunks in ([1] * 137, [17, 46, 2, 63, 9]):
            self.assertEqual(experiment(chunks), reference)

    def test_indexed_scalar_reference(self):
        def experiment(batch, recovery, importance, chunks, collect):
            trace = defaultdict(list)
            reg = ControllerRegistry()
            def record(name):
                def many(x):
                    self.assertEqual(x.dtype, np.uint8)
                    self.assertTrue(x.flags.c_contiguous)
                    self.assertFalse(x.flags.writeable)
                    trace[name].extend(map(tuple, x.tolist()))
                    return np.logical_xor.reduce(x, axis=1, keepdims=True)
                def one(bits, config):
                    trace[name].append(bits)
                    return (sum(bits) % 2,)
                if batch:
                    reg.register(name, batch=many, version='1')
                else:
                    reg.register(name, one, version='1')
            for name in ('a', 'b', 'c'):
                record(name)
            circuit = parse_circuit(
                'M(1/7) 0\nH 1 2\nT 1\nMX(1/8) 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n'
                'POSTSELECT det[0]\nCONTROL[a] det[1] -> ctrl[0]\nPOSTSELECT !ctrl[0]\n'
                'CX ctrl[0] 2\nT 2\nMX 2\nDETECTOR rec[-1]\n'
                'CONTROL[b] det[2] ctrl[0] -> ctrl[1]\nCX ctrl[1] 3\nZ_ERROR(1/10) 4',
                controllers=reg)
            tail = parse_circuit('H 1\nT 1\nMX 1\nDETECTOR rec[-1]\n'
                                 'CONTROL[c] det[0] -> ctrl[0]\nCX ctrl[0] 0', controllers=reg)
            plan = compile_circuit(circuit, task={'outputs': [3]}, ideal_state=parse_circuit('I 0'),
                                   recovery=tail if recovery else None,
                                   sampling={'method': 'importance', 'proposal_scale': '2'} if importance else None)
            self.assertFalse(trace)
            data = simulate(plan, chunks, collect, scalar=not batch)
            self.assertGreater(len(trace['b']), 0)
            self.assertLess(len(trace['b']), len(trace['a']))
            if recovery:
                self.assertEqual(len(trace['c']), len(trace['b']))
            return data, trace, plan._execution.state(False)['queries']

        for recovery in (False, True):
            for importance in (False, True):
                for collect in (False, True):
                    with self.subTest(recovery=recovery, importance=importance, collect=collect):
                        args = recovery, importance
                        expected = experiment(False, *args, [1]*137, collect)
                        for chunks in ([137], [1, 17, 31, 88]):
                            self.assertEqual(experiment(True, *args, chunks, collect), expected)

    def test_batch_preserves_prepared_network_bounds(self):
        # CCZ has two single-side terms. Even when feedback changes the
        # target, the inherited bound for a paired network is four.
        seen = []
        def parity(x):
            seen.append(len(x))
            return np.logical_xor.reduce(x, axis=1, keepdims=True)

        registry = ControllerRegistry()
        registry.register('parity', batch=parity, version='1')
        circuit = parse_circuit(
            'H 0 1 2\nX_ERROR(1/4) 1\nCCZ 0 1 2\nMX 0 1 2\n'
            'DETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nPOSTSELECT det[0]\n'
            'CONTROL[parity] det[1] det[2] -> ctrl[0]\nCX ctrl[0] 3',
            controllers=registry)
        plan = compile_circuit(circuit, task={'outputs': [3]}, ideal_state=parse_circuit('I 0'),
                               options={'max_quotient_rank': 6, 'max_terms': 4})
        before = plan._execution.state(True)
        # Checking only the maximum would miss a larger sampling network.
        sizes = {r['purpose']: (r['reference_phase_coordinates'], r['reference_terms'],
                                r['direct_term_bound'], r['uniform_term_bound'])
                 for rows in before['query_families'].values() for r in rows}
        self.assertEqual(sizes, {'acceptance': (6, 4, 4, 4), 'sampling_capped': (5, 2, 2, 4),
                                 'fidelity': (6, 4, 4, 4)})
        shots = 129
        result = run(plan, shots=shots, seed=22)
        self.assertEqual(result['completed'], shots)
        self.assertEqual(sum(seen), shots)
        self.assertGreater(max(seen), 1)
        after = plan._execution.state(True)
        for key in ('compilations', 'reference_network_preparations', 'query_families',
                    'reference_network_resource_constructions', 'reference_network_coordinate_constructions',
                    'network_arithmetic_payload_bytes', 'proposal_arithmetic_payload_bytes'):
            self.assertEqual(after[key], before[key], key)
        self.assertEqual(after['reference_network_evaluations'], {name: shots for name in sizes})

    def test_repeated_sites_keep_separate_calls_and_single_rows(self):
        seen = []
        def echo(x):
            seen.append(x)
            return x
        reg = ControllerRegistry()
        reg.register('echo', batch=echo, version='1')
        circuit = parse_circuit('H 0\nM 0\nDETECTOR rec[-1]\nCONTROL[echo] det[0] -> ctrl[0]\n'
                                'CX ctrl[0] 1\nM 1\nDETECTOR rec[-1]\n'
                                'CONTROL[echo] det[1] -> ctrl[1]\nCX ctrl[1] 2', controllers=reg)
        plan = compile_circuit(circuit, task={'outputs': [2]}, ideal_state=parse_circuit('I 0'))
        self.assertFalse(seen)
        ref = run(plan, shots=129, seed=9, weight_diagnostics_shots=65)
        self.assertEqual(ref['status'], 'complete')
        self.assertEqual([len(x) for x in seen], [64, 64, 1, 1, 64, 64])
        for i in range(0, len(seen), 2):
            np.testing.assert_array_equal(seen[i], seen[i+1])
        with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            other = run(plan, shots=129, seed=9, progress_every=11, weight_diagnostics_shots=65)
        for field in ('estimates', 'standard_errors', 'weights', 'efficiency', 'fingerprints'):
            self.assertEqual(ref[field], other[field])
        self.assertEqual(other['timings']['compile_seconds'], 0)
        plan.sample(Random(1))
        self.assertEqual(seen[-1].shape, (1, 1))

    def test_bad_output_or_exception_never_retried(self):
        for bad in ('shape', 'type', 'bits', 'raise', 'mask'):
            calls = []
            def decode(x):
                calls.append(len(x))
                if len(calls) == 1:
                    return x
                if bad == 'shape':
                    return x[:, 0]
                if bad == 'type':
                    return x.astype(float)
                if bad == 'bits':
                    return x + 2
                if bad == 'mask':
                    return np.ma.array(x.astype(bool), mask=True)
                raise RuntimeError('broken decoder')
            reg = ControllerRegistry()
            reg.register('d', batch=decode, version='7')
            circuit = parse_circuit('M 0\nDETECTOR rec[-1]\nCONTROL[d] det[0] -> ctrl[0]\nCX ctrl[0] 1',
                                    controllers=reg)
            result = run(circuit, task={'outputs': [1]}, shots=81)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['completed'], 64)
            self.assertEqual((result['failed'], result['not_attempted']), (1, 16))
            self.assertEqual(result['failures'][0]['shot'], 64)
            self.assertIn('d@7', result['failures'][0]['message'])
            self.assertEqual(calls, [64, 17])

    def test_boolean_predictions_and_missing_decisions(self):
        def evaluate(decode, sampler):
            reg = ControllerRegistry()
            reg.register('d', batch=decode, version='1')
            circuit = parse_circuit('M 0\nDETECTOR rec[-1]\nCONTROL[d] det[0] -> ctrl[0]\nCX ctrl[0] 1',
                                    controllers=reg)
            return run(circuit, task={'outputs': [1]}, ideal_state=parse_circuit('I 0'),
                       options={'history_sampler': sampler}, shots=3, seed=7)

        for sampler in ('affine_support', 'exact_marginal'):
            with self.subTest(sampler=sampler, output='bool'):
                expected = evaluate(lambda x: np.ones_like(x), sampler)
                actual = evaluate(lambda x: np.full_like(x, 255).view(bool), sampler)
                self.assertEqual(actual['status'], 'complete', actual['failures'])
                self.assertEqual(actual['estimates']['error'], 1)
                self.assertEqual(actual['estimates'], expected['estimates'])
            with self.subTest(sampler=sampler, output='partial mask'):
                def missing(x):
                    result = np.ma.array(x.copy())
                    result[-1, 0] = np.ma.masked
                    return result
                failed = evaluate(missing, sampler)
                self.assertEqual(failed['completed'], 0)
                self.assertIn('masked', failed['failures'][0]['message'])

    def test_factory_receives_canonical_private_config(self):
        for left, right in ((None, {}), ({'z': 0, 'a': {'y': 2, 'x': 1}}, {'a': {'x': 1, 'y': 2}, 'z': 0})):
            with self.subTest(config=left), patch(__name__+'.factory', return_value=lambda x: x) as prepare:
                bindings = []
                for config in (left, right):
                    spec = {'version': '1', 'batch_factory': __name__+':factory', 'config': config}
                    bindings.append(load_controllers({'bindings': {'a': spec}}).resolve('a'))
                self.assertEqual(bindings[0].fingerprint, bindings[1].fingerprint)
                self.assertEqual([json.dumps(call.args[0]) for call in prepare.call_args_list],
                                 [json.dumps(right, sort_keys=True)]*2)
                prepare.call_args.args[0].clear()
                self.assertEqual(bindings[1].config, right)

    def test_factory_config_keys_survive_registry_snapshot(self):
        spec = {'version': '1', 'batch_factory': __name__+':factory'}
        with patch(__name__+'.factory', return_value=lambda x: x) as prepare:
            for config in ({2: 0, 10: 1}, {'a': [{1: 0, '1': 1}]}, {'a': ({False: 0},)}):
                with self.subTest(config=config):
                    spec['config'] = config
                    with self.assertRaisesRegex(ValueError, "binding 'd'.*string keys"):
                        load_controllers({'bindings': {'d': spec}})
                    prepare.assert_not_called()
            cycle = []
            cycle.append(cycle)
            spec['config'] = cycle
            with self.assertRaisesRegex(ValueError, 'Circular reference'):
                load_controllers({'bindings': {'d': spec}})
            prepare.assert_not_called()
            spec['config'] = {'2': 0, '10': 1}
            registry = load_controllers({'bindings': {'d': spec}})
            self.assertEqual(list(prepare.call_args.args[0]), ['10', '2'])
            snapshot = registry.snapshot()
            self.assertEqual(registry.resolve('d').fingerprint, snapshot.resolve('d').fingerprint)
            prepare.assert_called_once()

            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'controllers.json'
                path.write_text(json.dumps({'bindings': {'d': spec}}))
                with patch('magna.file_api._check_batch_config_keys') as check_keys:
                    for source in (path, str(path)):
                        loaded = load_controllers(source)
                        self.assertEqual(loaded.resolve('d').fingerprint, registry.resolve('d').fingerprint)
                    check_keys.assert_not_called()

    def test_invalid_batch_factory_reports_json(self):
        target = __name__+':factory'
        missing = ModuleNotFoundError("No module named 'missing_decoder'")
        with tempfile.TemporaryDirectory() as directory, patch(__name__+'.factory', side_effect=missing):
            root = Path(directory)
            circuit = root/'c.magna'
            circuit.write_text('M 0\nDETECTOR rec[-1]\nCONTROL[d] det[0] -> ctrl[0]\nCX ctrl[0] 1')
            bindings = root/'bindings.json'
            for value in (None, True, {}, target):
                bindings.write_text(json.dumps({'bindings': {'d': {'version': '1', 'batch_factory': value}}}))
                for command in ('validate', 'run'):
                    with self.subTest(target=value, command=command):
                        out = StringIO()
                        with redirect_stdout(out):
                            code = main([command, str(circuit), '--controllers', str(bindings), '--json'])
                        self.assertEqual(code, 2)
                        result = json.loads(out.getvalue())
                        self.assertEqual(result['status'], 'invalid')
                        self.assertIn("binding 'd'", result['error'])
                        if value == target:
                            self.assertIn(target, result['error'])
                            self.assertIn('missing_decoder', result['error'])
            with self.assertRaises(ValueError) as caught:
                load_controllers({'bindings': {'d': {'version': '1', 'batch_factory': target}}})
            self.assertIs(caught.exception.__cause__, missing)

    def test_cli_without_numpy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'c.magna').write_text('M 0\nDETECTOR rec[-1]\nCONTROL[d] det[0] -> ctrl[0]\nCX ctrl[0] 1')
            (root/'decoder.py').write_text('def prepare(config): return lambda x: x\n'
                                           'def scalar(bits, config): return bits\n')
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]/'core'))
            for key, name in (('import', 'scalar'), ('batch_factory', 'prepare')):
                spec = {'version': '1', key: 'decoder:'+name}
                (root/'bindings.json').write_text(json.dumps({'bindings': {'d': spec}}))
                for command in ('validate', 'run'):
                    with self.subTest(binding=key, command=command):
                        process = subprocess.run(
                            [sys.executable, '-S', '-c', 'from magna.file_api import main; raise SystemExit(main())',
                             command, 'c.magna', '--controllers', 'bindings.json', '--json'],
                            cwd=root, env=env, capture_output=True, text=True, timeout=30)
                        if key == 'import':
                            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                            self.assertEqual(json.loads(process.stdout)['status'],
                                             'valid' if command == 'validate' else 'complete')
                        else:
                            self.assertEqual(process.returncode, 2, process.stdout + process.stderr)
                            result = json.loads(process.stdout)
                            self.assertEqual(result['status'], 'invalid')
                            self.assertIn('NumPy', result['error'])

    def test_budget_and_empty_groups(self):
        calls = []
        reg = ControllerRegistry()
        def decode(x):
            calls.append(len(x))
            return x
        reg.register('d', batch=decode, version='7')
        for prefix, expected, completed in (('', [1], 1), ('X 3\n', [], 4)):
            calls.clear()
            circuit = parse_circuit(prefix+'M 3\nDETECTOR rec[-1]\nPOSTSELECT det[0]\n'
                                    'H 0\nM 0\nDETECTOR rec[-1]\nCONTROL[d] det[1] -> ctrl[0]\n'
                                    'CX ctrl[0] 1', controllers=reg)
            result = run(circuit, task={'outputs': [1]}, shots=4, options={'max_queries': 1},
                         weight_diagnostics_shots=0)
            self.assertEqual(result['completed'], completed)
            self.assertEqual(calls, expected)
            if expected:
                self.assertEqual(result['failures'][0]['type'], 'ResourceLimit')
            else:
                self.assertEqual(result['resources']['queries'], 0)

    def test_factory_and_mixed_order(self):
        factory.calls = []
        reg = load_controllers({'bindings': {'a': {'version': '1', 'batch_factory': __name__+':factory',
                                                   'config': {'flip': 1}}}})
        calls = []
        def scalar(bits, config):
            calls.append(bits)
            return bits
        reg.register('b', scalar, version='1')
        circuit = parse_circuit('M 0\nDETECTOR rec[-1]\nCONTROL[a] det[0] -> ctrl[0]\n'
                                'CONTROL[b] ctrl[0] -> ctrl[1]\nCX ctrl[1] 1', controllers=reg)
        plan = compile_circuit(circuit, task={'outputs': [1]})
        for _ in range(2):
            self.assertEqual(run(plan, shots=3)['completed'], 3)
        self.assertEqual(calls, [(1,)]*6)
        self.assertEqual(factory.calls, [{'flip': 1}])
