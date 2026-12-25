"""The local route needs a fresh acquisition failure, a full report and team approval."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import macos_verification as mac


class TestWorkflowConcurrency(unittest.TestCase):
    def test_waiting_approval_does_not_hold_the_next_pr_run(self):
        workflow = Path(__file__).resolve().parents[2] / '.github/workflows/tests.yml'
        header, jobs = workflow.read_text().split('\njobs:\n')
        self.assertIn("group: tests-${{ github.event_name == 'pull_request' && github.run_id || github.ref }}", header)

        # A new push cancels only its own PR's matching test, including the Python version.
        for job, key in [('source', 'source-${{ matrix.python }}'), ('wheel', 'wheel'), ('macos', 'macos')]:
            with self.subTest(job=job):
                block = jobs.split(f'  {job}:\n', 1)[1].split('    steps:', 1)[0]
                self.assertIn('group: tests-' + key + '-${{ github.ref }}\n', block)
                self.assertIn('cancel-in-progress: true', block)


class MacVerificationTests(unittest.TestCase):
    def setUp(self):
        # A fork run may have an empty pull_requests array.
        self.pr = dict(state='open', merge_commit_sha='merge', base=dict(ref='main'),
                       head=dict(sha='head', ref='feature', repo=dict(id=2)))
        self.run = dict(id=12, run_attempt=2, conclusion=None, path='.github/workflows/tests.yml', event='pull_request',
                        head_sha='head', head_repository=dict(id=2), head_branch='feature', pull_requests=[])
        self.job = dict(id=42, name=mac.MAC_JOB, run_id=12, run_attempt=2, head_sha='head',
                        labels=['macos-latest'], status='completed', conclusion='cancelled',
                        runner_id=0, runner_name='', steps=[], created_at='10:00', completed_at='10:15')
        self.notes = [dict(annotation_level='failure', message=mac.NO_RUNNER)]
        self.reviews = [dict(state='approved', user=dict(id=7), environments=[dict(name=mac.ENVIRONMENT)])]
        self.comments = []
        data = {
            'pulls/8': self.pr,
            'actions/workflows/tests.yml/runs?event=pull_request&head_sha=head': dict(workflow_runs=[self.run]),
            'actions/runs/12': self.run,
            'actions/runs/12/attempts/2/jobs?per_page=100': dict(jobs=[self.job]),
            'check-runs/42/annotations': self.notes,
            'actions/runs/12/approvals': self.reviews,
            'issues/8/comments?per_page=100&page=1': self.comments,
        }
        self.enterContext(patch.object(mac, 'api', side_effect=data.__getitem__))
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.summary = self.temp / 'summary'
        self.enterContext(patch.dict(os.environ, GITHUB_RUN_ID='12', GITHUB_RUN_ATTEMPT='2',
                                     GITHUB_SHA='merge', PR_NUMBER='8', GITHUB_STEP_SUMMARY=str(self.summary)))

    def test_fork_report_round_trip(self):
        mac.workflow('request')
        self.assertIn('--pr 8', self.summary.read_text())
        with contextlib.chdir(self.temp):
            Path('revision.json').write_text(json.dumps(mac.revision(8)))
            for v in ('3.11', '3.12', '3.14'):
                Path(v + '.python').write_text(v + '.1')
                Path(v + '.log').write_text("gpu ... skipped 'no GPU'\nRan 5 tests in 1.1s\n\nOK (skipped=1)\n")
            report = io.StringIO()
            with patch.object(mac.subprocess, 'check_output', return_value='machine'), contextlib.redirect_stdout(report):
                mac.report()
        body = report.getvalue()
        self.assertIn('no GPU', body)
        self.assertIn('/runs/12/job/42', body)
        self.comments.append(dict(user=dict(id=7), body=body.replace('\n', '\r\n'), html_url='report-link'))
        mac.workflow('confirm')
        self.assertIn('report-link', self.summary.read_text())
        for original, changed in [('merge`', 'other`'), ('head`', 'other`'), ('attempt 2', 'attempt 1'),
                                  ('arm64', 'x86_64'), ('job/42', 'job/41'), ('3.14.1', '3.12.1'), ('| Wheel', '| Lost'),
                                  ('5 | 1', '5 | 5'), ('| PASS', '| FAIL'), ('Result: PASS', 'Result: FAIL')]:
            self.comments[0]['body'] = body.replace(original, changed)
            with self.subTest(original=original), self.assertRaises(ValueError):
                mac.workflow('confirm')

    def test_executed_or_stale_job_cannot_qualify(self):
        for field, value in [('conclusion', 'failure'), ('conclusion', 'timed_out'), ('conclusion', 'success'),
                             ('status', 'queued'), ('steps', [{}]), ('runner_id', 77), ('runner_name', 'Mac'),
                             ('completed_at', '09:00'), ('run_attempt', 1), ('run_id', 11), ('head_sha', 'old'),
                             ('labels', ['ubuntu-latest'])]:
            with self.subTest(field=field), patch.dict(self.job, {field: value}), self.assertRaises(ValueError):
                mac.workflow('request')
        for message in ('Cancelled manually', 'Canceling since a higher priority waiting request exists', ''):
            self.notes[0]['message'] = message
            with self.assertRaises(ValueError):
                mac.workflow('request')
        self.notes.clear()
        with self.assertRaises(ValueError):
            mac.workflow('request')
        self.assertFalse(self.summary.exists())

    def test_new_push_or_changed_merge_invalidates_approval(self):
        for env in [dict(GITHUB_SHA='old'), dict(GITHUB_RUN_ATTEMPT='1')]:
            with patch.dict(os.environ, env), self.assertRaises(ValueError):
                mac.workflow('confirm')
        for change in [dict(conclusion='cancelled'), dict(head_sha='old'), dict(head_repository=dict(id=9)), dict(event='push')]:
            with patch.dict(self.run, change), self.assertRaises(ValueError):
                mac.workflow('request')

    def test_approval_alone_or_untrusted_comment_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, 'matching report'):
            mac.workflow('confirm')
        self.comments.append(dict(user=dict(id=8), body=mac.header(mac.revision(8))))
        with self.assertRaisesRegex(ValueError, 'matching report'):
            mac.workflow('confirm')
        for change in [dict(state='rejected'), dict(environments=[dict(name='github-pages')])]:
            with patch.dict(self.reviews[0], change), self.assertRaisesRegex(ValueError, 'environment approval'):
                mac.workflow('confirm')
        self.reviews.clear()
        with self.assertRaises(ValueError):
            mac.workflow('confirm')

    def test_unittest_must_finish_and_run_tests(self):
        self.assertEqual(mac.counts('Ran 13 tests in 1.3s\n\nOK\n'), (13, 0))
        for log in ['', 'Ran 0 tests in 0s\nOK', 'Ran 3 tests in 1s\nOK (skipped=3)',
                    'Ran 2 tests in 3s\nFAILED (errors=1)', 'Ran 1 test in 1s\nOK\nlate failure']:
            with self.assertRaises(ValueError):
                mac.counts(log)
