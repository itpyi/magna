"""Bind a maintainer's macOS test report to a specific PR, merge and runner shortage."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import Request, urlopen

REPO = 'Qosmos-Technology/magna'
MAC_JOB = 'macOS (installed wheel and source)'
NO_RUNNER = 'The job was not acquired by Runner of type hosted even after multiple attempts'
ENVIRONMENT = 'macos-verification'
SUITES = [('Wheel', '3.12'), ('Source', '3.11'), ('Source', '3.14')]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def api(path):
    headers = {}
    if os.environ.get('GITHUB_ACTIONS') == 'true':
        headers['Authorization'] = 'Bearer ' + os.environ['GH_TOKEN']
    request = Request(f'https://api.github.com/repos/{REPO}/{path}', headers=headers)
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def shortage(run, jobs):
    candidates = [j for j in jobs if j['name'] == MAC_JOB]
    require(len(candidates) == 1, 'Expected one hosted macOS job')
    job = candidates[0]
    require(job['run_id'] == run['id'] and job['run_attempt'] == run['run_attempt']
            and job['head_sha'] == run['head_sha'] and job['labels'] == ['macos-latest']
            and job['status'] == 'completed' and job['conclusion'] == 'cancelled'
            and job['runner_id'] == 0 and job['runner_name'] == '' and job['steps'] == []
            and job['created_at'] <= job['completed_at'], 'No fresh unassigned macOS job')
    annotations = api(f"check-runs/{job['id']}/annotations")
    failures = [a['message'] for a in annotations if a['annotation_level'] == 'failure']
    require(failures == [NO_RUNNER], 'Missing explicit runner acquisition failure')
    return job['id']


def revision(number, ci=False):
    pr = api(f'pulls/{number}')
    head, merge = pr['head']['sha'], pr['merge_commit_sha']
    require(pr['state'] == 'open' and pr['base']['ref'] == 'main' and merge, 'No current PR merge')
    if ci:
        run = api('actions/runs/' + os.environ['GITHUB_RUN_ID'])
        require(run['id'] == int(os.environ['GITHUB_RUN_ID'])
                and run['run_attempt'] == int(os.environ['GITHUB_RUN_ATTEMPT'])
                and merge == os.environ['GITHUB_SHA'], 'Stale attempt or merge')
    else:
        runs = api(f'actions/workflows/tests.yml/runs?event=pull_request&head_sha={head}')
        run = next((r for r in runs['workflow_runs']
                    if r['head_repository']['id'] == pr['head']['repo']['id']
                    and r['head_branch'] == pr['head']['ref']), None)
        require(run, 'No Tests run found for the current PR head')
    require(run['conclusion'] != 'cancelled' and run['event'] == 'pull_request' and run['path'] == '.github/workflows/tests.yml'
            and run['head_sha'] == head and run['head_repository']['id'] == pr['head']['repo']['id']
            and run['head_branch'] == pr['head']['ref'], 'Workflow does not match the PR')
    rid, attempt = run['id'], run['run_attempt']
    jobs = api(f'actions/runs/{rid}/attempts/{attempt}/jobs?per_page=100')['jobs']
    job = shortage(run, jobs)
    return dict(pr=number, head=head, merge=merge, run=rid, attempt=attempt, job=job)


def header(rev):
    return (f"### Local macOS verification for #{rev['pr']}\n\n"
            f"- PR head `{rev['head']}`\n"
            f"- Tested merge `{rev['merge']}`\n"
            f"- [Hosted job, attempt {rev['attempt']}](https://github.com/{REPO}/actions/runs/"
            f"{rev['run']}/job/{rev['job']})")


def counts(log):
    match = re.search(r'^Ran (\d+) tests? in [\d.]+s\s+OK(?: \(skipped=(\d+)\))?\s*\Z', log, re.M)
    require(match, 'Missing passing unittest result')
    total, skipped = (int(n or 0) for n in match.groups())
    require(0 <= skipped < total, 'No tests ran')
    return total, skipped


def report():
    rev = json.loads(Path('revision.json').read_text())
    lines = [header(rev), '', subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip()
             + ' · arm64 · macOS ' + subprocess.check_output(['sw_vers', '-productVersion'], text=True).strip()
             + ' · ' + subprocess.check_output(['clang++', '--version'], text=True).splitlines()[0],
             '', '| Suite | Python | Run | Skipped | Result |', '|---|---|---|---|---|']
    reasons = set()
    for suite, minor in SUITES:
        version = Path(minor + '.python').read_text().strip()
        log = Path(minor + '.log').read_text(errors='replace')
        total, skips = counts(log)
        reasons.update(re.findall(r'\.\.\. skipped (.+)$', log, re.M))
        lines.append(f'| {suite} | {version} | {total} | {skips} | PASS |')
    lines += ['', 'Skip reasons', *['- ' + reason for reason in sorted(reasons) or ['None']],
              '', 'Reproduce with the trusted helper', '', '```sh',
              f"./scripts/check_macos.sh --pr {rev['pr']}", '```', '', '**Result: PASS**']
    require(rev == revision(rev['pr']), 'PR or workflow attempt changed during testing')
    body = '\n'.join(lines)
    check_report(body, rev)
    print(body)


def check_report(body, rev):
    text = body.replace('\r\n', '\n').strip()
    require(text.startswith(header(rev) + '\n') and text.endswith('\n**Result: PASS**'),
            'Report is missing or for a different revision')
    require(' · arm64 · macOS ' in text and '\nSkip reasons\n' in text
            and f"./scripts/check_macos.sh --pr {rev['pr']}\n" in text, 'Incomplete report')
    rows = [line for line in text.splitlines() if line.startswith(('| Wheel ', '| Source '))]
    require(len(rows) == len(SUITES), 'Incomplete suite list')
    for row, (suite, minor) in zip(rows, SUITES):
        match = re.fullmatch(rf'\| {suite} \| {re.escape(minor)}\.\d+ \| (\d+) \| (\d+) \| PASS \|', row)
        require(match and int(match[1]) > int(match[2]), f'Missing passing {suite} {minor} result')


def approved_report(rev):
    reviews = api(f"actions/runs/{rev['run']}/approvals")
    approvers = {review['user']['id'] for review in reviews
                 if review['state'] == 'approved'
                 and any(e['name'] == ENVIRONMENT for e in review['environments'])}
    require(approvers, 'No environment approval recorded')
    # A report must be posted by the maintainer who approved the environment.
    page = 1
    while True:
        comments = api(f"issues/{rev['pr']}/comments?per_page=100&page={page}")
        for comment in comments:
            body = comment['body'].replace('\r\n', '\n').strip()
            if comment['user']['id'] in approvers and body.startswith(header(rev)):
                check_report(body, rev)
                return comment['html_url']
        require(len(comments) == 100, 'No matching report from the approving maintainer')
        page += 1


def workflow(action):
    rev = revision(int(os.environ['PR_NUMBER']), ci=True)
    if action == 'request':
        message = (f"Run `./scripts/check_macos.sh --pr {rev['pr']}` on an isolated Mac. "
                   "Post the passing report on the PR before approving macos-verification.")
    else:
        message = f"Verified locally. [Maintainer report]({approved_report(rev)})"
    with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as summary:
        print(header(rev), message, sep='\n\n', file=summary)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        print(json.dumps(revision(int(sys.argv[2]))))
    elif sys.argv[1] == 'report':
        report()
    elif sys.argv[1] in ('request', 'confirm'):
        workflow(sys.argv[1])
    else:
        sys.exit('Expected prepare, report, request or confirm')
