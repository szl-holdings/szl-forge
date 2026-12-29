# SPDX-License-Identifier: Apache-2.0
"""Single existing Docker Space containment in the Forge visibility writer."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import generate_estate_manifest as estate
from tools import enforce_hf_visibility_bulk as writer

TARGET = 'SZLHOLDINGS/oac-system-health-lab'
KEY = 'space/' + TARGET
PARENT = 'bcd464e8d7d9bf5dcd1125c954771f53a4038c67'
POLICY = 'b1baf976f40f0fda7232a782b0bf5f926e787ae8'
REPO = 'szl-holdings/szl-forge'
WORKFLOW = REPO + '/.github/workflows/oac-containment.yml@refs/heads/main'
V1 = 'model/SZLHOLDINGS/oac-system-health-v1'


def require(ok):
    if not ok:
        raise ValueError("containment refused")


def guard(env, head):
    sha = env.get('GITHUB_SHA', '')
    require(env.get('GITHUB_REPOSITORY') == REPO and env.get('GITHUB_REF') == 'refs/heads/main'
            and env.get('GITHUB_EVENT_NAME') == 'workflow_dispatch'
            and env.get('GITHUB_REF_PROTECTED') == 'true'
            and env.get('GITHUB_WORKFLOW_REF') == WORKFLOW
            and env.get('GITHUB_RUN_ATTEMPT') == '1'
            and env.get('REVIEWED_SOURCE') == sha == head and re.fullmatch('[a-f0-9]{40}', sha)
            and env.get('REVIEWED_PARENT') == PARENT
            and env.get('ACTION') in ('inspect', 'contain')
            and re.fullmatch('[0-9a-f]{64}', env.get('RECEIPT_CERT_SHA256', '')))


def current():
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    guard(os.environ, revision)
    head = subprocess.check_output(
        ['gh', 'api', 'repos/' + REPO + '/commits/main', '--jq', '.sha'],
        text=True, stderr=subprocess.DEVNULL, timeout=15).strip()
    require(head == revision)


def authorized_target():
    directory = ROOT / 'publishing'
    _, _, assets = writer.load_bundle(
        directory / 'hf-visibility-private-bulk-20261220.json',
        directory / 'hf-visibility-private-rollback-20261220.json', POLICY)
    policy, _ = writer.policy.load_json(directory / 'estate-visibility-policy.json', 'policy')
    allowed, pending = writer.policy.load_policy(policy)
    require(all(k in assets and k in pending and k not in allowed for k in (KEY, V1)))


def observe(token):
    items, coverage = estate.collect_inventory(token)
    data = estate.build_manifest(items, coverage, estate.load_kernel_sources(), authenticated=True)
    rows = writer.rows_by_asset(data, [KEY, V1], expected_private=None)
    require(rows[0]['hub_revision'] == PARENT and rows[1]['private'] is True)
    return writer.snapshot(rows)


def identity(api, private):
    info = api.space_info(TARGET)
    require(info.id == TARGET and info.sdk == 'docker' and info.sha == PARENT
            and info.private is private and info.disabled is False)


def binding(api, token):
    actor = api.whoami().get('name')
    require(isinstance(actor, str) and actor)
    return dict(schema='szl.oac-containment/v1', actor=actor, operator=os.environ['GITHUB_ACTOR'],
                **writer.token_id(token), **writer.binding(), action=os.environ['ACTION'],
                recipient=os.environ['RECEIPT_CERT_SHA256'], policy_commit=POLICY,
                target=KEY, reviewed_parent=PARENT, desired_private=True)


def apply_one(api, token, private):
    # The Hub settings API offers no conditional parent write. Recheck both sides.
    require(type(private) is bool and os.environ.get('ACTION') == 'contain')
    current()
    identity(api, private)
    if not private:
        writer.set_visibility_private(api, token, 'space', TARGET, 'space')
    identity(api, True)
    return 'ALREADY_PRIVATE' if private else 'CHANGED'


def run(phase, directory, api, token):
    require(phase in ('preflight', 'apply', 'final'))
    current()
    authorized_target()
    base = binding(api, token)
    result = dict(base, phase='VERIFY' if phase == 'final' else phase.upper(), status='FAIL')
    try:
        if phase == 'preflight':
            before = observe(token)
            identity(api, before[0]['private'])
            result.update(before=before, would_change=before[0]['private'] is False)
        else:
            require(base['action'] == 'contain')
            pre = writer.read_json(directory / 'hf-visibility-preflight-receipt.json')
            require(pre['phase'] == 'PREFLIGHT' and pre['status'] == 'PASS'
                    and all(pre.get(k) == v for k, v in base.items()))
            result['before'] = pre['before']
            if phase == 'apply':
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(pre['checked_at'])).total_seconds()
                require(0 <= age <= 300 and pre['before'] == observe(token))
                result['result'] = apply_one(api, token, pre['before'][0]['private'])
            else:
                after = observe(token)
                result['after'] = after
                identity(api, True)
                require(after[0]['private'] is True)
                applied = writer.read_json(directory / 'hf-visibility-apply-receipt.json')
                require(applied['phase'] == 'APPLY' and applied['status'] == 'PASS'
                        and all(applied.get(k) == v for k, v in base.items())
                        and applied['before'] == pre['before'])
        result['status'] = 'PASS'
    finally:
        result['checked_at'] = datetime.now(timezone.utc).isoformat()
        writer.write_json_once(directory / ('hf-visibility-' + phase + '-receipt.json'), result)
    print(json.dumps({'phase': phase, 'status': 'PASS', 'target_count': 1,
                      'outcome': result.get('result', 'CHECKED')}))


if __name__ == '__main__':
    try:
        os.umask(0o077)
        credential = writer.token_or_fail('HF_ORG_TOKEN')
        run(sys.argv[1], Path(os.environ['RUNNER_TEMP']), writer.HfApi(token=credential), credential)
    except (Exception, SystemExit):
        raise SystemExit('OAC containment refused. Inspect the sealed evidence before a new run.') from None
