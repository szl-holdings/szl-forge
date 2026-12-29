# SPDX-License-Identifier: Apache-2.0
"""Prepare one private v1 Hub review. Never commit to the model's main branch."""
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import publish_oac_hub as hub
from tools.observe_oac_private import PROFILE, OBSERVED_PARENT
from scripts.check_estate_visibility import load_policy

REPO = hub.SOURCE_REPOSITORY
TARGET = PROFILE.repo_id
REF = REPO + '/.github/workflows/oac-private-card.yml@refs/heads/main'
TITLE = 'Review OAC v1 card from Forge ' + OBSERVED_PARENT[:12]


def require(ok):
    if not ok:
        raise ValueError('private card refused')


def confirm(api):
    item = api.repo_info(TARGET, repo_type='model', revision='main')
    require(item.id == TARGET and item.private is True
            and hub.check_identity_dry_run(item, PROFILE) == OBSERVED_PARENT)


def approved(source):
    allowed, pending = load_policy(json.loads(
        (ROOT / 'publishing/estate-visibility-policy.json').read_text(encoding='utf-8')))
    require('model/' + TARGET in pending and 'model/' + TARGET not in allowed)
    evidence = hub.release_evidence(PROFILE, source)
    require(evidence['reviewed_parent'] == OBSERVED_PARENT)
    staged = hub.staged_package(PROFILE, source)
    require(hub.staged_package(PROFILE, evidence['source_revision']) == staged)
    return staged, evidence


def review(client, source, *, create=False):
    api = client['api']
    require(client['version'] == hub.REVIEWED_HUB_CLIENT)
    hub.assert_current_main(source)
    staged, evidence = approved(source)
    confirm(api)
    listing, before = hub.hub_snapshot(api, PROFILE, OBSERVED_PARENT, client['read_file'])
    report = dict(parent_revision=OBSERVED_PARENT, delta=hub.plan_delta(PROFILE, staged, before),
                  staged=hub.evidence_for(staged), hub_before=hub.evidence_for(before),
                  hub_files=listing)
    hub.assert_card_evidence(PROFILE, report['staged'], report, evidence)
    require(report['delta'] == ['README.md'] and set(before) == PROFILE.files)
    confirm(api)
    if not create:
        return 'INSPECTED'
    # Do not make a second proposal if any earlier review is still open or in draft.
    for item in api.get_repo_discussions(repo_id=TARGET, repo_type='model',
                                         discussion_type='pull_request', discussion_status='all'):
        require(item.status in ('closed', 'merged') and item.title != TITLE)
    api.auth_check(repo_id=TARGET, repo_type='model', write=True)
    operation = client['operation_factory'](path_in_repo='README.md', path_or_fileobj=staged['README.md'])
    hub.assert_current_main(source)
    confirm(api)
    proposal = api.create_commit(repo_id=TARGET, repo_type='model', operations=[operation],
                                 commit_message=TITLE, parent_commit=OBSERVED_PARENT,
                                 create_pr=True)
    confirm(api)
    proposed = hub.require_sha(proposal.oid)
    require(proposed != OBSERVED_PARENT and proposal.pr_url)
    listing_after, contents = hub.hub_snapshot(api, PROFILE, proposed, client['read_file'])
    require(listing_after == listing and contents == staged)
    confirm(api)
    return 'PRIVATE_REVIEW_VERIFIED'


def main():
    env = os.environ
    source = env.get('GITHUB_SHA', '')
    hub.assert_publish_environment(env)
    require(env.get('GITHUB_EVENT_NAME') == 'workflow_dispatch'
            and env.get('GITHUB_REF_PROTECTED') == 'true'
            and env.get('GITHUB_RUN_ATTEMPT') == '1'
            and env.get('GITHUB_WORKFLOW_REF') == REF
            and env.get('REVIEWED_SOURCE') == hub.require_sha(source)
            and env.get('REVIEWED_PARENT') == OBSERVED_PARENT)
    mode = env.get('ACTION')
    require(mode in ('inspect', 'propose'))
    if mode == 'inspect':
        token = env.pop('OAC_V1_READ_TOKEN', '')
        require(token.strip())
    else:
        from tools.acquire_hf_publisher_token import select_credential
        token, _, _ = select_credential(resource=None, target_repo=TARGET, target_type='model',
                                         allow_create=False, environment=env)
    with tempfile.TemporaryDirectory() as tmp:
        status = review(hub.hub_clients(token, Path(tmp)), source, create=mode == 'propose')
    print(json.dumps(dict(status=status, main_updated=False, publication_authorized=False)))


if __name__ == '__main__':
    try:
        main()
    except (Exception, SystemExit):
        raise SystemExit('Review incomplete. Inspect private Hub state before any new attempt.') from None
