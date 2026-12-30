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


def review_state(api, read_file, staged, listing):
    # A private draft may not be visible to the separate model reader.
    matches = []
    other_open = False
    for item in api.get_repo_discussions(repo_id=TARGET, repo_type='model',
                                         discussion_type='pull_request', discussion_status='all'):
        require(item.repo_id == TARGET and item.repo_type == 'model' and item.is_pull_request is True)
        if item.title == TITLE:
            matches.append(item)
        elif item.status not in ('closed', 'merged'):
            other_open = True
    if not matches:
        confirm(api)
        return 'OTHER_ACTIVE_REVIEW' if other_open else 'NO_MATCHING_PROPOSAL_OBSERVED'
    require(len(matches) == 1)
    item = matches[0]
    if item.status not in ('draft', 'open'):
        confirm(api)
        return 'PRIOR_REVIEW_CLOSED'
    require(type(item.num) is int and item.num > 0 and item.git_reference == f'refs/pr/{item.num}')

    def child():
        info = api.repo_info(TARGET, repo_type='model', revision=item.git_reference)
        require(info.id == TARGET and info.private is True and info.sha != OBSERVED_PARENT)
        return hub.require_sha(info.sha)

    head = child()
    inventory, contents = hub.hub_snapshot(api, PROFILE, head, read_file)
    require(listing == inventory and contents == staged and child() == head)
    confirm(api)
    return 'PRIVATE_REVIEW_VERIFIED'


def review(client, source, *, create=False, audit=False, progress=None):
    require(not (create and audit))
    if progress is None:
        progress = {}
    progress['phase'] = 'verify_snapshot'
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
    if audit:
        progress['phase'] = 'read_reviews'
        return review_state(api, client['read_file'], staged, listing)
    if not create:
        return 'INSPECTED'
    progress['phase'] = 'list_existing'
    # Do not make a second proposal if any earlier review is still open or in draft.
    for item in api.get_repo_discussions(repo_id=TARGET, repo_type='model',
                                         discussion_type='pull_request', discussion_status='all'):
        require(item.status in ('closed', 'merged') and item.title != TITLE)
    progress['phase'] = 'validate_target'
    api.auth_check(repo_id=TARGET, repo_type='model', write=True)
    operation = client['operation_factory'](path_in_repo='README.md', path_or_fileobj=staged['README.md'])
    hub.assert_current_main(source)
    confirm(api)
    progress['phase'] = 'create_draft'
    proposal = api.create_commit(repo_id=TARGET, repo_type='model', operations=[operation],
                                 commit_message=TITLE, parent_commit=OBSERVED_PARENT,
                                 create_pr=True)
    progress['phase'] = 'verify_proposal'
    confirm(api)
    proposed = hub.require_sha(proposal.oid)
    require(proposed != OBSERVED_PARENT and proposal.pr_url)
    listing_after, contents = hub.hub_snapshot(api, PROFILE, proposed, client['read_file'])
    require(listing_after == listing and contents == staged)
    confirm(api)
    return 'PRIVATE_REVIEW_VERIFIED'


def main(progress):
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
    require(mode in ('inspect', 'propose', 'status'))
    progress['phase'] = 'select_identity'
    if mode == 'inspect':
        token = env.pop('OAC_V1_READ_TOKEN', '')
        require(token.strip())
    else:
        from tools.acquire_hf_publisher_token import select_credential
        token, _, _ = select_credential(resource=None, target_repo=TARGET, target_type='model',
                                         allow_create=False, environment=env)
    with tempfile.TemporaryDirectory() as tmp:
        status = review(hub.hub_clients(token, Path(tmp)), source, create=mode == 'propose',
                        audit=mode == 'status', progress=progress)
    print(json.dumps(dict(status=status, main_updated=False, publication_authorized=False)))


if __name__ == '__main__':
    progress = {'phase': 'validate_dispatch'}
    try:
        main(progress)
    except (Exception, SystemExit) as error:
        status = getattr(getattr(error, 'response', None), 'status_code', None)
        diagnostic = dict(progress, status='INCOMPLETE', main_updated=False)
        if type(status) is int and 400 <= status <= 599:
            diagnostic['http_status'] = status
        print(json.dumps(diagnostic, sort_keys=True))
        raise SystemExit('Review incomplete. Inspect private Hub state before any new attempt.') from None
