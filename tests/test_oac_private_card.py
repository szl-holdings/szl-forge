# SPDX-License-Identifier: Apache-2.0
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace as Record
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import oac_private_card as card


class CardReview(unittest.TestCase):
    def setUp(self):
        self.client = dict(version=card.hub.REVIEWED_HUB_CLIENT, api=Mock(), read_file=Mock(),
                           operation_factory=dict)
        self.api = self.client['api']
        self.api.get_repo_discussions.return_value = []
        self.item = Record(id=card.TARGET, private=True, sha=card.OBSERVED_PARENT)
        self.api.repo_info.return_value = self.item
        self.api.create_commit.return_value = Record(oid='c'*40, pr_url='private fixture')
        self.live = {path: b'fixture' for path in card.PROFILE.files}
        self.staged = dict(self.live, **{'README.md': b'proposed'})
        self.evidence = json.loads((ROOT / 'docs/oac-v1-card-parent-2026-12-20.json').read_text())
        for row in self.evidence['files']:
            data = self.live if row['kind'] == 'live' else self.staged
            row.update(card.hub.evidence_for(data)[row['path']])
        self.listing = sorted(self.evidence['live_inventory'])
        for p in (patch.object(card.hub, 'assert_current_main'),
                  patch.object(card, 'approved', return_value=(self.staged, self.evidence)),
                  patch.object(card.hub, 'hub_snapshot', side_effect=[
                      (self.listing, self.live), (self.listing, copy.deepcopy(self.staged))])):
            p.start()
            self.addCleanup(p.stop)

    def run_review(self):
        return card.review(self.client, 'a'*40, create=True)

    def test_inspect(self):
        self.assertEqual(card.review(self.client, 'a'*40), 'INSPECTED')
        self.api.create_commit.assert_not_called()

    def test_review_only_and_pinned(self):
        self.assertEqual(self.run_review(), 'PRIVATE_REVIEW_VERIFIED')
        self.api.create_commit.assert_called_once()
        call = self.api.create_commit.call_args.kwargs
        self.assertIs(call['create_pr'], True)
        self.assertEqual(call['repo_id'], card.TARGET)
        self.assertEqual(call['parent_commit'], card.OBSERVED_PARENT)
        self.assertEqual(call['operations'], [dict(path_in_repo='README.md', path_or_fileobj=b'proposed')])
        self.api.merge_pull_request.assert_not_called()

    def test_wrong_visibility(self):
        for value in (False, None, 1):
            self.item.private = value
            with self.assertRaises(ValueError):
                self.run_review()
        self.api.create_commit.assert_not_called()

    def test_existing_review(self):
        self.api.get_repo_discussions.return_value = [Record(status='draft', title='fixture')]
        with self.assertRaises(ValueError):
            self.run_review()
        self.api.create_commit.assert_not_called()

    def test_card_drift(self):
        self.live['README.md'] = b'unreviewed'
        with self.assertRaises(card.hub.PublicationRefused):
            self.run_review()
        self.api.create_commit.assert_not_called()

    def test_moved_before_proposal(self):
        moved = copy.copy(self.item)
        moved.sha = 'b'*40
        self.api.repo_info.side_effect = [self.item, self.item, moved]
        with self.assertRaises(ValueError):
            self.run_review()
        self.api.create_commit.assert_not_called()

    def draft(self):
        return Record(status='draft', title=card.TITLE, repo_id=card.TARGET, repo_type='model',
                      is_pull_request=True, num=42, git_reference='refs/pr/42')

    def test_missing_draft_never_creates_one(self):
        status = card.review(self.client, 'a'*40, audit=True)
        self.assertEqual(status, 'NO_MATCHING_PROPOSAL_OBSERVED')
        self.api.create_commit.assert_not_called()

    def test_read_only_verifies_child_and_parent(self):
        self.api.get_repo_discussions.return_value = [self.draft()]
        child = Record(id=card.TARGET, private=True, sha='d'*40)
        self.api.repo_info.side_effect = [self.item, self.item, child, child, self.item]
        status = card.review(self.client, 'a'*40, audit=True)
        self.assertEqual(status, 'PRIVATE_REVIEW_VERIFIED')
        self.api.create_commit.assert_not_called()

    def test_different_review(self):
        draft = self.draft()
        draft.title = 'another review'
        self.api.get_repo_discussions.return_value = [draft]
        self.assertEqual(card.review(self.client, 'a'*40, audit=True), 'OTHER_ACTIVE_REVIEW')
        self.api.create_commit.assert_not_called()

    def test_duplicate_refusal(self):
        self.api.get_repo_discussions.return_value = [self.draft(), self.draft()]
        with self.assertRaises(ValueError):
            card.review(self.client, 'a'*40, audit=True)
        self.api.create_commit.assert_not_called()

    def test_no_shared_action(self):
        with self.assertRaises(ValueError):
            card.review(self.client, 'a'*40, audit=True, create=True)
        self.api.create_commit.assert_not_called()

    def test_bad_readback(self):
        with patch.object(card.hub, 'hub_snapshot', return_value=(self.listing, self.live)):
            with self.assertRaises(ValueError):
                self.run_review()
        self.api.create_commit.assert_called_once()


if __name__ == '__main__':
    unittest.main()
