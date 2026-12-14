"""No native execution: prove owned process-group cleanup on success/timeout."""
import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from inference import minicpm5_matched as m


class CleanupTests(unittest.TestCase):
    """The contract is "the whole tree is terminated", not "killpg was called".

    The previous form patched os.killpg, which does not exist on Windows, so the
    tests failed there before any assertion ran. Asserting the session contract
    keeps one test body valid on every platform; the mechanism itself is covered
    by tests/test_process_session.py.
    """

    def test_normal_child_exit_still_cleans_native_group(self):
        with patch.object(m, 'ProcessSession') as session_type:
            session = session_type.return_value.__enter__.return_value
            session.wait.return_value = 2
            self.assertEqual(m.execute_child(['fixture'], 10), 2)
            self.assertEqual(session_type.call_args.args[0], ['fixture'])
            session.terminate_tree.assert_called_once()

    def test_timeout_cleans_entire_group_and_is_not_a_success(self):
        with patch.object(m, 'ProcessSession') as session_type:
            session = session_type.return_value.__enter__.return_value
            session.wait.side_effect = subprocess.TimeoutExpired('fixture', 10)
            with self.assertRaises(subprocess.TimeoutExpired):
                m.execute_child(['fixture'], 10)
            session.terminate_tree.assert_called_once()

    def test_preflight_never_reaches_process_or_network_for_bad_source(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(m, 'execute_child') as execute:
            output = Path(directory) / 'record.json'
            output.write_text('{"status":"EXECUTED"}')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(m.run('main', output), 1)
            execute.assert_not_called()
            self.assertIn('INCOMPLETE', output.read_text())


if __name__ == '__main__':
    unittest.main()
