import subprocess
import unittest
from unittest import mock

from viewer.browser import run_html


class TransportTests(unittest.TestCase):
    def test_output_uses_files_not_inherited_pipe_eof_and_has_strict_results(self):
        def launch(command, **kwargs):
            self.assertNotEqual(kwargs["stdout"], subprocess.PIPE)
            self.assertNotEqual(kwargs["stderr"], subprocess.PIPE)
            self.assertNotIn("--allow-file-access-from-files", command)
            kwargs["stdout"].write(b'<pre id="RESULT">{&quot;ok&quot;:true}</pre>')
            kwargs["stdout"].flush()
            return mock.Mock(returncode=0, poll=mock.Mock(return_value=0))
        with mock.patch("viewer.browser.find_browser", return_value="browser"), mock.patch("viewer.browser.subprocess.Popen", side_effect=launch):
            self.assertEqual(run_html(__file__, "RESULT"), {"ok":True})

    def test_timeout_is_not_a_retry_and_reports_the_exit_seam(self):
        process = mock.Mock(returncode=None, poll=mock.Mock(return_value=None))
        with mock.patch("viewer.browser.find_browser", return_value="browser"), mock.patch("viewer.browser.subprocess.Popen", return_value=process) as launch:
            with self.assertRaisesRegex(RuntimeError, '"phase": "result"'):
                run_html(__file__, "RESULT", timeout=0.01)
        self.assertEqual(launch.call_count, 1)
        process.kill.assert_called_once()

    def test_nonzero_exit_does_not_claim_a_successful_result(self):
        def launch(command, **kwargs):
            kwargs["stdout"].write(b'<pre id="RESULT">{}</pre>')
            kwargs["stdout"].flush()
            return mock.Mock(returncode=9, poll=mock.Mock(return_value=9))
        with mock.patch("viewer.browser.find_browser", return_value="browser"), mock.patch("viewer.browser.subprocess.Popen", side_effect=launch):
            with self.assertRaisesRegex(RuntimeError, '"returncode": 9'):
                run_html(__file__, "RESULT")

    def test_exit_without_marker_fails_without_waiting_for_timeout(self):
        process = mock.Mock(returncode=0, poll=mock.Mock(return_value=0))
        with mock.patch("viewer.browser.find_browser", return_value="browser"), mock.patch("viewer.browser.subprocess.Popen", return_value=process):
            with self.assertRaisesRegex(RuntimeError, '"output_bytes": 0'):
                run_html(__file__, "RESULT")

    def test_complete_result_does_not_wait_for_background_browser_lifetime(self):
        process = mock.Mock(returncode=None, poll=mock.Mock(return_value=None))
        process.wait.side_effect = [subprocess.TimeoutExpired("browser", 2), None]
        def launch(command, **kwargs):
            kwargs["stdout"].write(b'<pre id="RESULT">{}</pre>')
            kwargs["stdout"].flush()
            return process
        diagnostics = {}
        with mock.patch("viewer.browser.find_browser", return_value="browser"), mock.patch("viewer.browser.subprocess.Popen", side_effect=launch) as launch_mock:
            self.assertEqual(run_html(__file__, "RESULT", diagnostics=diagnostics), {})
        self.assertEqual(launch_mock.call_count, 1)
        self.assertTrue(diagnostics["terminated_after_result"])
        self.assertEqual(diagnostics["phase"], "complete")
        process.kill.assert_called_once()


if __name__ == "__main__":
    unittest.main()
