import json
import time
import unittest
from unittest import mock

from viewer.browser import _rpc,run_html


class TransportTests(unittest.TestCase):
    def test_rpc_ignores_events_and_pins_response_id(self):
        connection=mock.Mock();connection.recv.side_effect=[json.dumps({'method':'event'}),json.dumps({'id':7,'result':{'ok':True}})]
        self.assertEqual(_rpc(connection,7,'Runtime.evaluate',{},time.monotonic()+2),{'ok':True})
        self.assertEqual(json.loads(connection.send.call_args.args[0])['id'],7)

    def test_rpc_does_not_turn_protocol_errors_into_success(self):
        connection=mock.Mock();connection.recv.return_value=json.dumps({'id':1,'error':{'message':'failed'}})
        with self.assertRaisesRegex(RuntimeError,'DevTools command failed'):_rpc(connection,1,'Runtime.evaluate',{},time.monotonic()+2)

    def test_live_result_waits_past_empty_initial_element_without_replaying_commands(self):
        process=mock.Mock(returncode=0,poll=mock.Mock(return_value=0));connection=mock.Mock()
        responses=[{'result':{'value':''}},{'result':{'value':'{"ok":true}'}}]
        with mock.patch('viewer.browser.find_browser',return_value='browser'),mock.patch('viewer.browser.subprocess.Popen',return_value=process) as launch,\
             mock.patch('viewer.browser._connect_page',return_value=connection),mock.patch('viewer.browser._rpc',side_effect=responses) as rpc:
            report={};self.assertEqual(run_html(__file__,'RESULT',diagnostics=report),{'ok':True})
        self.assertEqual(launch.call_count,1);self.assertEqual(rpc.call_count,2);self.assertEqual(report['transport'],'cdp')
        args=launch.call_args.args[0];self.assertNotIn('--allow-file-access-from-files',args);self.assertNotIn('--dump-dom',args)

    def test_actual_work_timeout_is_reported_not_retried(self):
        process=mock.Mock(returncode=0,poll=mock.Mock(return_value=0))
        with mock.patch('viewer.browser.find_browser',return_value='browser'),mock.patch('viewer.browser.subprocess.Popen',return_value=process) as launch,\
             mock.patch('viewer.browser._connect_page',return_value=mock.Mock()),mock.patch('viewer.browser._rpc',return_value={'result':{'value':''}}):
            with self.assertRaisesRegex(RuntimeError,'deadline'):run_html(__file__,'RESULT',timeout=.01)
        self.assertEqual(launch.call_count,1)


if __name__=='__main__':unittest.main()
