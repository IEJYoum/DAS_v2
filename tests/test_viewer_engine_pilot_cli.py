import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from viewer import pilot


class PilotCliTests(unittest.TestCase):
    def test_review_worker_malformed_requests_fail_without_private_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);request=root/'request.json'
            for payload in (None,[],{}, {'commands':None}):
                request.write_text(json.dumps(payload));out=io.StringIO()
                with patch('sys.stdout',out):
                    status=pilot.main(['--bundle',str(root),'--store',str(root/'store'),'--out',str(root/'result.json'),'--request',str(request),'--review-agent'])
                self.assertEqual(status,1);summary=json.loads(out.getvalue());self.assertEqual(summary['captures'],{});self.assertEqual(summary['commands'],[])

    def test_transcript_capture_hash_is_independent_of_path_platform(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'transcript.json';digest='a'*64
            transcript={'entries':[{'n':1,'name':'view.capture','summary':{'capture':'shot'}}],'missing':[]}
            state={'history':[{'n':1,'ok':True,'result':{'path':'Z:\\old\\captures\\'+digest+'.png'}}],'committed':[],'pending':[]}
            pilot.write_transcript(path,transcript,state,[])
            self.assertEqual(json.loads(path.read_text())['entries'][0]['summary']['sha256'],digest)

    def test_bom_request_and_summary_do_not_print_snapshot_or_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);request=root/'request.json';out=root/'result.json'
            payload={'contract':'dasv.pilot','version':1,'commands':[]}
            request.write_text(json.dumps(payload),encoding='utf-8-sig')
            result={'ok':True,'commands':[{'name':'columns.count','operation':'count','ok':True,'args':{'large':'not for stdout'},'result':{'total':3}}],
                    'snapshot':{'large':'durable evidence'},'inspect':{},'read':{}}
            stdout=io.StringIO()
            with patch.object(pilot,'execute',return_value=result) as execute,patch('sys.stdout',stdout):
                status=pilot.main(['--bundle',str(root),'--store',str(root/'store'),'--request',str(request),'--out',str(out),'--summary'])
            self.assertEqual(status,0);self.assertEqual(execute.call_args.args[0],payload)
            summary=json.loads(stdout.getvalue());self.assertEqual(summary['commands'][0]['result']['total'],3)
            self.assertNotIn('snapshot',summary);self.assertNotIn('args',summary['commands'][0])
            self.assertEqual(json.loads(out.read_text())['snapshot'],result['snapshot'])
