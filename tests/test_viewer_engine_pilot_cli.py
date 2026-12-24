import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from viewer import pilot


class PilotCliTests(unittest.TestCase):
    def test_worker_save_receipts_are_counts_only_and_keep_command_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);request=root/'request.json'
            request.write_text(json.dumps({'contract':'dasv.pilot','version':1,'commands':[]}))
            for status,ok,receipts in [('written',True,[{'status':'written'},{'status':'already_written'}]),
                                       ('unchanged',True,[]),('partial_failure',False,[{'status':'written'},{'status':'failed'}])]:
                with self.subTest(status=status):
                    result={'ok':ok,'commands':[
                        {'name':'review.submit','operation':'submit','ok':True,'result':{'receipts':[]}},
                        {'name':'store.save','operation':'save','ok':ok,'result':{'status':status,'ids':['private-id']*len(receipts),
                         'receipts':[{**r,'id':'private-id','path':'private-path','error':'private-source'} for r in receipts]}},
                        {'name':'review.next','operation':'next','ok':True,'result':{'cases':[],'path':'private-network-path'}}],
                        'captures':{'next':'private-network-path'},'local_captures':{'next':'local.png','not-review':'secret.png'},
                        'snapshot':{'Source':'secret'},'errors':['private-source']}
                    output=io.StringIO()
                    with patch.object(pilot,'execute',return_value=result),patch('sys.stdout',output):
                        code=pilot.main(['--bundle',str(root),'--store',str(root/'store'),'--request',str(request),
                            '--out',str(root/'result.json'),'--review-agent','--local-capture-dir',str(root/'local')])
                    public=json.loads(output.getvalue());self.assertEqual(code,0 if ok else 1)
                    self.assertEqual([c['name'] for c in public['commands']],['review.submit','store.save','review.next'])
                    self.assertEqual(public['commands'][1]['result'],{'status':status,'requested':len(receipts),
                        'written':sum(r['status']!='failed' for r in receipts),'failed':sum(r['status']=='failed' for r in receipts)})
                    self.assertEqual(public['captures'],{'next':'local.png'})
                    for private in ('private-id','private-path','private-source','snapshot','Source','private-network-path','secret.png'):
                        self.assertNotIn(private,output.getvalue())
                    self.assertGreaterEqual(public['timings']['wall_seconds'],0)

    def test_worker_failed_save_does_not_expose_private_error_or_claim_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);request=root/'request.json';request.write_text(json.dumps({'contract':'dasv.pilot','version':1,'commands':[]}))
            result={'ok':False,'commands':[{'name':'store.save','operation':'save','ok':False,'error':'private-source-path'}]}
            output=io.StringIO()
            with patch.object(pilot,'execute',return_value=result),patch('sys.stdout',output):
                code=pilot.main(['--bundle',str(root),'--store',str(root/'store'),'--request',str(request),
                    '--out',str(root/'out.json'),'--review-agent','--local-capture-dir',str(root/'local')])
            public=json.loads(output.getvalue());self.assertEqual(code,1)
            self.assertFalse(public['commands'][0]['ok']);self.assertEqual(public['commands'][0]['result']['status'],'failed')
            self.assertNotIn('private-source-path',output.getvalue())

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
