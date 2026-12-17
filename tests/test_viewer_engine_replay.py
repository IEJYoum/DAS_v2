"""Transcript recording, headless replay (evaluation) and the browser player (watching)."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import test_viewer_engine_browser as browser_tests
from test_viewer_engine_render import fixture, panel
from viewer.browser import run_html
from viewer.pilot import execute, replay
from viewer.records import load_store

POLYGON = [[0, 0], [2.5, 0], [2.5, 2.5], [0, 2.5]]  # contains the centroid of cell A_1 only


def session_requests():
    view = {**panel(), 'highlight': {'selection': 'roi', 'color': '#ffff00', 'opacity': 0.6},
            'polygon': {'points': POLYGON, 'color': '#ffff00'}}
    first = {'contract': 'dasv.pilot', 'version': 1, 'commands': [
        {'name': 'cells.select', 'operation': 'roi', 'note': 'outline the top-left cell',
         'args': {'scope': ['A'], 'predicate': 'all', 'polygon': POLYGON}},
        {'name': 'cells.select', 'operation': 'peek', 'dryRun': True, 'args': {'scope': ['A'], 'predicate': 'all'}},
        {'name': 'cells.label', 'operation': 'label', 'note': 'call it an aggregate',
         'args': {'column': 'ROI', 'selection': 'roi', 'value': 'aggregate', 'value_type': 'text'}},
        {'name': 'view.set', 'operation': 'show', 'note': 'show the ROI', 'args': {'panels': [view], 'columns': 1}},
        {'name': 'view.capture', 'operation': 'shot', 'args': {'panel': 'all'}},
        {'name': 'store.save', 'operation': 'save', 'args': {}}]}
    second = {'contract': 'dasv.pilot', 'version': 1, 'commands': [
        {'name': 'cells.label', 'operation': 'label', 'note': 'a retry of the same label',
         'args': {'column': 'ROI', 'selection': 'roi', 'value': 'aggregate', 'value_type': 'text'}},
        {'name': 'cells.label', 'operation': 'more', 'args': {'column': 'ROI', 'obs': ['A_2'], 'value': 'rim'}},
        {'name': 'columns.count', 'operation': 'tally', 'args': {'column': 'ROI', 'scope': 'all'}},
        {'name': 'store.save', 'operation': 'save2', 'args': {}},
        {'name': 'cells.forget', 'operation': 'oops', 'note': 'this one fails', 'args': {'selection': 'nope'}}]}
    return first, second


@unittest.skipUnless(browser_tests.BROWSER, 'Chromium is required for replay tests')
class ReplayTests(unittest.TestCase):
    def record(self, root):
        bundle, _ = fixture(root)
        first, second = session_requests()
        kwargs = dict(bundle=bundle['out'], session_path=root / 'session.json', capture_dir=root / 'captures',
                      transcript_path=root / 'transcript.json', browser=browser_tests.BROWSER)
        one = execute(first, root / 'store', **kwargs)
        self.assertTrue(one['ok'], one)
        two = execute(second, root / 'store', **kwargs)
        self.assertFalse(two['ok'])  # the deliberate last failure
        return bundle, json.loads((root / 'transcript.json').read_text(encoding='utf-8'))

    def test_two_call_session_transcript_replays_clean_with_identical_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, transcript = self.record(root)
            header, entries = transcript['header'], transcript['entries']
            self.assertEqual([e['operation'] for e in entries],
                             ['roi', 'peek', 'label', 'show', 'shot', 'save', 'label', 'more', 'tally', 'save2', 'oops'])
            self.assertEqual(entries[0]['note'], 'outline the top-left cell')
            self.assertEqual(entries[0]['summary']['count'], 1)
            self.assertTrue(entries[1]['dryRun'])
            self.assertTrue(entries[6]['duplicate'])
            self.assertEqual(entries[6]['duplicate_of'], entries[2]['n'])
            self.assertFalse(entries[-1]['ok'])
            self.assertEqual(entries[3]['summary']['panels'][0]['highlighted'], 1)
            self.assertEqual(len(entries[4]['summary']['sha256']), 64)
            self.assertEqual(entries[5]['summary'], {'status': 'written', 'ids': 1})
            self.assertEqual(transcript['missing'], [])
            created = [i for e in entries for i in e.get('created', [])]
            self.assertTrue(all(i.startswith('r' + header['session'] + '_') for i in created))
            stored = {r['id'] for r in load_store(root / 'store', bundle['index']['context'])['records']}
            self.assertEqual(stored, set(created))
            result = replay(root / 'transcript.json', bundle=bundle['out'], browser=browser_tests.BROWSER)
            self.assertEqual(result['status'], 'CLEAN', result)
            self.assertEqual(len(result['entries']), len(entries))
            self.assertFalse(result['entries'][-1]['replayed_ok'])
            # Replay never writes: the recorded store is unchanged.
            self.assertEqual({r['id'] for r in load_store(root / 'store', bundle['index']['context'])['records']}, stored)

    def test_changed_bundle_and_missing_baseline_are_not_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, transcript = self.record(root)
            (root / 'other').mkdir()
            other, _ = fixture(root / 'other', scenes=['A', 'B'])
            changed = replay(root / 'transcript.json', bundle=other['out'], browser=browser_tests.BROWSER)
            self.assertEqual(changed['status'], 'INCOMPATIBLE_INPUT', changed)
            transcript['header']['baseline'] = ['r_never_seen']
            (root / 'broken.json').write_text(json.dumps(transcript), encoding='utf-8')
            broken = replay(root / 'broken.json', bundle=bundle['out'], browser=browser_tests.BROWSER)
            self.assertEqual(broken['status'], 'INCOMPLETE_BASELINE', broken)
            # A recorded outcome that the replay cannot reproduce is a mismatch, not a pass.
            transcript['header']['baseline'] = []
            transcript['entries'][0]['summary']['count'] = 99
            (root / 'edited.json').write_text(json.dumps(transcript), encoding='utf-8')
            edited = replay(root / 'edited.json', bundle=bundle['out'], browser=browser_tests.BROWSER)
            self.assertEqual(edited['status'], 'MISMATCH', edited)
            self.assertEqual(edited['entries'][0]['mismatches'][0]['field'], 'summary')

    def test_recording_player_shows_recorded_steps_without_executing_or_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, transcript = self.record(root)
            out = Path(bundle['out'])
            before = sorted(p.relative_to(out).as_posix() for p in out.rglob('*'))
            html = (out / 'player.html').read_text(encoding='utf-8')
            self.assertNotIn('engine/', html, 'The recording player must not load the engine')
            harness = """<script>const TRANSCRIPT=JSON.parse(%s);
(async()=>{const out=document.createElement('pre');out.id='DASV_TEST';
 const st=()=>DASV_PLAYER.state(),until=async t=>{for(let i=0;i<500;i++){if(t())return;await new Promise(r=>setTimeout(r,20));}throw new Error('timeout');};
 try{DASV_PLAYER.load(DASV_PLAYER.fromTranscript(TRANSCRIPT));await until(()=>st().loaded);const hidden=st();
  document.getElementById('housekeeping').click();await until(()=>st().visible===11);const all=st();
  const items=Array.from(document.querySelectorAll('#log li[data-index]'));items[4].click();await until(()=>st().image!=='loading'&&st().position===4);const shot=st();
  DASV_PLAYER.step(1);await until(()=>st().position===5);const after=st();
  out.textContent=JSON.stringify({ok:true,hidden,all,shot,after,numbers:items.map(li=>li.querySelector('.n').textContent),
   failed:document.querySelectorAll('#log .failed').length,note:items[0].querySelector('.note')?.textContent||null,
   caption:document.getElementById('caption').textContent});}
 catch(e){out.textContent=JSON.stringify({ok:false,error:String(e.message||e)});}
 document.body.append(out);})();</script>""" % json.dumps(json.dumps(transcript)).replace('</', '<\\/')
            (out / 'player_test.html').write_text(html.replace('</body>', harness + '</body>'), encoding='utf-8')
            try:
                result = run_html(out / 'player_test.html', 'DASV_TEST', browser=browser_tests.BROWSER, timeout=90)
            finally:
                (out / 'player_test.html').unlink()
            self.assertTrue(result['ok'], result)
            # Housekeeping (the dry run and the retry) is hidden by default but never renumbered.
            self.assertEqual((result['hidden']['total'], result['hidden']['visible']), (11, 9))
            self.assertEqual(result['numbers'], ['#' + str(e['n']) for e in transcript['entries']])
            self.assertEqual(result['failed'], 1)
            self.assertEqual(result['note'], 'outline the top-left cell')
            # The capture step shows its recorded PNG; the next step keeps it, labelled as earlier.
            self.assertEqual(result['shot']['image'], 'ready')
            self.assertTrue(result['shot']['src'].startswith('data:image/png;base64,'))
            self.assertEqual(result['after']['src'], result['shot']['src'])
            self.assertIn('showing image from step', result['caption'])
            self.assertEqual(sorted(p.relative_to(out).as_posix() for p in out.rglob('*')), before)


if __name__ == '__main__':
    unittest.main()
