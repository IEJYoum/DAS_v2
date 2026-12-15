"""Explicitly publish a browser edit export with the same immutable Python writer."""
import argparse
import json
from pathlib import Path

from .columns import bases
from .pilot import load_bundle
from .records import decode_record,load_store,materialize,write_record


def accept_export(path,*,bundle,store):
    index,_=load_bundle(bundle);context=index['context'];base_refs=bases(index.get('columns',[]))
    payload=json.loads(Path(path).read_text(encoding='utf-8'))
    if (not isinstance(payload,dict) or set(payload)!={'contract','version','dataset','records'} or payload['contract']!='dasv.export'
            or type(payload['version']) is not int or payload['version']!=1 or payload['dataset']!=context['dataset'] or not isinstance(payload['records'],list)):
        raise ValueError('invalid edit export contract/dataset')
    disk=load_store(store,context);records=[];errors=list(disk['errors']);receipts=[]
    for position,envelope in enumerate(payload['records']):
        try:records.append(decode_record(envelope,context))
        except (ValueError,TypeError) as exc:errors.append({'position':position,'error':str(exc)})
    state=materialize(disk['records']+records,context,bases=base_refs);errors.extend(state['errors'])
    known={r['id'] for r in disk['records']}|{b['revision'] for b in base_refs}
    pending={r['id']:r for r in records if r['id'] in state['aliases']}
    while pending:
        progressed=False
        for key,record in list(pending.items()):
            if record['parent'] is not None and record['parent'] not in known:continue
            try:
                receipts.append(write_record(store,record,context));known.add(key)
            except (ValueError,OSError) as exc:errors.append({'record':key,'error':str(exc)})
            del pending[key];progressed=True
        if not progressed:
            for key in pending:errors.append({'record':key,'error':'parent was not published'})
            break
    return {'ok':not errors,'receipts':receipts,'errors':errors}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file',required=True);parser.add_argument('--bundle',required=True);parser.add_argument('--store',required=True)
    args=parser.parse_args(argv)
    try:result=accept_export(args.file,bundle=args.bundle,store=args.store)
    except (ValueError,OSError) as exc:result={'ok':False,'error':str(exc)}
    print(json.dumps(result));return 0 if result['ok'] else 1


if __name__=='__main__':raise SystemExit(main())
