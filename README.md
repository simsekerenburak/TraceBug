# TraceBug 4.2

A note app says “Saved.” You reopen the note and the old text is still there. TraceBug compares two runs and shows the first behavior change that both logs can prove.

**ForgeHacks December 2026 · Open Innovation** · Synthetic NoteLite examples only.

## Run locally

Download [TraceBug_42.py](TraceBug_42.py) and run it with Python 3.10 or newer. The browser UI, API and classifier are in this single file. No pip install, account or model key is required.

```sh
python TraceBug_42.py
```

Windows: `py -3 TraceBug_42.py`. Open the printed loopback address if needed. Use Ctrl+C to stop. The UI is in Turkish.

## Reproduce a stale update

Paste this baseline into the left pane. Copy it to the right pane and replace the last line with `readback absent op=n`. Compare the two runs.

```text
save_request started op=n
persistence committed op=n
ui_feedback reported_saved op=n
reopen opened op=n
readback present op=n
```

Both runs show a commit and a success message. Only line 5 proves a mismatch. Inspect the paired raw lines and export the report. Restore the original line for an identical control. Remove it for incomplete evidence.

## How it works

The local Python service accepts text and JSONL at `POST /api/compare`. It aligns events by operation ID and stage, preserves original line numbers, and reports ambiguous matches or insufficient evidence separately. A mismatch tells you where behavior diverged. Investigating why is a separate step.

An optional local TF-IDF classifier uses cosine similarity to suggest an interpretation for unfamiliar English persistence and readback phrases. Try replacing the final candidate line with `expected record missing` and toggle the model. Suggestions are separate from the verified verdict. Conflicting phrases and incomplete context can trigger abstention. Similarity is not a probability. The small training vocabulary is specific to this workflow.

## Reproducible tests

Save the two Python blocks below under the indicated filenames next to the application. Run:

```sh
python -B -m unittest -v test_update_regression42 test_readback42
```

Six tests cover an in-memory SQLite update, an identical control, classifier suggestions and guardrails. The candidate updates a missing row. Its transaction commits but the saved value remains unchanged. The model must leave the verified verdict intact. These handcrafted cases do not estimate accuracy on general logs.

<details>
<summary>test_update_regression42.py</summary>

```python
"""A second synthetic NoteLite scenario: SQL update commits but the expected value is lost.
Uses actual in-memory SQLite operations, not prewritten expected logs.
"""
import sqlite3, json, threading, unittest
from urllib.request import Request, urlopen
import TraceBug_42 as tracebug

def run(candidate=False):
    db=sqlite3.connect(':memory:')
    try:
        db.execute('create table notes(id integer primary key, body text not null)')
        db.execute('insert into notes values(1,?)',('before',)); db.commit()
        events=[]
        def emit(kind,outcome):
            events.append({'kind':kind,'outcome':outcome,'operation_id':'update1'})
        emit('save_request','started')
        # Candidate updates a missing row (simulates a stale record ID).
        rows=db.execute('update notes set body=? where id=?',('after',2 if candidate else 1)).rowcount
        db.commit()
        emit('persistence','committed')
        emit('ui_feedback','reported_saved')
        emit('reopen','opened')
        actual=db.execute('select body from notes where id=1').fetchone()[0]
        emit('readback','present' if actual=='after' else 'absent')
        return events,actual,rows
    finally:
        db.close()

def run_compare(a,b,enabled):
    p={'left':{'format':'text','content':'\n'.join(f"{e['kind']} {e['outcome']} op={e['operation_id']}" for e in a)},'right':{'format':'jsonl','content':'\n'.join(json.dumps(e) for e in b)},'model':enabled}
    with tracebug.make_server(0) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            req=Request(f'http://127.0.0.1:{server.server_port}/api/compare',json.dumps(p).encode(),{'Content-Type':'application/json'})
            with urlopen(req,timeout=5) as response:
                return json.load(response)
        finally:
            server.shutdown();thread.join(timeout=5)

class UpdateRegression(unittest.TestCase):
    def test_committed_but_stale_readback(self):
        a,actual_a,count_a=run(); b,actual_b,count_b=run(True)
        self.assertEqual((actual_a,count_a),('after',1))
        self.assertEqual((actual_b,count_b),('before',0))
        results=[run_compare(a,b,flag) for flag in (False,True)]
        for r in results:
            self.assertEqual(r['status'],'difference')
            self.assertEqual(r['first_difference']['kind'],'readback')
            self.assertEqual(r['first_difference']['left']['line_number'],5)
            self.assertEqual(r['first_difference']['right']['line_number'],5)
            self.assertEqual(r['first_difference']['left']['outcome'],'present')
            self.assertEqual(r['first_difference']['right']['outcome'],'absent')
            self.assertFalse(r['model']['suggestions'])
        self.assertEqual({k:v for k,v in results[0].items() if k!='model'},{k:v for k,v in results[1].items() if k!='model'})
        print('Actual SQLite baseline:',actual_a,'rows:',count_a,'candidate:',actual_b,'rows:',count_b,'| first verified difference: readback, line 5')
    def test_identical_update_control(self):
        a,_,_=run(); b,_,_=run()
        self.assertEqual(run_compare(a,b,True)['status'],'no_difference')

if __name__=='__main__':
    unittest.main(verbosity=2)
```

</details>

<details>
<summary>test_readback42.py</summary>

```python
import unittest,json
import TraceBug_42 as app
BASE='save_request started op=n\npersistence committed op=n\nui_feedback reported_saved op=n\nreopen opened op=n\nreadback present op=n'
def run(phrase,enabled=True,base=BASE,other=None):
    b=other if other is not None else base.replace('readback present',phrase)
    return app.compare_payload({'left':{'format':'text','content':base},'right':{'format':'text','content':b},'model':enabled})
class Readback(unittest.TestCase):
    def test_positive_negative_and_abstain(self):
        cases={'present':['expected record found','expected content matched','expected record present'],
               'absent':['expected record missing','expected value absent','expected value mismatched'],
               None:['expected record not missing','expected value present missing','value missing','readback maybe missing','missing missing','unrecognized readback code','readback missing']}
        # A malformed known "readback missing" event is deliberately excluded from AI hints.
        for expected,phrases in cases.items():
            for phrase in phrases:
                with self.subTest(phrase=phrase):
                    self.assertTrue(all(phrase not in v for v in app.READBACK_TRAIN.values()))
                    off,on=run(phrase,False),run(phrase)
                    self.assertEqual({k:v for k,v in off.items() if k!='model'},{k:v for k,v in on.items() if k!='model'})
                    self.assertEqual(on['status'],'insufficient_evidence')
                    actual=on['model']['suggestions']
                    self.assertEqual([s['outcome'] for s in actual],[] if expected is None else [expected])
                    if actual:self.assertEqual(actual[0]['reference']['kind'],'readback')
    def test_missing_or_unordered_anchor_abstains(self):
        for phrase in ('expected record missing','expected record found'):
            b=BASE.replace('readback present',phrase)
            for changed in (b.replace('reopen opened op=n\n',''),b.replace('reopen opened op=n\n','reopen opened op=n\n\n'),b.replace('persistence committed op=n\nui_feedback reported_saved op=n','ui_feedback reported_saved op=n\npersistence committed op=n'),b+'\nexpected record missing op=n'):
                self.assertFalse(run(phrase,other=changed)['model']['suggestions'])
    def test_direct_readback_never_model_guess(self):
        r=run('readback absent')
        self.assertEqual(r['status'],'difference')
        self.assertEqual(r['first_difference']['kind'],'readback')
        self.assertFalse(r['model']['suggestions'])
    def test_persistence_unchanged(self):
        b=BASE.replace('persistence committed','save write failed')
        r=run('',other=b)
        self.assertEqual(r['model']['suggestions'][0]['outcome'],'rejected')
if __name__=='__main__':unittest.main(verbosity=2)
```

</details>

