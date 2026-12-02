"""Synthetic only; no torch, mounted data, or training."""
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from identity import Audit, canonical, signature
from screen import pool_for, plan, sha, np
from watch import wait, guard, identity

BOS=1; EOS=2
TEXT='<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n'+('s'*130)+'<|eot_id|><|start_header_id|>user<|end_header_id|>\n--- BEGIN ISSUE ---\n{task}\n--- END ISSUE ---<|eot_id|><think><tool_call> {{"name":"open"}}<|eot_id|>'
def row(repo,task,**kw):
    return dict(repo_key=repo,text=TEXT.format(task=task),id='log/'+task,instance_id='pr/'+task,resolved=1,**kw)

class Tok:
    def encode(self,text,add_special_tokens=False):
        self.text=text;return type('Encoded',(),{'ids':[BOS,*text.encode()]})
    def decode(self,ids,skip_special_tokens=False):return bytes(ids[1:]).decode()

class Test(unittest.TestCase):
    def audit(self):
        return Audit(dict(eval_ids=list(range(48)),repo_keys=[f'owner_repo{i}' for i in range(48)],legacy_ids=[88888]))

    def test_freeze_and_pool(self):
        a=self.audit(); held=row('owner/repo0','heLD tAsK')
        for i in range(48):a.inspect(i,held if i==0 else row(f'owner_repo{i}',f'held{i}'),False)
        for i in range(1024):a.inspect(i+48,row('fit/project',f'train{i}'),True)
        a.inspect(88888,row('legacy','other'),False);a.freeze()
        safe=row('other/repo','new'); blocked=row('other/repo','other text');blocked['instance_id']='PR_HELD_TASK'; safe.pop('instance_id')
        alias=dict(safe,text=safe['text'].replace('--- BEGIN ISSUE ---','<issue_description>').replace('new','HELD   TASK').replace('--- END ISSUE ---','</issue_description>'))
        bad=[row('OWNER__repo0__1.2','fake'),row('legacy','fake'),blocked,alias,dict(safe,repo='conflict'),dict(safe,text='unknown prompt'),dict(safe,split='other'),dict(safe,repo_key=None)]
        self.assertTrue(all(a.accepts(r) is None for r in bad)); self.assertIsNotNone(a.accepts(safe))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/'train'; path=root/'extra'/ 'opaque'/'sessions.jsonl.gz';path.parent.mkdir(parents=True)
            with gzip.open(path,'wt') as f:
                for r in [*bad,safe,safe]:print(json.dumps(r),file=f)
            pool=pool_for(root,a,Tok(),BOS,EOS,256)
            self.assertEqual(len(pool),1);self.assertEqual(pool[0][0]['line'],len(bad)+1)
            self.assertEqual(pool[0][0]['sha256'],sha(safe['text'].encode()))
        a.fit[123]=('other',signature(held));self.assertRaises(ValueError,a.freeze)

    def test_replacement_and_parity(self):
        src=np.tile(np.arange(128,dtype=np.int64)+800,128); starts=np.arange(128)*128
        pool=[({},np.array([BOS,*range(100,400),EOS],np.int64))]
        for seed in (0,1):
            for i,s in enumerate(starts):
                src[s]=BOS if i//8%2==0 else 800
                src[s+127]=EOS if i//8%4==3 else 927
            rows,trace,h=plan(seed,starts,src,pool,BOS,EOS)
            batch=np.stack([rows.get(i,src[s:s+128]) for i,s in enumerate(starts)])
            self.assertEqual(sha(batch.tobytes()),h);self.assertEqual(plan(seed,starts,src,pool,BOS,EOS)[2],h)
            self.assertEqual(len({r['step']%8 for r in trace}),1);self.assertEqual(len(rows),16)
            self.assertEqual((batch!=src.reshape(128,128)).any(1).sum(),16)
            for i,s in enumerate(starts):
                self.assertEqual(batch[i,0]==BOS,src[s]==BOS);self.assertEqual(batch[i,-1]==EOS,src[s+127]==EOS)
        self.assertRaises(ValueError,plan,0,starts,src,[],BOS,EOS)

    def test_watcher(self):
        self.assertRaises(ValueError,guard,os.getpid(),'followup.py',[Path('/wrong')],Path('/missing'))
        cs=[mp.Process(target=time.sleep,args=(x,)) for x in (.05,.15)]
        for c in cs:c.start()
        wait([(c.pid,identity(c.pid)) for c in cs],.01);self.assertTrue(all(not c.is_alive() for c in cs))
        for c in cs:c.join()

if __name__=='__main__':unittest.main()
