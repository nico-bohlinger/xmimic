"""Run from a patched xm41 tree with python /path/to/test_body.py."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0,str(Path.cwd()))
from xmimic.config import parse_args
from xmimic import real_pass as rp

class BodyTest(unittest.TestCase):
    def test_flag(self):
        self.assertEqual(parse_args([]).practice_real_body, 0)
        for k in (-1,16):
            with self.assertRaises(ValueError):
                parse_args(["--practice_real_body",str(k)])
        cfg=parse_args("--practice_real_body 64 --practice_real_all 1 --practice_real_close 64,32 --practice_real_at 800 --physics nabla --bones_store store --bones_curriculum 2 --practice_moments 0:0.3".split())
        self.assertEqual(cfg.practice_real_body,64)

    def test_budget(self):
        ids=np.arange(1024)
        w=np.zeros(1024)
        near=np.arange(2,130,2)
        w[0]=1.
        w[near]=.5/len(near)
        steps=np.full(len(w),78)
        steps[-1]=32
        prev=ids+5
        for count in (16,64):
            v,at=rp.include_body_errors(w,near,prev,ids//2*2,ids,steps,32,count)
            self.assertEqual(v[0],1.)
            self.assertEqual(v.sum(),w.sum())
            self.assertEqual(v[near].sum(),.25)
            extra=(w==0)&(v>0)
            self.assertEqual(extra.sum(),count)
            self.assertFalse(extra[-1])
            self.assertFalse(np.any(extra[:130]))
            np.testing.assert_array_equal(at[extra],steps[extra])
            np.testing.assert_array_equal(at[~extra],prev[~extra])
            np.testing.assert_array_equal(prev,ids+5)

    def test_capacity(self):
        ids=np.arange(2*rp.REAL)
        w=np.ones(len(ids))
        w[rp.REAL-1:]=0
        near=np.array([2,4,6])
        for free in (1,0):
            w[rp.REAL-1]=1-free
            v,at=rp.include_body_errors(w,near,ids,ids,ids,ids,32,64)
            self.assertEqual(np.count_nonzero(v),rp.REAL)
            self.assertEqual(v.sum(),w.sum())
            empty,_=rp.include_body_errors(w,near,ids,ids,ids,ids*0,32,64)
            np.testing.assert_array_equal(empty,w)

    def test_refill(self):
        """Two clips in lane 0, one in lane 1. Ignore the first step of each."""
        m=SimpleNamespace(clip_start=jnp.array([0,5,10]),goal=lambda f,k:f)
        sim=SimpleNamespace(J=1,physics_nabla=lambda d,a,x:d+1,default_q=0.,alpha=1.,state=lambda d:(d,d))
        mdp=SimpleNamespace(termination=lambda m,s,f:f==7,obs=lambda m,s,a,x,f:s[0],
                            kin=SimpleNamespace(forward=lambda p,r:(p[:,None,:],)),
                            _anchored_ref=lambda m,p,r,f:(None,None,None,jnp.zeros_like(p[:,None,:])))
        table=np.full((2,rp.ROOM,2),-1,np.int32)
        table[:,0]=[[0,1],[3,9]]
        table[:,1,0]=[2,11]
        def run(count):
            cfg=SimpleNamespace(hist=1,goal_frames=1,practice_real_body=count,real_close=lambda:(1,1))
            q=rp.RealQueue.__new__(rp.RealQueue)
            q.xm=SimpleNamespace(mdp=mdp,cfg=cfg,ref=None)
            q.N,q.xi=2,np.zeros(1,np.float32)
            q._start=lambda sim,m,start,clip,first:jnp.zeros((2,1))
            q._simulator=lambda:sim
            q._margin=lambda m,s,f:s[0][:,0]*.1
            with patch.object(rp.nets,'pi_apply',lambda *args,**_:jnp.zeros((2,1))):
                return jax.jit(lambda t:q._run(m,None,None,None,t))(jnp.asarray(table))
        old=run(0)
        result=run(1)
        self.assertEqual((len(old),len(result)),(4,6))
        for a,b in zip(old,result):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(result[0][0],[False,True])
        self.assertEqual(int(result[3]),4)
        np.testing.assert_array_equal(result[4][:2],[[9,4],[0,0]])
        np.testing.assert_array_equal(result[5][:2],[[3,2],[0,0]])

if __name__=="__main__":
    unittest.main()
