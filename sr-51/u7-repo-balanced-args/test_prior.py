from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prior import priors,np

def test():
    docs=[[0]*6,[0]*3,[1],[]]; keys=['a','a','b','c']
    raw,w,old,new,s=priors(keys,docs.__getitem__,3)
    np.testing.assert_array_equal(raw,[9,1,0]); np.testing.assert_array_equal(w,[7.5,2.5,0])
    for actual,expected in [(old,[17,9,8]),(new,[15.5,10.5,8])]:
        np.testing.assert_array_equal(actual,np.log(np.array(expected)/34).astype(np.float32))
    assert [x[1:3] for x in s]==[[2,9],[1,1],[1,0]]
    _,w,old,new,_=priors(['z'],lambda i:[],3)
    assert not w.any(); np.testing.assert_array_equal(old,new); np.testing.assert_array_equal(old,np.full(3,-np.log(3),np.float32))
    print('PASS: pooled baseline, exact repo-first balancing, zero repo and empty corpus')
if __name__=='__main__':test()
