import unittest
from gates import PLAN,evaluate
def record(i):
    paths=[str(j)+'.png' for j in range(6)] if i==1 else ['normal.mp4','slow.mp4']
    return dict(assets=paths,review='blind.md',files={k:'a' for k in paths+['blind.md']},verdict='pass',check=dict.fromkeys(PLAN[i-1][1].split(),'pass'))
class Tests(unittest.TestCase):
 def setUp(self):self.db={f'P{i}':record(i) for i in range(1,13)}
 def first(self):return evaluate(self.db,lambda p:'a')['active']
 def test_clean(self):self.assertIsNone(self.first())
 def test_prior(self):
    self.db['P4']['check']['侧碰与近失可辨']='unreadable'
    self.assertEqual(self.first(),'P4')
    self.assertEqual(evaluate(self.db,lambda p:'a')['phases'][7]['blocked_by'],'P4')
 def test_change(self):
    self.db['P2']['files']['normal.mp4']='changed'
    self.assertEqual(self.first(),'P2')
 def test_no_slow(self):
    self.db['P7']['assets'].remove('slow.mp4')
    self.assertEqual(self.first(),'P7')
 def test_unrelated_slow(self):
    d=self.db['P3']
    d['assets'][1]='other/slow.mp4'
    d['files']['other/slow.mp4']='a'
    self.assertEqual(self.first(),'P3')
 def test_skip(self):
    del self.db['P1']
    self.assertEqual(self.first(),'P1')
 def test_partial(self):
    self.db['P6']['verdict']='baseline'
    self.assertEqual(self.first(),'P6')
 def test_no_review(self):
    del self.db['P3']['files']['blind.md']
    self.assertEqual(self.first(),'P3')
if __name__=='__main__':unittest.main()
