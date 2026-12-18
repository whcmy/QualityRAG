"""Integration tests use pinned real models; no inference mocks."""
import unittest,asyncio,httpx
from datetime import date
import service,workflow as w,neural

class RealGraph(unittest.TestCase):
    def test_vectors(self):
        v=neural.encode(['停线升级','停线升级','量具校准'])
        self.assertEqual(v.shape,(3,1024))
        self.assertGreater(float(v[0]@v[1]),float(v[0]@v[2]))
    def test_rerank(self):
        y=neural.encode([('停线升级要多久','量具需校准'),('停线升级要多久','停线持续满30分钟，通知质量经理')],True)
        self.assertGreater(y[1],y[0])
    def test_permission(self):
        r=w.run('供应商结算周期')
        self.assertEqual(r['choice'],'DENY')
        self.assertEqual(len(r['trace']),1)
        self.assertFalse(r['hits'])
        p=w.run('供应商结算周期',role='采购',generate=False)
        self.assertEqual(p['choice'],'Q10-C')
    def test_version(self):
        for d,mins in [('2026-06-30','60'),('2026-07-01','30')]:
            r=w.run('停线多久要升级？',day=d,generate=False)
            self.assertEqual(r['choice'],'Q02-A')
            self.assertIn(mins,r['answer'])
            self.assertTrue(all(h['date']<=d and h['role']=='公开' for h in r['hits']))
    def test_sql(self):
        r=w.run('Reddoit 2013 年停工多久')
        self.assertIn('15,319',r['answer'])
        self.assertEqual([t['node'] for t in r['trace']],['route','sql'])
    def test_abstain(self):
        r=w.run('上海今天会下雨吗')
        self.assertEqual(r['choice'],'NONE')
        self.assertNotIn('draft',r)
    def test_critical_time(self):
        src='供应商须在24小时内提交临时措施，5个工作日内提交完整8D报告。'
        self.assertTrue(w.validate('完整8D在24小时内交',src))
        self.assertTrue(w.validate('停线满30天', '停线满30分钟'))
        self.assertTrue(w.validate('无需复检。','首件必须复检。'))
        self.assertFalse(w.validate(src,src))
    def test_live_question(self):
        async def test():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=service.app),base_url='http://local') as c:
                self.assertEqual((await c.post('/api/rag',json={'question':' '})).status_code,422)
                self.assertEqual((await c.post('/api/rag',json={'question':'a','role':'管理员'})).status_code,422)
                r=(await c.post('/api/rag',json={'question':'完整8D要几天提交？'})).json()
                self.assertEqual(r['choice'],'Q03-B')
                self.assertGreater(r['tokens'],0)
                self.assertIn('5 个工作日',r['answer'].replace('5个工作日','5 个工作日'))
                self.assertEqual([t['node'] for t in r['trace']],['route','retrieve','rerank','decide','generate','verify'])
                self.assertIn(r['status'],['generated','fallback'])
        asyncio.run(test())
if __name__=='__main__':unittest.main()
