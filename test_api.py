import unittest,asyncio,json,os
from unittest.mock import patch
import httpx,service,engine as e
class Knowledge(unittest.TestCase):
    def test_corpus(self):
        self.assertEqual(len(e.D),36)
        self.assertEqual([len(e.visible(r,'2026-12-15')) for r in ('公开','采购')],[27,30])
    def test_version(self):
        for day,mins in [('2026-06-30',60),('2026-07-01',30)]:
            self.assertIn(str(mins)+' 分钟',e.ask('停线多久要升级',day=day)['answer'])
    def test_restricted(self):
        self.assertEqual([e.ask('供应商结算周期',r)['choice'] for r in ('公开','采购')],['DENY','Q10-C'])
    def test_missing(self):
        self.assertEqual(e.ask('谁的缺陷率最高')['choice'],'NONE')
    def test_sql(self):
        self.assertIn('15,319',e.ask('Reddoit 2013 年停工多久？')['answer'])
    def test_scores(self):
        for mode,n,k in [('vector',46,31),('bm25',45,29),('hybrid',45,29)]:
            rows=e.evaluate(mode)
            self.assertEqual((len(rows),sum(x['passed'] for x in rows),sum(x['rank']==1 for x in rows)),(48,n,k))
    def test_native_cosine(self):
        for mode in ('vector','bm25','hybrid'):
            f=lambda flag:[(r['actual'],r['rank']) for r in e.evaluate(mode,use_vec=flag)]
            self.assertEqual(f(True),f(False))
    def test_api(self):
        async def run():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=service.app),base_url='http://local') as c:
                self.assertEqual((await c.post('/ask',json={'question':'停线多久要升级'})).json()['choice'],'Q02-A')
                self.assertEqual((await c.post('/ask',json={'question':' '})).status_code,422)
                self.assertEqual(len((await c.get('/eval')).json()),48)
        asyncio.run(run())
    @patch.dict(os.environ,{'LOCAL_MODEL':'mock'})
    def test_check_quote(self):
        r=e.ask('停线多久要升级')
        for valid in [True,False]:
            draft={'summary':'示例','quote':r['answer'][:10] if valid else '这是原始材料中不存在的文字'}
            transport=httpx.MockTransport(lambda req:httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(draft)}}]}))
            self.assertEqual('draft' in service.expand(r,'停线多久要升级',transport),valid)
if __name__=='__main__':unittest.main()
