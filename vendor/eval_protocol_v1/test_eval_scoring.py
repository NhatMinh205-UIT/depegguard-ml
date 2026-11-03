import os,sys,unittest
import numpy as np, pandas as pd
sys.path.insert(0,os.path.dirname(__file__))
import eval_scoring as E

H=lambda n: pd.date_range('2023-03-01',periods=n,freq='h',tz='UTC')

class T(unittest.TestCase):
    def test_cluster(self):
        ts=list(pd.to_datetime(['2022-05-09 00:00','2022-05-09 05:00','2022-08-01 00:00'],utc=True))
        self.assertEqual(len(E.cluster_events(ts,gap_h=72)),2)  # two clusters (>72h apart)
        self.assertEqual(len(E.cluster_events(ts,gap_h=24*90)),1)

    def test_lead_time_and_hit(self):
        t=H(48); s=np.zeros(48); onset=t[30]
        s[26]=0.9  # alarm 4h before onset
        s[20]=0.9  # earlier alarm 10h before
        lt=E.lead_time_hours(t,s,onset,threshold=0.5,max_lookback_h=24)
        self.assertAlmostEqual(lt,10.0)          # earliest within lookback
        self.assertTrue(E.window_hit(t,s,onset,0.5,24))
        # no leak: an alarm AT/after onset must not count
        s2=np.zeros(48); s2[30]=1.0; s2[31]=1.0
        self.assertTrue(np.isnan(E.lead_time_hours(t,s2,onset,0.5,24)))
        # lookback bound: alarm 30h before, lookback 24h -> miss
        s3=np.zeros(48); s3[0]=1.0
        self.assertFalse(E.window_hit(t,s3,onset,0.5,24))

    def test_pr_auc(self):
        self.assertAlmostEqual(E.pr_auc([0,0,1,1],[0.1,0.2,0.3,0.4]),1.0)   # perfect ranking
        self.assertTrue(np.isnan(E.pr_auc([0,0,0],[0.1,0.2,0.3])))          # no positives
        try:
            from sklearn.metrics import average_precision_score as ap
            rng=np.random.default_rng(1); y=rng.integers(0,2,200); sc=rng.random(200)
            self.assertAlmostEqual(E.pr_auc(y,sc),ap(y,sc),places=6)
        except Exception: pass

    def test_bootstrap_by_event(self):
        # event A all 1.0, event B all 0.0; point=0.5; CI must straddle because events resampled whole
        ev=np.array(['A','A','A','B','B','B']); val=np.array([1,1,1,0,0,0.])
        p,lo,hi=E.bootstrap_by_event(ev,val,n_boot=1000,seed=0)
        self.assertAlmostEqual(p,0.5); self.assertTrue(lo==0.0 and hi==1.0)
        p2,lo2,hi2=E.bootstrap_by_event(ev,val,n_boot=1000,seed=0)
        self.assertEqual((lo,hi),(lo2,hi2))  # reproducible with seed

    def test_purge_embargo(self):
        t=H(200); keep=E.purge_embargo_mask(t,'2023-03-05','2023-03-06',horizon_h=24,embargo_h=24)
        # a train row the day before test, whose 24h label window reaches into test+embargo, must be dropped
        self.assertFalse(bool(keep[pd.DatetimeIndex(t).get_loc(pd.Timestamp('2023-03-04 12:00',tz='UTC'))]))
        # a train row far before is kept
        self.assertTrue(bool(keep[0]))

    def test_loeo(self):
        ev=pd.DataFrame({'coin':['USDC','DAI'],'onset_ts':pd.to_datetime(['2023-03-11','2022-05-09'],utc=True)})
        f=E.loeo_folds(ev,buffer_days=7); self.assertEqual(len(f),2)
        _,s,e=f[0]; self.assertEqual((e-s).days,14)

if __name__=='__main__': unittest.main(verbosity=2)

class TCluster(unittest.TestCase):
    def test_systemic_clusters(self):
        ev=pd.DataFrame({'coin':['USDC','DAI','USDT','UST','USDT'],
            'onset_ts':pd.to_datetime(['2023-03-11 02:00','2023-03-11 03:00','2023-03-11 05:00',
                                       '2022-05-09 13:00','2022-05-12 05:00'],utc=True)})
        c=E.systemic_clusters(ev,window_h=72)
        # Terra UST + USDT (within 72h) = 1 cluster; SVB USDC+DAI+USDT = 1 cluster -> 2 clusters total
        self.assertEqual(c.cluster_id.nunique(),2)
        # SVB three coin-events collapse to one systemic cluster
        svb=c[c.onset_ts>='2023-01-01']
        self.assertEqual(svb.cluster_id.nunique(),1)
        self.assertEqual(len(svb),3)
