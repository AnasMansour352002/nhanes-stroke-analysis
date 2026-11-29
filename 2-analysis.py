"""NHANES 2021-2023: cross-sectional analysis of self-reported stroke history (MCQ160F: ever told by a doctor or health professional) in US adults.
Data: CDC/NCHS NHANES August 2021-August 2023 public-use files (DEMO_L, MCQ_L, BPQ_L, DIQ_L, SMQ_L, SLQ_L, BMX_L, ALQ_L).
Educational analysis. Cross-sectional, self-reported outcome. Not a clinical tool."""
import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os, urllib.request
B="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/"
for f in ["DEMO_L","MCQ_L","BPQ_L","DIQ_L","SMQ_L","SLQ_L","BMX_L"]:
    if not os.path.exists(f+".xpt"): urllib.request.urlretrieve(B+f+".xpt",f+".xpt")
r=lambda f: pd.read_sas(f+".xpt").set_index("SEQN")
d=r("DEMO_L")[["RIAGENDR","RIDAGEYR","WTMEC2YR","SDMVSTRA","SDMVPSU"]]
df=d.join(r("MCQ_L")[["MCQ160F"]]).join(r("BPQ_L")[["BPQ020","BPQ080"]]).join(r("DIQ_L")[["DIQ010"]]).join(r("SMQ_L")[["SMQ020","SMQ040"]]).join(r("SLQ_L")[["SLD012"]]).join(r("BMX_L")[["BMXBMI"]])
df=df[(df.RIDAGEYR>=20)&(df.WTMEC2YR>0)&df.MCQ160F.isin([1,2])].copy()
df["stroke"]=(df.MCQ160F==1).astype(int)
df["male"]=(df.RIAGENDR==1).astype(int)
df["age"]=df.RIDAGEYR
yn=lambda s:(s==1).astype(float).where(s.isin([1,2]))
df["htn"]=yn(df.BPQ020); df["hchol"]=yn(df.BPQ080)
df["diabetes"]=df.DIQ010.map({1:1.0,2:0.0,3:0.5})
df["smoker_ever"]=yn(df.SMQ020)
df["sleep_h"]=df.SLD012; df["bmi"]=df.BMXBMI
feats=["age","male","htn","hchol","diabetes","smoker_ever","sleep_h","bmi"]
n_all=len(df); print("Adults with stroke answer and MEC weight:",n_all,"stroke cases:",df.stroke.sum())
# weighted prevalence by age band
df["ageband"]=pd.cut(df.age,[19,39,59,79,200],labels=["20-39","40-59","60-79","80+"])
w=df.WTMEC2YR
def wp(g): return np.average(g.stroke,weights=g.WTMEC2YR)
print("Weighted overall prevalence: %.2f%%"%(100*wp(df)))
print((df.groupby("ageband",observed=True).apply(wp)*100).round(2).to_string())
# complete cases
cc=df.dropna(subset=feats).copy(); print("Complete cases:",len(cc),"stroke:",cc.stroke.sum())
# survey-weighted logistic (weights scaled; cluster-robust SE by strata-PSU)
X=sm.add_constant(cc[feats]); wt=cc.WTMEC2YR/cc.WTMEC2YR.mean()
grp=(cc.SDMVSTRA.astype(int)*10+cc.SDMVPSU.astype(int))
m=sm.GLM(cc.stroke,X,family=sm.families.Binomial(),freq_weights=wt).fit(cov_type="cluster",cov_kwds={"groups":grp})
orr=pd.DataFrame({"OR":np.exp(m.params),"lo":np.exp(m.conf_int()[0]),"hi":np.exp(m.conf_int()[1]),"p":m.pvalues}).round(3)
print(orr.to_string()); orr.to_csv("weighted_logistic_odds_ratios.csv")
# prediction: repeated stratified CV, unweighted, standardized
Xa=cc[feats].values; y=cc.stroke.values
res={"logistic":[], "gbm":[]}; oof={"logistic":np.zeros(len(y)),"gbm":np.zeros(len(y))}
for rep in range(5):
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=rep).split(Xa,y):
        from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
        ms={"logistic":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),
            "gbm":HistGradientBoostingClassifier(max_depth=3,learning_rate=0.05,max_iter=150,random_state=rep)}
        for k,mdl in ms.items():
            p=mdl.fit(Xa[tr],y[tr]).predict_proba(Xa[te])[:,1]; res[k].append(roc_auc_score(y[te],p))
            if rep==0: oof[k][te]=p
for k,v in res.items(): print(k,"AUC mean %.3f (SD across 25 folds %.3f); Brier(rep0) %.4f"%(np.mean(v),np.std(v),brier_score_loss(y,oof[k])))
print("Prevalence-only Brier: %.4f"%brier_score_loss(y,np.full(len(y),y.mean())))
fig,ax=plt.subplots(figsize=(5,5))
for k in oof:
    fx,fy=calibration_curve(y,oof[k],n_bins=8,strategy="quantile"); ax.plot(fy,fx,"o-",label=k)
ax.plot([0,.3],[0,.3],"k--"); ax.set_xlabel("Mean predicted probability of reported stroke history"); ax.set_ylabel("Observed proportion with reported stroke history"); ax.legend(); ax.set_title("Cross-validated classification of self-reported\nstroke history: calibration")
fig.savefig("calibration.png",dpi=150,bbox_inches="tight")
