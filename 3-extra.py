"""Sensitivity analysis (multiple imputation) and decision curve. Run after analysis.py data steps."""
import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open("analysis.py").read().split("# weighted prevalence")[0].split("n_all=")[0])  # data build only
feats=["age","male","htn","hchol","diabetes","smoker_ever","sleep_h","bmi"]
print("Missing % per predictor:\n",(df[feats].isna().mean()*100).round(1).to_string())
M=20; est=[];var=[]
grp=(df.SDMVSTRA.astype(int)*10+df.SDMVPSU.astype(int)); wt=df.WTMEC2YR/df.WTMEC2YR.mean()
for i in range(M):
    imp=IterativeImputer(sample_posterior=True,random_state=i,max_iter=10)
    Z=pd.DataFrame(imp.fit_transform(df[feats+["stroke"]]),index=df.index,columns=feats+["stroke"])
    for b in ["male","htn","hchol","smoker_ever"]: Z[b]=Z[b].clip(0,1).round()
    X=sm.add_constant(Z[feats]); 
    m=sm.GLM(df.stroke,X,family=sm.families.Binomial(),freq_weights=wt).fit(cov_type="cluster",cov_kwds={"groups":grp})
    est.append(m.params.values); var.append(m.bse.values**2)
est=np.array(est);var=np.array(var); q=est.mean(0); W=var.mean(0); B=est.var(0,ddof=1); T=W+(1+1/M)*B; se=np.sqrt(T)
names=["const"]+feats
out=pd.DataFrame({"OR":np.exp(q),"lo":np.exp(q-1.96*se),"hi":np.exp(q+1.96*se)},index=names).round(3)
print("Pooled (Rubin, M=%d) survey-weighted ORs, n=%d, stroke=%d"%(M,len(df),df.stroke.sum())); print(out.to_string()); out.to_csv("imputed_odds_ratios.csv")
# decision curve (complete cases, out-of-fold logistic, 5x5 averaged)
cc=df.dropna(subset=feats); Xa=cc[feats].values; y=cc.stroke.values; p=np.zeros(len(y))
for rep in range(5):
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=rep).split(Xa,y):
        p[te]+=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(Xa[tr],y[tr]).predict_proba(Xa[te])[:,1]/5
th=np.linspace(0.01,0.15,29); prev=y.mean(); N=len(y)
nb=[(((p>=t)&(y==1)).sum()/N)-(((p>=t)&(y==0)).sum()/N)*t/(1-t) for t in th]
nball=[prev-(1-prev)*t/(1-t) for t in th]
fig,ax=plt.subplots(figsize=(6,4)); ax.plot(th,nb,label="Logistic model"); ax.plot(th,nball,label="Treat all"); ax.axhline(0,color="k",label="Treat none")
ax.set_ylim(-0.01,0.05); ax.set_xlabel("Threshold probability (illustrative, not a screening threshold)"); ax.set_ylabel("Net benefit"); ax.legend(); ax.set_title("Net benefit, cross-sectional classification of\nself-reported stroke history (illustrative only)")
fig.savefig("decision_curve.png",dpi=150,bbox_inches="tight")
print("Net benefit at 5%%: model %.4f, treat all %.4f"%(np.interp(0.05,th,nb),np.interp(0.05,th,nball)))
