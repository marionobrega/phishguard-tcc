"""Avaliação exploratória ampliada. Todas as decisões fixadas antes das métricas.
3x5 CV agrupada por domínio registrável (PSL incluindo seção privada).
Não utiliza dados da pasta futuro. Não altera o modelo histórico do PhishGuard.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from urllib.parse import urlsplit,urlunsplit
import json,hashlib,platform,time
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score,precision_score,recall_score,roc_auc_score,average_precision_score,brier_score_loss,log_loss,confusion_matrix,precision_recall_curve
from sklearn.calibration import calibration_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from atributos_ampliados import url_features
from validar_ampliacao import domain
P=Path(__file__).resolve().parent;D=P/'dados/ampliacao';R=P/'resultados/ampliado';R.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(u):
 s=urlsplit(str(u).strip());_ = s.port
 if s.scheme not in ('http','https') or not s.hostname:raise ValueError('URL inválida')
 return urlunsplit((s.scheme.lower(),s.netloc.lower(),s.path or '/',s.query,''))
def metrics(y,p):
 pred=p>=.5;tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel();pr,rc,_=precision_recall_curve(y,p)
 return dict(f1=f1_score(y,pred,zero_division=0),precisao=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),fpr=fp/max(1,fp+tn),ap=average_precision_score(y,p),pr_auc=float(np.trapezoid(pr[::-1],rc[::-1])),roc_auc=roc_auc_score(y,p),brier=brier_score_loss(y,p),log_loss=log_loss(y,p),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
def prepare():
 neg=pd.read_csv(D/'validacao/negativos_verificados.csv');neg['fonte']='Negativo por proveniência';neg['label']=0
 pos=pd.read_csv(D/'positivos_fontes.csv').rename(columns={'rotulo':'label'});pos['faixa']='positivo';pos['rank']=0
 logs=[]
 for name,df in [('negativo',neg),('positivo',pos)]:
  out=[]
  for i,r in df.iterrows():
   try:
    u=canonical(r.url);url_features(u);z=r.to_dict();z['url']=u;z['dominio']=domain(u);out.append(z)
   except Exception as e:logs.append(dict(classe=name,linha=int(i),motivo=str(e)))
  if name=='negativo':neg=pd.DataFrame(out).drop_duplicates('url')
  else:pos=pd.DataFrame(out)
 # Mescla proveniência de duplicatas positivas, sem repetir URL no treino.
 src=pos.groupby('url').fonte.agg(lambda x:'+'.join(sorted(set(x))));pos=pos.drop_duplicates('url').copy();pos['fonte']=pos.url.map(src)
 collisions=set(neg.dominio)&set(pos.dominio);neg=neg[~neg.dominio.isin(collisions)].copy()
 pos=pos.sample(frac=1,random_state=42).groupby('dominio',sort=False).head(3)
 n=len(neg);a=pos[pos.fonte.str.contains('OpenPhish')].sample(frac=1,random_state=42).head(n//2)
 b=pos[~pos.url.isin(a.url)&pos.fonte.str.contains('PhishTank')].sample(frac=1,random_state=42).head(n-len(a))
 pp=pd.concat([a,b]);neg=neg.sample(n=min(n,len(pp)),random_state=42);pp=pp.head(len(neg))
 df=pd.concat([neg,pp],ignore_index=True).sample(frac=1,random_state=42).reset_index(drop=True)
 df['brasileiro']=df.dominio.str.endswith('.br');df['tem_caminho']=df.url.map(lambda u:bool(urlsplit(u).path.strip('/')));df.to_csv(D/'dataset_ampliado.csv',index=False)
 pd.DataFrame(logs,columns=['classe','linha','motivo']).to_csv(D/'exclusoes_sintaxe.csv',index=False)
 (R/'composicao.json').write_text(json.dumps(dict(n=len(df),por_classe=df.label.value_counts().to_dict(),fontes=df.fonte.value_counts().to_dict(),negativos_faixa=neg.faixa.value_counts().to_dict(),dominios=df.dominio.nunique(),brasileiros=int(df.brasileiro.sum()),negativos_br=int(neg.dominio.str.endswith('.br').sum()),conflitos_dominio=len(collisions),urls_duplicadas=int(df.url.duplicated().sum()),exclusoes_sintaxe=len(logs),dominios_por_classe=df.groupby('label').dominio.nunique().to_dict()),ensure_ascii=False,indent=2))
 return df
if __name__=='__main__':
 settings=dict(criado_utc=datetime.now(timezone.utc).isoformat(),tipo='exploratorio; desenvolvimento',seeds=[42,43,44],dobras=5,grupo='dominio registravel PSL incluindo private',limiar=.5,calibracao_adicional=False,ajuste_hiperparametros=False,criterio_escolha='LR lexical mantida por simplicidade; comparadores sem escolha por resultado',nota='Dados futuros excluídos; rótulos negativos por proveniência, não confirmação humana')
 (R/'protocolo_pre_execucao.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2))
 df=prepare();assert len(df)>=100;assert df.groupby('label').dominio.nunique().min()>=5
 X=pd.DataFrame([url_features(u) for u in df.url]);H=pd.DataFrame([url_features(urlunsplit((urlsplit(u).scheme,urlsplit(u).netloc,'/','',''))) for u in df.url]);y=df.label.to_numpy(int);g=df.dominio.to_numpy()
 models={'LR lexical':make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,random_state=42)), 'Random Forest':RandomForestClassifier(n_estimators=400,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=2),'SVM RBF':make_pipeline(StandardScaler(),SVC(probability=True,random_state=42)), 'LR n-gramas':make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=30000,sublinear_tf=True),LogisticRegression(max_iter=3000,random_state=42)), 'LR só host':make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,random_state=42))}
 outputs=[];foldrows=[];times=[]
 for rep,seed in enumerate(settings['seeds'],1):
  splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,g))
  for name,base in models.items():
   xx=df.url if name=='LR n-gramas' else H if name=='LR só host' else X
   oof=np.zeros(len(df));foldids=np.zeros(len(df),int)
   for fold,(tr,te) in enumerate(splits,1):
    assert not set(g[tr])&set(g[te]);assert len(set(y[tr]))==len(set(y[te]))==2
    model=clone(base);t=time.perf_counter();model.fit(xx.iloc[tr],y[tr]);train=time.perf_counter()-t;t=time.perf_counter();pred=model.predict_proba(xx.iloc[te])[:,1];elapsed=time.perf_counter()-t
    oof[te]=pred;foldids[te]=fold;foldrows.append(dict(modelo=name,repeticao=rep,dobra=fold,n_treino=len(tr),n_avaliacao=len(te),dominios_compartilhados=0,**metrics(y[te],pred)));times.append(dict(modelo=name,repeticao=rep,dobra=fold,treino_s=train,predicao_ms_por_url=1000*elapsed/len(te)))
   outputs.extend(dict(modelo=name,repeticao=rep,linha=i,dobra=int(foldids[i]),label=int(y[i]),score=float(oof[i])) for i in range(len(df)))
   print(name,rep,metrics(y,oof)['f1'],flush=True)
 pd.DataFrame(foldrows).to_csv(R/'dobras.csv',index=False);pd.DataFrame(times).to_csv(R/'tempos.csv',index=False);o=pd.DataFrame(outputs);o.to_csv(R/'predicoes_oof.csv',index=False)
 agg=[]
 for name in models:
  sub=pd.DataFrame(foldrows);sub=sub[sub.modelo==name];rep_metrics=[metrics(z.label,z.score) for _,z in o[o.modelo==name].groupby('repeticao')]
  agg.append(dict(modelo=name,f1_media=sub.f1.mean(),f1_dp=sub.f1.std(ddof=1),**{k:np.mean([m[k] for m in rep_metrics]) for k in ['ap','pr_auc','roc_auc','brier','log_loss','precisao','recall','fpr']}))
 summary=pd.DataFrame(agg);summary.to_csv(R/'resumo.csv',index=False)
 # Primeiro conjunto de predições OOF, fixado no protocolo para visualização.
 fig,ax=plt.subplots(1,2,figsize=(10,4));thresholds=[];groups=[]
 for name in models:
  z=o[(o.modelo==name)&(o.repeticao==1)].sort_values('linha');yy=z.label.to_numpy();ss=z.score.to_numpy();p,r,t=precision_recall_curve(yy,ss);ax[0].plot(r,p,label=name);frac,mean=calibration_curve(yy,ss,n_bins=6,strategy='quantile');ax[1].plot(mean,frac,'o-',label=name)
  for t in np.linspace(0,1,101):
   pred=ss>=t;tn,fp,fn,tp=confusion_matrix(yy,pred).ravel();thresholds.append(dict(modelo=name,limiar=t,precisao=precision_score(yy,pred,zero_division=0),recall=recall_score(yy,pred,zero_division=0),f1=f1_score(yy,pred,zero_division=0),fpr=fp/(fp+tn)))
  for col in ['fonte','faixa','brasileiro','tem_caminho']:
   for value,idx in df.groupby(col).groups.items():
    idx=np.array(list(idx));pred=ss[idx]>=.5;yt=yy[idx];groups.append(dict(modelo=name,campo=col,grupo=value,n=len(idx),positivos=int(yt.sum()),erros=int((pred!=yt).sum()),recall=float(pred[yt==1].mean()) if (yt==1).any() else None,fpr=float(pred[yt==0].mean()) if (yt==0).any() else None))
 ax[0].set(xlabel='Recall',ylabel='Precisão',title='Precisão–recall (OOF)');ax[1].plot([0,1],[0,1],'k--');ax[1].set(xlabel='Score médio',ylabel='Fração positiva',title='Calibração diagnóstica');ax[0].legend(fontsize=7);fig.tight_layout();fig.savefig(P.parent/'figuras/ampliado_pr_calibracao.pdf');plt.close(fig)
 pd.DataFrame(thresholds).to_csv(R/'limiares.csv',index=False);pd.DataFrame(groups).to_csv(R/'subgrupos.csv',index=False)
 fig,ax=plt.subplots(figsize=(6,3.5));z=pd.DataFrame(thresholds);z=z[z.modelo=='LR lexical']
 for k in ['precisao','recall','f1','fpr']:ax.plot(z.limiar,z[k],label=k)
 ax.set(xlabel='Limiar',ylabel='Métrica',title='LR lexical — análise exploratória');ax.legend();fig.tight_layout();fig.savefig(P.parent/'figuras/ampliado_limiares.pdf');plt.close(fig)
 # Congela a LR pré-especificada. Nenhum ajuste com resultado futuro.
 model=clone(models['LR lexical']).fit(X,y);joblib.dump(model,R/'phishguard_ampliado.joblib');df[['url','dominio']].to_csv(R/'dominios_desenvolvimento.csv',index=False)
 freeze=dict(congelado_utc=datetime.now(timezone.utc).isoformat(),modelo='LR lexical',limiar=.5,python=platform.python_version(),sklearn=sklearn.__version__,dataset_sha256=sha(D/'dataset_ampliado.csv'),modelo_sha256=sha(R/'phishguard_ampliado.joblib'),codigo_sha256=sha(Path(__file__)),extrator_sha256=sha(P/'atributos_ampliados.py'),extrator_base_sha256=sha(P/'experimento_urls.py'),psl_sha256=sha(P/'dados/public_suffix_list.dat'),inicio_teste='2026-09-29',fim_teste='2026-10-26',avaliacao_permitida_a_partir='2026-10-27',min_dias_distintos=14,proibido_reajustar_com_teste=True)
 (R/'congelamento.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2))
 print(summary.to_string(index=False),flush=True)
