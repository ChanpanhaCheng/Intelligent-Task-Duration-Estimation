"""Experiment 4. Choose on five earlier periods, then evaluate frozen choices."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from diagnostic_windows import windows
from numbered_training import F4, TARGET
from routing_models import fit_routes
from routing_metrics import classify, regression, warning, intervals

HERE = Path(__file__).resolve().parent
NAME = "4_experiment_duration_classification_and_routing"
OUT = HERE / (NAME+"_results")
REF = HERE / "1_experiment_model_robustness_validation_results/predictions.csv"
BOUNDS = {"A":(1,3), "B":(1,7), "C":(2,10), "D":(3,14), "E":(3,20)}
MODELS = ("LR","BalancedLR","RF","BalancedRF","GB","XGB","CatBoost")
GRID = np.arange(10,91,5)/100
BASE = "C/LR/median"


def checked(score, key):
    ref = pd.read_csv(REF).set_index("issue_key", verify_integrity=True)
    ref = ref[ref.window==key]
    assert set(ref.index)==set(score.issue_key)
    ref = ref.loc[score.issue_key]
    assert pd.to_datetime(ref.prediction_at, utc=True, format="mixed").tolist()==score.prediction_at.tolist()
    np.testing.assert_allclose(ref.actual_days,score[TARGET],rtol=0,atol=1e-8)
    return ref.reset_index()


def candidate_tables(rows, groups, measures):
    return rows.groupby(groups,as_index=False)[measures].mean()


def screen():
    import catboost  # Fail clearly rather than silently dropping a planned comparison.
    OUT.mkdir(exist_ok=True)
    scores, classes, alerts, raw = [], [], [], []
    for key,fraction,fit,score,features in windows(full_only=True, validation=False):
        ref = checked(score,key)
        x, y, actual = features.matrix(F4), fit[TARGET].to_numpy(), score[TARGET].to_numpy()
        for band,bounds in BOUNDS.items():
            predictions = fit_routes(x,y,bounds,include=set(MODELS)|{"Prior"})
            counts = np.bincount(np.searchsorted(bounds,y), minlength=3)
            for model,(p,routes) in predictions.items():
                meta = dict(window=key,band=band,model=model)
                classes.append(dict(**meta, train_n=len(y),fallback_groups=int(sum(counts<20)),
                                    **classify(actual,p,bounds)))
                if model=="Prior":
                    continue
                if band=="C":
                    for t in GRID:
                        alerts.append(dict(**meta,threshold=t,**warning(actual,p[:,2]>=t)))
                    if model=="LR":
                        np.testing.assert_allclose(routes["median"],ref.M4,rtol=0,atol=1e-6)
                for route,pred in routes.items():
                    scores.append(dict(**meta,route=route,case=f"{band}/{model}/{route}",
                                       **regression(actual,pred)))
                raw.append(pd.DataFrame(dict(**meta,issue_key=score.issue_key.to_numpy(),actual=actual,
                                      p_short=p[:,0],p_medium=p[:,1],p_long=p[:,2],**routes)))
        print(f"Period {key}: {len(y)} training tasks, {len(score)} later tasks",flush=True)
    r,c,a = map(pd.DataFrame,(scores,classes,alerts))
    assert len(r)==700 and len(c)==200 and len(a)==595
    basic = r[r.case==BASE].set_index("window")
    r["win"] = r.mae < r.window.map(basic.mae)
    r["short_win"] = r.short_mae < r.window.map(basic.short_mae)
    rank = candidate_tables(r,["case","band","model","route"],
            ["mae","short_mae","medium_mae","long_mae","tail_mae","rmse","bias"])
    rank = rank.join(r.groupby("case")[["win","short_win"]].sum(),on="case")
    rank = rank.sort_values(["mae","short_mae","case"])
    original = rank[rank.case==BASE].iloc[0]
    rank["protect_short"] = rank.short_mae <= original.short_mae
    pool = rank[(rank.case!=BASE) & rank.protect_short]
    selected = (pool if len(pool) else rank[rank.case!=BASE]).iloc[0]
    warning_rank = candidate_tables(a,["model","threshold"],["f1","precision","recall"])
    warning_rank = warning_rank.sort_values(["f1","precision","threshold","model"],
                                           ascending=[False,False,False,True])
    alert = warning_rank.iloc[0]
    choice = dict(case=selected.case, cv_improvement=bool(selected.protect_short and selected.mae<original.mae),
                  warning_model=alert.model, warning_threshold=float(alert.threshold))
    cf = candidate_tables(c,["band","model"],["macro_f1","balanced_accuracy","brier",
            "short_recall","medium_recall","long_recall","short_precision","medium_precision","long_precision"])
    for name,df in {"cv_duration":r,"cv_classification":c,"cv_warnings":a,"ranking":rank,
                    "warning_ranking":warning_rank,"classification":cf}.items():
        df.to_csv(OUT/(name+".csv"),index=False)
    pd.concat(raw,ignore_index=True).to_csv(OUT/"cv_predictions.csv.gz",index=False,
                                           compression={"method":"gzip","mtime":0})
    (OUT/"selection.json").write_text(json.dumps(choice,indent=2)+"\n")
    return choice,rank,cf,warning_rank


def validate(choice):
    assert choice==json.loads((OUT/"selection.json").read_text())
    band, model, route = choice["case"].split("/")
    # Rebuild the final development window. Only the frozen choices are scored.
    key,_,fit,score,features = next(windows(validation=True))
    ref = checked(score,key)
    x,y = features.matrix(F4),fit[TARGET].to_numpy()
    names = {"LR",choice["warning_model"]}
    if band=="C":
        names.add(model)
    current = fit_routes(x,y,BOUNDS["C"],include=names)
    alt = current if band=="C" else fit_routes(x,y,BOUNDS[band],include={model})
    p,base = current["LR"]
    pa,routes = alt[model]
    pw = current[choice["warning_model"]][0]
    np.testing.assert_allclose(base["median"],ref.M4,rtol=0,atol=1e-6)
    ref = ref[["issue_key","prediction_at","actual_days","mature","E0","M4"]].rename(columns={"actual_days":"actual"})
    ref.prediction_at = pd.to_datetime(ref.prediction_at,utc=True,format="mixed")
    ref["Alternative"] = routes[route]
    for prefix,arr in [("M4",p),("Alternative",pa),("Warning",pw)]:
        ref[[prefix+"_"+k for k in ("short","medium","long")]] = arr
    ref["flag"] = pw[:,2]>=choice["warning_threshold"]
    assert len(ref)==231 and ref.mature.sum()==227
    metrics,clas,flags = [],[],[]
    for cohort,sub in [("mature",ref[ref.mature]),("observed",ref)]:
        actual = sub.actual.to_numpy()
        for m in ("E0","M4","Alternative"):
            metrics.append(dict(cohort=cohort,model=m,**regression(actual,sub[m].to_numpy())))
        for name,arr,b in [("M4",p,"C"),("Alternative",pa,band),("Warning",pw,"C")]:
            clas.append(dict(cohort=cohort,model=name,band=b,**classify(actual,arr[sub.index],BOUNDS[b])))
        for name,flag in [("Always",np.ones(len(sub),bool)),("M4 group",p[sub.index].argmax(1)==2),
                          ("M4 days",sub.M4.to_numpy()>10),("Selected",sub.flag.to_numpy())]:
            flags.append(dict(cohort=cohort,model=name,**warning(actual,flag)))
    tables = dict(validation=pd.DataFrame(metrics),validation_classes=pd.DataFrame(clas),
                  alerts=pd.DataFrame(flags),intervals=intervals(ref),predictions=ref)
    for name,df in tables.items():
        df.to_csv(OUT/(name+".csv"),index=False)
    sources = [REF,HERE/"max30_data.py",HERE/"numbered_training.py",HERE/"diagnostic_windows.py",*sorted(HERE.glob("routing_*.py"))]
    from max30_data import SOURCE
    meta = dict(dataset=SOURCE.name, dataset_sha256=sha256(SOURCE.read_bytes()).hexdigest(),python=sys.version.split()[0],seed=42, boundaries=BOUNDS,choice=choice,
                packages={k:version(k) for k in ("numpy","pandas","scikit-learn","xgboost","catboost","matplotlib")},
                hashes={str(p.relative_to(HERE)):sha256(p.read_bytes()).hexdigest() for p in sources})
    (OUT/"run.json").write_text(json.dumps(meta,indent=2)+"\n")
    return tables
