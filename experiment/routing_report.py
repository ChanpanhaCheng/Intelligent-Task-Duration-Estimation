"""Readable results for the frozen fourth experiment."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numbered_reporting import table
from routing_study import BASE, BOUNDS, HERE, NAME, OUT

NAVY, GREEN, RED = "#254775", "#087562", "#b5492c"


def plots(ranking, cm, val, alerts):
    path = OUT / "plots"
    path.mkdir(exist_ok=True)
    def save(fig, name):
        fig.savefig(path/name, dpi=145, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9,4),layout="constrained")
    heat = cm[["short_recall","medium_recall","long_recall"]].to_numpy()
    ax.imshow(heat,cmap="Blues",vmin=0,vmax=1,aspect="auto")
    ax.set(xticks=range(3),xticklabels=["Up to 2 days","Over 2 to 10 days","Over 10 days"],
           yticks=range(len(cm)),yticklabels=cm.index,title="Share correctly identified in each group · Five earlier periods")
    for (i,j),v in np.ndenumerate(heat):
        ax.text(j,i,f"{v:.1%}",ha="center",va="center",color="white" if v>.56 else "#102840")
    save(fig,"1_recall.png")

    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    for (route,rows),color in zip(ranking.groupby("route"),[NAVY,GREEN,RED,"#865cb0"]):
        ax.scatter(rows.short_mae,rows.mae,s=27,label=route,color=color,alpha=.75)
    original = ranking[ranking.case==BASE].iloc[0]
    ax.scatter(original.short_mae,original.mae,s=170,marker="*",c="black",label="Original M4",zorder=5)
    ax.set(xlabel="Average error on tasks up to two days (days)",ylabel="Average error on all tasks (days)",
           title="Each point is one setup · Lower and farther left is better")
    ax.legend(ncol=2,fontsize=8)
    save(fig,"2_tradeoff.png")

    fig,axes=plt.subplots(1,3,figsize=(10,3.6),layout="constrained")
    for ax,col,title in zip(axes,["short_mae","medium_mae","long_mae"],["Up to 2 days","Over 2 to 10 days","Over 10 days"]):
        vals=val[col]
        bars=ax.bar(["Median","M4","Alternative"],vals,color=[NAVY,GREEN,RED])
        ax.bar_label(bars,fmt="%.2f")
        ax.set(title=title,ylim=(0,1.25*max(vals)))
    axes[0].set_ylabel("Average error in days")
    fig.suptitle(f"All {int(val.iloc[0].n)} tasks · Each panel has its own scale")
    save(fig,"3_duration.png")

    fig,ax=plt.subplots(figsize=(9,3.3),layout="constrained")
    a=alerts.loc[["M4 days","M4 group","Selected"]]
    ax.barh(a.index,a.hits,color=GREEN,label="Correct warnings")
    ax.barh(a.index,a.false_alarms,left=a.hits,color=RED,label="False alarms")
    for i,row in enumerate(a.itertuples()):
        ax.text(row.hits+row.false_alarms+.01*max(1,max(a.hits+a.false_alarms)),i,f"{row.hits} correct, {row.false_alarms} false",va="center",fontsize=9)
    ax.set(title=f"Warnings for tasks over 10 days · {int(a.iloc[0].n)} tasks",xlabel="Number of warnings",
           xlim=(0,1.48*max(1,max(a.hits+a.false_alarms))))
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.20),ncol=2)
    save(fig,"4_warnings.png")


def publish(choice,ranking,classifiers,results):
    def chart(name,words):
        return f"![{words}]({OUT.name}/plots/{name}.png)"
    def subset(rows,keys,labels):
        return table(rows[keys.split()].set_axis(labels.split("|"),axis=1))
    def observed(key):
        t=results[key]
        return t[t.cohort=="observed"].set_index("model")
    scores=ranking.set_index("case")
    cm=classifiers[classifiers.band=="C"].set_index("model").sort_values("macro_f1",ascending=False)
    val,alerts=observed("validation"),observed("alerts")
    alt,base=val.loc["Alternative"],val.loc["M4"]
    flag,old=alerts.loc["Selected"],alerts.loc["M4 group"]
    plots(ranking,cm,val,alerts)
    selected = scores.loc[choice["case"]]
    winner = ranking.iloc[0]
    low, high = BOUNDS[selected.band]
    screen = ("It passed the earlier error check." if choice["cv_improvement"] else
              "It failed the earlier error check, so we show it for diagnosis only.")
    early = results["validation"].query("cohort=='mature' and model=='M4'").iloc[0]
    bands=scores.loc[[f"{b}/LR/median" for b in BOUNDS]].copy()
    bands["boundaries"]=[f"{lo} and {hi}" for lo,hi in BOUNDS.values()]
    routes=scores.loc[[f"C/LR/{r}" for r in ("median","hard","threshold","weighted")]]
    pairs=results["intervals"]
    pairs=pairs[(pairs.block_weeks==1)&(pairs.reference=="M4")]
    def errors(rows,label):
        return subset(rows,label+" mae short_mae medium_mae long_mae win",
                     "Setting|All|Short|Medium|Long|Periods beating M4")
    sections=[
        "# Experiment 4 · Can we predict long tasks without losing accuracy on short ones?",
        f"**{winner['case']}** had the lowest average error across five earlier periods ({winner.mae:.3f} days). "
        f"On {int(base.n)} later tasks M4 missed by {base.mae:.3f} days on average. The selected alternative **{choice['case']}** missed by {alt.mae:.3f} days.",
        f"The separate warning caught {int(flag.hits)} of {int(flag.hits+flag.missed)} tasks over 10 days and raised {int(flag.false_alarms)} false alarms. "
        "Check this trade-off on fresh tasks before using the warning for planning.",
        "## Scope of this run",
        f"[cleaned_data_max30days.csv](../artifacts/preprocessing/cleaned_data_max30days.csv) contains 1,296 tasks. "
        f"We trained on 1,063. Two more training tasks finished too late. The {int(early.n)} validation tasks completed by the deadline are included in the {int(base.n)} observed tasks. "
        f"Only {int(base.tail_n)} of those ran over 20 days. We measure elapsed calendar days from work start to resolution.",
        "The file was filtered by actual duration before splitting. Scores describe the retained tasks only. They cannot establish improvement over earlier results on a broader population or performance beyond 30 days.",
        f"[Run the notebook]({NAME}.ipynb) · [All 140 setups]({OUT.name}/ranking.csv) · [Full results]({OUT.name}/validation.csv)",
        "## 1. Which classifier recognized the tasks?",
        "For this comparison, short means up to 2 days, medium means over 2 through 10 days, and long means over 10 days. Recall is the share of each group found correctly. Macro F1 gives each group equal weight and accounts for false alarms. Higher is better. Brier measures how far the three scores were from the actual group using a sum of squared errors. Lower is better.",
        subset(cm.reset_index(),"model short_recall medium_recall long_recall macro_f1 balanced_accuracy brier",
               "Classifier|Short recall|Medium recall|Long recall|Macro F1|Balanced accuracy|Brier"),
        "LR means logistic regression, RF means random forest, GB means gradient boosting and XGB means XGBoost. Prior always uses the training group frequencies. BalancedLR weights the three groups equally. BalancedRF draws equal numbers from each group for each tree. CatBoost used the same numeric inputs as the others.",
        f"Balancing logistic regression changed medium recall from {cm.loc['LR','medium_recall']:.1%} to {cm.loc['BalancedLR','medium_recall']:.1%}. "
        f"Short recall changed from {cm.loc['LR','short_recall']:.1%} to {cm.loc['BalancedLR','short_recall']:.1%}. "
        f"With the original way of combining predictions, average error changed from {scores.loc[BASE,'mae']:.3f} to {scores.loc['C/BalancedLR/median','mae']:.3f} days.",
        chart("1_recall","Recall by group"),
        "## 2. Which boundaries and methods helped?",
        "These two tables change one thing at a time. The numbers are average absolute errors in calendar days. The scoring groups always stay at 2 and 10 days, even when the model learns different groups. We use day errors to compare boundary choices because their class labels differ.",
        errors(bands,"boundaries"),
        "The next table keeps the original boundaries and classifier. The median uses the middle of the combined distribution. Hard uses the most likely group's estimate. Threshold uses the long estimate when the long score reaches 0.30 and otherwise uses the more likely shorter group. Weighted averages the three estimates using their scores.",
        errors(routes,"route"),
        f"With the original classifier and boundaries, **{routes.loc[routes.mae.idxmin(),'route']}** had the lowest overall error. "
        "The next chart shows all combinations. Lower and farther left means less error.",
        chart("2_tradeoff","Trade-off across all setups"),
        "## 3. Do the earlier results hold up?",
        "M4 uses boundaries at 2 and 10 days, logistic regression and the mixture median. E0 predicts the training median for everyone. "
        f"The selected alternative uses boundaries at {low} and {high} days, {selected.model} and the {selected.route} method. {screen} "
        f"It beat M4 overall in {int(selected.win)} of the five earlier periods.",
        subset(results["validation"],"n model mae short_mae medium_mae long_mae tail_mae",
               "Tasks|Model|All|Up to 2|Over 2 to 10|Over 10|Over 20"),
        f"On the {int(base.n)} later tasks the change in short-task error was {alt.short_mae-base.short_mae:+.3f} days versus M4. "
        "A positive change means larger errors. The small group over 20 days overlaps the group over 10 days.",
        chart("3_duration","Average errors by duration"),
        "We drew whole start weeks together 5,000 times. Here, positive days saved favor the alternative. When a 95% range includes zero, we cannot tell which model will have smaller errors. Mature means finished by the deadline. Observed includes the tasks that finished later.",
        subset(pairs,"cohort slice n gain low high","Group|Tasks included|Count|Days saved vs M4|Low|High"),
        "## 4. Is a separate warning useful?",
        f"The warning does not change the predicted days. We chose {choice['warning_model']} with a score cutoff of {choice['warning_threshold']:.2f}. "
        "This score is not a verified probability. The warning targets tasks over 10 days. Always warns for every task. M4 group warns if long is the most likely class. M4 days warns if the forecast exceeds 10 days.",
        subset(results["alerts"],"n model hits missed false_alarms precision recall f1",
               "Tasks|Rule|Caught|Missed|False alarms|Precision|Recall|F1"),
        f"On {int(base.n)} observed tasks, changing from M4 group to the selected rule changed the number caught by {int(flag.hits-old.hits):+d} and false alarms by {int(flag.false_alarms-old.false_alarms):+d}. "
        "Before testing another warning, set an acceptable number of false alarms and check the rule on new tasks.",
        chart("4_warnings","Correct warnings and false alarms"),
        "## How we checked the results",
        "We used the original work-start inputs and five chronological periods with the same later tasks for every setup within a period. Each period counts equally. We tested seven classifiers, five boundary pairs and four ways to combine predictions. Below 20 training examples in a group we used its median. We checked the original M4 forecasts against Experiment 1.",
        "We ranked alternatives by mean absolute error, preferring those that did not increase short-task error. If none qualified, the best remaining comparison was for diagnosis only. We broke ties by short-task error and then name. For the separate warning we ranked 119 settings by mean F1, then precision, higher cutoff and name. We fixed both choices before scoring the later tasks. The weekly ranges do not account for trying many settings. These tasks have been examined before. The final test remains separate.",
        f"[Per-period errors]({OUT.name}/cv_duration.csv) · [Confusion counts]({OUT.name}/cv_classification.csv) · [Warning settings]({OUT.name}/warning_ranking.csv) · [Weekly and two-week ranges]({OUT.name}/intervals.csv) · [Run settings]({OUT.name}/run.json)"]
    (HERE/(NAME+"_report.md")).write_text("\n\n".join(sections)+"\n")
    return sections
