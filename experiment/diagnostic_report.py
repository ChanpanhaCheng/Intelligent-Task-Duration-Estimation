"""Tables and figures for Experiment 3. Read only the diagnostic run's outputs."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numbered_reporting import table
from diagnostic_study import OUT, HERE, NAME

NAVY, TEAL, ORANGE = "#234574", "#087b70", "#b95122"


def figures(s, d, f):
    (OUT/"plots").mkdir(exist_ok=True)
    def save(fig, name):
        fig.savefig(OUT/"plots"/name, dpi=140, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, keys, ticks, title in zip(axes,
            [["Depth 1","Original","Depth 4"], ["20 trees","Original","150 trees"],
             ["C 0.025","Original","C 2.5"]],
            [["1","2","4"],["20","55","150"],["0.025","0.25","2.5"]],
            ["Tree depth", "Number of trees", "Classifier C"]):
        for col, label, color in [("train_mae","Training",NAVY),("later_mae","Later tasks",TEAL)]:
            vals = s.loc[keys,col]
            ax.plot(ticks, vals, "o-", color=color, label=label, lw=2)
            for j, val in enumerate(vals):
                ax.annotate(f"{val:.3f}", (j,val), xytext=(0,-15 if col=="train_mae" else 7), textcoords="offset points", ha="center", fontsize=9)
        ax.set(xlabel=title, xlim=(-.25,2.25))
        ax.margins(y=.25)
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Mean absolute error in days")
    axes[0].legend(loc="best",ncol=2,fontsize=8)
    fig.suptitle("The middle setting is the original model  ·  Five time periods", weight="bold")
    save(fig,"1_capacity.png")

    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    ax = axes[0]
    part = d[(d.window!="validation") & (d.split=="later")]
    cases = ["Recent 50%","Recent 75%","Original"]
    mat = part.pivot(index="window",columns="case",values="mae")[cases]
    for _, row in mat.iterrows():
        ax.plot(["50%","75%","100%"],row.values,color=NAVY,alpha=.35,marker=".")
    ax.plot(["50%","75%","100%"],mat.mean().values,"o-",color=TEAL,lw=3,label="Five-period mean")
    ax.set(title="Keeping more training history", ylabel="Later error in days", xlabel="Share of eligible history kept")
    ax.legend(loc="lower left")
    vals = -s.loc[["No text","No history","No categories"],"later_gain"]
    axes[1].barh(vals.index,vals,color=ORANGE)
    pad = max(.001,vals.abs().max()*.45)
    axes[1].axvline(0,color=NAVY,linewidth=.8)
    for i,v in enumerate(vals):
        axes[1].text(v+np.sign(v)*pad*.08,i,f"{v:+.3f}",va="center",ha="left" if v>=0 else "right")
    axes[1].set(title="Removing one group of inputs", xlabel="Change in later error (days)", xlim=(min(0,vals.min())-pad,max(0,vals.max())+pad))
    save(fig,"2_history_inputs.png")

    val = f[f.window=="validation"]
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    bins = [0,1,2,5,10,20,30]
    edges = np.log1p(bins)
    for col,label,color in [("actual","Actual",NAVY),("prediction","Predicted",TEAL)]:
        axes[0].stairs(np.histogram(np.log1p(val[col]), bins=edges)[0],edges,label=label,color=color,lw=2)
    axes[0].set(xticks=edges,xticklabels=bins,xlabel="Days (unequal bin widths)",ylabel="Tasks",title=f"All {len(val)} observed tasks")
    axes[0].legend()
    tail = val[val.actual>20].sort_values("actual")
    ax = axes[1]
    ax.scatter(100*tail.p_long,tail.long_only,label="Long group alone",color=ORANGE,marker="x")
    ax.scatter(100*tail.p_long,tail.prediction,label="Final forecast",color=TEAL)
    ax.axvline(50,ls=":",color=NAVY)
    ax.axhline(20,ls="--",color=NAVY)
    ax.set(xlabel="Estimated chance of more than 10 days (%)",ylabel="Forecast in days",
           title=f"{len(tail)} tasks that took over 20 days",xlim=(0,100))
    ax.legend(loc="best",fontsize=8)
    save(fig,"3_long_tasks.png")


def make_report(s,d,f):
    original = s.loc["Original"]
    outer = d[d.window=="validation"].set_index("split")
    train, mature, v = (outer.loc[k] for k in ["train","mature","later"])
    cv = d[(d.window!="validation") & (d.split=="later")]
    cases = ["Original","Depth 1","Depth 4","20 trees","150 trees","C 0.025","C 2.5"]
    stronger = s.loc[["Depth 4","150 trees","C 2.5"]]
    both = stronger[(stronger.train_gain>0) & (stronger.later_gain>0)]
    best = s.loc[cases].later_mae.idxmin()
    def score(keys):
        sub = s.loc[keys,["train_mae","later_mae","later_gain","later_wins"]].reset_index()
        sub.columns = ["Setting","Training error","Later error","Days saved vs original","Periods won"]
        sub["Periods won"] = ["—" if k=="Original" else str(n) for k,n in zip(keys,sub["Periods won"])]
        return table(sub)
    def chart(name,title):
        return f"![{title}]({OUT.name}/plots/{name}.png)"
    errors = cv.pivot(index="window",columns="case",values="mae")
    fallback = cv[(cv.fraction<1)&(cv.train_over10<20)]
    folds = cv[cv.case=="Original"].sort_values("window")
    parts = [
        "# Experiment 3 · Is the model too simple on tasks up to 30 days?",
        f"**{best}** had the smallest average error in the capacity check ({s.loc[best,'later_mae']:.3f} days). "
        f"Of three changes that allow more flexibility, {len(both)} reduced both training and later error on average. "
        "Small differences across these five periods cannot establish how the model will behave on new work.",
        f"[Notebook]({NAME}.ipynb) · [Comparison]({OUT.name}/comparison.csv) · [Individual periods]({OUT.name}/periods.csv)",
        "## Which tasks did we use?",
        f"[cleaned_data_max30days.csv](../artifacts/preprocessing/cleaned_data_max30days.csv) contains 1,296 tasks. We used {int(train.n):,} training tasks. "
        f"Two more training tasks finished too late to use. We checked {int(mature.n)} later tasks that finished by the deadline and all {int(v.n)} observed tasks from the same period. "
        "The start timestamp means when work began. We predict calendar days from then to resolution.",
        "This file was filtered by actual duration before splitting. We cannot know the final duration when work starts. The scores describe only the retained tasks. They cannot show improvement over earlier results on a broader population or performance beyond 30 days.",
        "## 1. Do more flexible models help?",
        "The original M4 configuration uses 55 trees of depth 2 and a logistic classifier with C set to 0.25. Larger C lets the classifier fit more closely. Each row changes one setting. "
        "Lower average absolute error in days is better. Positive days saved means the change helped on later tasks. Each time period counts equally.",
        score(cases),
        f"With C set to 2.5, training error changed by {-s.loc['C 2.5','train_gain']:+.3f} days and later error changed by {-s.loc['C 2.5','later_gain']:+.3f} days. "
        "A drop in training error with a rise in later error is a warning sign of overfitting.",
        f"On actual tasks over 10 days, the long-group model alone had {original.later_expert_mae:.3f} days of error in the later periods, compared with {s.loc['Depth 4','later_expert_mae']:.3f} at depth 4. This comparison uses only periods with long tasks.",
        chart("1_capacity","Training and later errors"),
        "## 2. Does keeping more training history help?",
        "We kept the latest tasks, then added back older ones. Each row uses a different training set, so compare the later scores. The later tasks are identical within each period.",
        score(["Recent 50%","Recent 75%","Original"]),
        f"Full history beat the most recent half in {int((errors.Original < errors['Recent 50%']).sum())} of 5 periods. "
        f"In {len(fallback)} of 10 reduced-history fits the long group had fewer than 20 examples, so it used a median. This comparison changes both age and amount of history.",
        chart("2_history_inputs","Training history and input comparisons"),
        "## 3. Which inputs matter?",
        score(["Original","No text","No history","No categories"]),
        "Text includes words, sentence features, text lengths, description status and similar tasks. History includes past durations, counts and similar tasks. Categories cover task type, priority and project. Text and history overlap, so their effects cannot be added.",
        "## 4. How do the long forecasts behave?",
        f"The longest retained validation task took {v.actual_max:.2f} days. The largest forecast was {v.prediction_max:.2f} days. The classifier ranked long first for {int(v.long_group_first)} of {int(v.n_over10)} tasks over 10 days.",
        f"Only **{int(v.n_over20)} observed tasks exceeded 20 days**. Each one can move the results substantially.",
        table(pd.DataFrame({"Check":["Long group ranked first","Long group had over 50% of the score","Forecast over 10 days","Forecast over 20 days","Long model alone predicted over 20 days"],
                            "Tasks over 20 days":[v.over20_group_first,v.over20_majority,v.over20_forecast_gt10,v.over20_forecast_gt20,v.over20_long_only_gt20]})),
        "The final forecast takes the middle value across all three groups. The long group must receive over half the total score for the forecast to exceed 10 days. Even then the forecast may fall near the low end of the long group.",
        f"On these few tasks, the final forecast missed by {v.mae_over20:.2f} days on average. The long model alone missed by {v.over20_long_only_mae:.2f} days. We cannot know in advance which tasks belong in this comparison.",
        chart("3_long_tasks","Actual and predicted durations"),
        "## 5. Checks and next step",
        f"The five earlier periods scored {', '.join(folds.n.astype(str))} tasks respectively. M4 averaged {original.later_mae:.3f} days of error, versus {original.later_median_mae:.3f} for the training median. "
        f"Only the original settings were evaluated on the later validation period. Error was {train.mae:.3f} days in training, {mature.mae:.3f} on the initial {int(mature.n)} tasks and {v.mae:.3f} on all {int(v.n)}. These groups differ. The gap alone cannot diagnose underfitting.",
        "Before changing the planning model, test it on fresh, unfiltered tasks. Include tasks still open at the original deadline in follow-up. The final test stayed separate.",
        f"[Replay checks]({OUT.name}/replay.csv) · [Forecasts]({OUT.name}/forecasts.csv) · [Run settings]({OUT.name}/run.json) · [Experiment 1](1_experiment_model_robustness_validation_report.md)"]
    (HERE/(NAME+"_report.md")).write_text("\n\n".join(parts)+"\n")
    return parts
