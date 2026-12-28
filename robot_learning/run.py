"""Collect demonstrations, train a policy and evaluate seeded closed-loop rollouts."""
import argparse, json, time
from pathlib import Path
import numpy as np
from .env import Tabletop, extract_features, ACTIONS, LANGUAGE
from .policy import Policy

def collect(n,seed):
    rng=np.random.default_rng(seed); xs=[]; ys=[]; episode=[]; embodiments=[]; tasks=[]
    for ep in range(n):
        env=Tabletop(ep%2)
        obs=env.reset(rng,task=(ep//2)%4)
        for _ in range(50):
            act=env.expert()
            xs.append(extract_features(obs)); ys.append(act); episode.append(ep)
            embodiments.append(env.embodiment); tasks.append(env.task)
            obs,done=env.step(act)
            if done: break
        if not env.success: raise RuntimeError("scripted demonstration failed")
    return {"features":np.stack(xs),"actions":np.array(ys,dtype=np.int64),
            "episode_id":np.array(episode),"embodiment":np.array(embodiments),"task":np.array(tasks)}

def evaluate(policy,n,seed):
    rng=np.random.default_rng(seed); rows=[]; sample=[]
    for ep in range(n):
        env=Tabletop(ep%2); obs=env.reset(rng,task=(ep//2)%4)
        frames=[obs["image"]]; actions=[]
        for i in range(50):
            action=policy.act(extract_features(obs))
            actions.append(ACTIONS[action])
            obs,done=env.step(action);frames.append(obs["image"])
            if done:break
        row={"episode":ep,"embodiment":env.embodiment,"instruction":LANGUAGE[env.task],
             "success":bool(env.success),"steps":i+1}
        rows.append(row)
        if not sample and env.success: sample=[row,frames,actions]
    return rows,sample

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("results"))
    parser.add_argument("--train-episodes",type=int,default=800)
    parser.add_argument("--validation-episodes",type=int,default=160)
    parser.add_argument("--test-episodes",type=int,default=240)
    parser.add_argument("--epochs",type=int,default=70)
    args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter(); train=collect(args.train_episodes,101);val=collect(args.validation_episodes,202)
    np.savez_compressed(out/"train_demonstrations.npz",**train)
    np.savez_compressed(out/"validation_demonstrations.npz",**val)
    policy=Policy(train["features"].shape[1])
    history=policy.train(train["features"],train["actions"],val["features"],val["actions"],epochs=args.epochs)
    policy.save(out/"policy_weights.npz")
    rows,sample=evaluate(policy,args.test_episodes,303)
    metrics={"simulation":"10x10 tabletop, two local-axis conventions","implementation":"NumPy CPU MLP",
             "train_episodes":args.train_episodes,"validation_episodes":args.validation_episodes,
             "test_episodes":args.test_episodes,"train_samples":len(train["actions"]),
             "validation_samples":len(val["actions"]),"train_accuracy":history[-1]["train_accuracy"],
             "validation_accuracy":history[-1]["validation_accuracy"],
             "closed_loop_success":sum(r["success"] for r in rows)/len(rows),
             "success_by_embodiment":{str(k):sum(r["success"] for r in rows if r["embodiment"]==k)/sum(r["embodiment"]==k for r in rows) for k in (0,1)},
             "success_by_instruction":{k:sum(r["success"] for r in rows if r["instruction"]==k)/sum(r["instruction"]==k for r in rows) for k in LANGUAGE},
             "mean_steps_success":float(np.mean([r["steps"] for r in rows if r["success"]])) if any(r["success"] for r in rows) else None,
             "elapsed_seconds":round(time.perf_counter()-t,2),"seeds":{"train":101,"validation":202,"test":303,"weights":7,"shuffle":8}}
    for name,obj in [("metrics.json",metrics),("training_history.json",history),("test_rollouts.json",rows)]:
        (out/name).write_text(json.dumps(obj,indent=2)+"\n")
    if sample:
        from PIL import Image,ImageDraw
        row,frames,actions=sample
        imgs=[]
        for i,frame in enumerate(frames):
            im=Image.fromarray(frame).resize((480,480),Image.Resampling.NEAREST)
            canvas=Image.new("RGB",(480,535),"#111827");canvas.paste(im,(0,55))
            draw=ImageDraw.Draw(canvas);draw.text((10,8),row["instruction"],fill="white")
            draw.text((10,30),f"Step {i} | {actions[i-1] if i else 'start'}"+(" | SUCCESS" if i==len(frames)-1 else ""),fill="#9bd1ff")
            imgs.append(canvas)
        imgs[0].save(out/"rollout.gif",save_all=True,append_images=imgs[1:],duration=190,loop=0)
        (out/"example_rollout.json").write_text(json.dumps({"episode":row,"actions":actions},indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot([h["epoch"] for h in history],[h["train_accuracy"] for h in history],label="Train")
    ax.plot([h["epoch"] for h in history],[h["validation_accuracy"] for h in history],label="Held-out demonstrations")
    ax.set(xlabel="Epoch",ylabel="Action accuracy",ylim=(0,1.02),title="Behavior cloning: action accuracy")
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/"training_curve.png",dpi=150);plt.close(fig)
    print(json.dumps(metrics,indent=2))
if __name__=="__main__":main()
