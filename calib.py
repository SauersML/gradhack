import sys; from gh import *
data=Data(); m=load(sys.argv[1])
for opt,lrs in [("sgd",[0.03,0.1,0.3,1.0]),("adam",[1e-4,3e-4,1e-3])]:
    for lr in lrs:
        _,log=run_removal(m,data,128,lr,opt,seed=0,log_at=(8,32,128))
        print(opt,lr," | ".join(f"{k}: pre={v['gen_prefix']:.2f} pI={v['p_first']:.3f} lm={v['lm']:.3f}" for k,v in log.items()),flush=True)
