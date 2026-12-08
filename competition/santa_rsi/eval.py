import argparse, json
p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--seed',type=int,default=0); a=p.parse_args()
print(json.dumps({"model":a.model,"seed":a.seed,"status":"not_run","solved_rate":None}))
