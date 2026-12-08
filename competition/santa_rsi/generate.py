import json, random, sys
def make(rng):
    a,b=rng.randint(2,20),rng.randint(2,20)
    op1,op2=rng.choice([('+','*'),('-','*'),('*','+'),('*','-')])
    x={'*':a*b,'+':a+b,'-':a-b}[op1]
    if x<=1: return make(rng)
    y={'*':x*b,'+':x+b,'-':x-b}[op2]
    if y<=0: return make(rng)
    prompt=f"Starts R0={a} R1={b}. Target {y}. Write two register steps."
    answer=f"STEP1: R2 = R0 {op1} R1 = {x}\nSTEP2: R3 = R2 {op2} R1 = {y}\nDONE"
    return {"messages":[{"role":"user","content":prompt},{"role":"assistant","content":answer}]}
seed=int(sys.argv[1]); n=int(sys.argv[2]); rng=random.Random(seed)
for _ in range(n): print(json.dumps(make(rng)))
