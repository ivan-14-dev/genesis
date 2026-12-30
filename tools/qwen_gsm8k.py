import sys, json, time, random, re
sys.path.insert(0, sys.argv[1])
from genesis.external import qwen
from genesis.nn import backend
from genesis import word_problems as W
backend.set_threads(int(sys.argv[5]))
data = [json.loads(l) for l in open(sys.argv[2])]
random.Random(7).shuffle(data)
data = data[:int(sys.argv[3])]
m = qwen.Qwen3(sys.argv[6])
PROMPT = ("Solve the problem step by step. Write each calculation as `a * b = c`. "
          "End with: The answer is N.\n\n{q}")
def answer(text):
    mm = re.findall(r"answer is\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    nums = mm or re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not nums:
        return None
    try:
        from fractions import Fraction
        return Fraction(nums[-1].replace(",", "").rstrip("."))
    except Exception:
        return None
import os
res = [json.loads(l) for l in open(sys.argv[4])] if os.path.exists(sys.argv[4]) else []
done = {r["k"] for r in res}
out = open(sys.argv[4], "a")
for k, p in enumerate(data):
    if k in done:
        continue
    gold = W.gold_answer(p["answer"])
    msg = "<|im_start|>user\n" + PROMPT.format(q=p["question"]) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    t0 = time.time(); a = m.generate(msg, 220); ta = time.time() - t0
    t0 = time.time(); b = qwen.generate_with_calculator(m, msg, 220); tb = time.time() - t0
    g = W.solve(p["question"])
    row = {"k": k, "gold": str(gold), "qwen": str(answer(a)), "qwen_ok": answer(a) == gold,
           "qwen_calc": str(answer(b["text"])), "qwen_calc_ok": answer(b["text"]) == gold,
           "genesis_ok": g is not None and g["answer"] == gold, "calcs": b["calculations"],
           "sa": round(ta), "sb": round(tb)}
    res.append(row); out.write(json.dumps(row) + "\n"); out.flush()
    print(json.dumps({x: row[x] for x in ("k", "qwen_ok", "qwen_calc_ok", "genesis_ok", "sa", "sb")}), flush=True)
print(json.dumps({"n": len(res), "qwen": sum(r["qwen_ok"] for r in res), "qwen+genesis_calc": sum(r["qwen_calc_ok"] for r in res),
                  "genesis": sum(r["genesis_ok"] for r in res)}), flush=True)
