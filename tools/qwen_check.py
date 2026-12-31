import sys, json, time, random, os
sys.path.insert(0, sys.argv[1])
from genesis.external import qwen, check
from genesis.nn import backend
from genesis import word_problems as W
backend.set_threads(int(sys.argv[5]))
data = [json.loads(l) for l in open(sys.argv[2])]
random.Random(7).shuffle(data)
data = data[:int(sys.argv[3])]
m = qwen.Qwen3(sys.argv[6])
PROMPT = ("Solve the problem step by step. Write each calculation as `a * b = c`. "
          "End with: The answer is N.\n\n{q}")
res = [json.loads(l) for l in open(sys.argv[4])] if os.path.exists(sys.argv[4]) else []
done = {r["k"] for r in res}
out = open(sys.argv[4], "a")
for k, p in enumerate(data):
    if k in done:
        continue
    gold = W.gold_answer(p["answer"])
    msg = "<|im_start|>user\n" + PROMPT.format(q=p["question"]) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    t0 = time.time(); text = m.generate(msg, 220)
    r = check.answer(p["question"], text)
    row = {"k": k, "gold": str(gold), "qwen": str(r["claimed"]), "qwen_ok": r["claimed"] == gold,
           "checked": str(r["answer"]), "checked_ok": r["answer"] == gold, "by": r["by"], "wrong": r["wrong"],
           "calculations": r["calculations"], "text": text, "s": round(time.time() - t0)}
    out.write(json.dumps(row) + "\n"); out.flush()
    print(json.dumps({x: row[x] for x in ("k", "qwen_ok", "checked_ok", "by", "s")}), flush=True)
