import csv, json
from collections import defaultdict

CELLS = ["rag/k10", "rag/k20", "rag/k50", "rag/k100", "graphrag/agent", "graphrag_nograph/agent_flex", "graphrag/agent_fill100", "raptor/k20", "raptor/k100", "hipporag/k20", "hipporag/k100"]

def load(cell):
    out = {}
    for r in csv.DictReader(open(f"runs/musique990/cells/{cell}/results_compact.csv")):
        hop = r["question_type"]
        group = "2hop" if hop.startswith("2hop") else "3hop" if hop.startswith("3hop") else "4hop"
        out[r["record_id"]] = (group, r["answered_right"] == "1", r["answer"].lower().startswith("insufficient"))
    return out

data = {c: load(c) for c in CELLS}

print("| Cell | 2-hop | 3-hop | 4-hop | All |")
print("|---|---|---|---|---|")
for cell in CELLS:
    per = defaultdict(list)
    for _, (g, ok, _) in data[cell].items():
        per[g].append(ok)
    allv = [ok for _, (_, ok, _) in data[cell].items()]
    print(f"| {cell} | " + " | ".join(f"{100*sum(per[g])/len(per[g]):.1f}" for g in ("2hop","3hop","4hop")) + f" | {100*sum(allv)/len(allv):.1f} |")

print()
pairs = [("agent vs rag k10", "graphrag/agent", "rag/k10"), ("agent vs rag k100", "graphrag/agent", "rag/k100"),
         ("graph off vs graph on", "graphrag_nograph/agent_flex", "graphrag/agent"), ("hipporag vs rag k20", "hipporag/k20", "rag/k20"), ("hipporag vs raptor", "hipporag/k20", "raptor/k20"), ("agent fill100 vs rag k100", "graphrag/agent_fill100", "rag/k100"), ("hipporag k100 vs rag k100", "hipporag/k100", "rag/k100"), ("raptor k100 vs rag k100", "raptor/k100", "rag/k100"), ("hipporag k100 vs raptor k100", "hipporag/k100", "raptor/k100")]
for name, a, b in pairs:
    both = only_a = only_b = neither = 0
    for rid, (_, ok_a, _) in data[a].items():
        ok_b = data[b][rid][1]
        if ok_a and ok_b: both += 1
        elif ok_a: only_a += 1
        elif ok_b: only_b += 1
        else: neither += 1
    print(f"{name}: both {both}, A only {only_a}, B only {only_b}, neither {neither}")

print()
for cell in CELLS:
    ab = sum(1 for _, (_, _, a) in data[cell].items() if a)
    ok = sum(1 for _, (_, o, _) in data[cell].items() if o)
    print(f"{cell}: abstained {ab} ({100*ab/990:.0f}%), right {ok} ({100*ok/990:.1f}%)")