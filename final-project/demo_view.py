"""Форматування виводу demo.sh: python3 demo_view.py stream | trace"""
import json
import sys

GREY, RED, END = "\033[90m", "\033[31m", "\033[0m"


def stream():
    ev = None
    for line in sys.stdin:
        line = line.rstrip("\n")
        if line.startswith("event: "):
            ev = line[7:]
        elif line.startswith("data: "):
            d = json.loads(line[6:])
            if ev == "token":
                print(d, end="", flush=True)
            elif ev in ("step", "tool"):
                print(f"{GREY}[{ev}: {json.dumps(d, ensure_ascii=False)}]{END}", flush=True)
            elif ev == "done":
                g = [e["decision"] for e in d["guard"]] or "-"
                print(f"\n{GREY}[done: {d['seconds']} с, ${d['usd']}, model {d['model']}, guard {g}, "
                      f"trace {d['trace_id']}]{END}")
                with open("/tmp/radar_last_trace", "w") as f:
                    f.write(d["trace_id"])
            elif ev == "error":
                print(f"\n{RED}[error: {d}]{END}")


def trace():
    d = json.load(sys.stdin)
    print(f"trace {d['trace_id']}: {d['ms']} мс, ${d['usd']}, токенів {d['tokens_in']}+{d['tokens_out']} "
          f"(з кешу {d['cached_tokens']})")
    keep = ("decision", "provider", "status", "injection", "retrieval_ms", "rerank_ms", "usd", "tool_calls")
    for s in d["spans"]:
        extra = {k: v for k, v in s.items() if k in keep}
        print(f"  {s['stage']:<22} {s.get('ms', ''):>6} мс  {json.dumps(extra, ensure_ascii=False)}")


{"stream": stream, "trace": trace}[sys.argv[1]]()
