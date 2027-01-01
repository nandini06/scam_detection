"""Local-only, resumable hosted evaluation; dry run unless explicitly enabled."""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

D = Decimal
# Standard short-context, uncached rates per million tokens, 2026-12-31.
# DeepSeek uses peak rates (conservative). Reconfirm before actual execution.
PROVIDERS = {
    "openai": ("gpt-6.2-sol", "OPENAI_API_KEY", "https://api.openai.com/v1/responses", D("2"), D("10"), D("4")),
    "claude": ("claude-sonnet-5-6", "ANTHROPIC_API_KEY", "https://api.anthropic.com/v1/messages", D("2"), D("10"), D("4")),
    "deepseek": ("deepseek-flash", "DEEPSEEK_API_KEY", "https://api.deepseek.com/chat/completions", D(".3"), D("1.2"), D("1")),
}
MAX_OUTPUT = 256
MAX_REQUESTS = 710


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def index(rows):
    result = {}
    for row in rows:
        key = row["request_id"]
        if key in result:
            raise ValueError("Duplicate request ID")
        result[key] = row
    return result


def cost(provider, inp, out):
    if type(inp) is not int or type(out) is not int or min(inp, out) < 0:
        raise ValueError("Invalid token counts")
    _, _, _, pi, po, _ = PROVIDERS[provider]
    return (D(inp)*pi + D(out)*po)/D(1_000_000)


def reserve(provider, request):
    # Byte-based estimate plus generous message overhead. Not a provider guarantee.
    inp = len((request["system"]+request["user"]).encode("utf-8")) + 256
    if inp >= 100_000:
        raise ValueError("Request exceeds short-context planning range")
    return cost(provider, inp, MAX_OUTPUT)


def payload(provider, request):
    model = PROVIDERS[provider][0]
    system, user = request["system"], request["user"]
    messages = [{"role":"system","content":system},{"role":"user","content":user}]
    if provider == "openai":
        return {"model":model, "instructions":system,"input":user,
                "max_output_tokens":MAX_OUTPUT,"reasoning":{"effort":"low"},
                "store":False}
    if provider == "claude":
        return {"model":model,"system":system,"messages":messages[1:],
                "max_tokens":MAX_OUTPUT,"thinking":{"type":"adaptive"},
                "output_config":{"effort":"low"}}
    return {"model":model,"messages":messages,"max_tokens":MAX_OUTPUT,
            "thinking":{"type":"disabled"},"response_format":{"type":"json_object"}}


def extract(provider, result):
    if provider == "openai":
        parts = [p.get("text","") for item in result.get("output", [])
                 if item.get("type") == "message"
                 for p in item.get("content", []) if p.get("type") == "output_text"]
        raw = "".join(parts)
        u = result["usage"]
        inp, out = u["input_tokens"], u["output_tokens"]
    elif provider == "claude":
        raw = "".join(p.get("text","") for p in result["content"] if p.get("type") == "text")
        u = result["usage"]
        inp = u["input_tokens"] + u.get("cache_read_input_tokens",0) + u.get("cache_creation_input_tokens",0)
        out = u["output_tokens"]
    else:
        raw = result["choices"][0]["message"].get("content") or ""
        u = result["usage"]
        inp, out = u["prompt_tokens"], u["completion_tokens"]
    billed = cost(provider, inp, out)
    return {"raw":raw,"input_tokens":inp,"output_tokens":out,
            "model":result.get("model"),"estimated_cost_usd":str(billed)}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def send(provider, req, key):
    _, _, url, _, _, _ = PROVIDERS[provider]
    headers = {"Content-Type":"application/json"}
    if provider == "claude":
        headers.update({"x-api-key":key,"anthropic-version":"2026-10-21"})
    else:
        headers["Authorization"] = "Bearer " + key
    http = urllib.request.Request(url, data=json.dumps(payload(provider, req)).encode(),
                                   headers=headers, method="POST")
    start = time.monotonic()
    with urllib.request.build_opener(NoRedirect()).open(http, timeout=90) as response:
        result = extract(provider, json.load(response))
    result["latency_ms"] = round((time.monotonic()-start)*1000, 2)
    return result


def append(path, row):
    # 0600 on POSIX; on Windows keep the containing directory private.
    fd = os.open(path, os.O_WRONLY|os.O_APPEND|os.O_CREAT, 0o600)
    with os.fdopen(fd,"a",encoding="utf-8") as f:
        f.write(json.dumps(row,ensure_ascii=False)+"\n")
        f.flush()
        os.fsync(f.fileno())


def ledger_state(rows):
    pending, completed = {}, {}
    for r in rows:
        rid = r["request_id"]
        if r["event"] == "reserve":
            if rid in pending or rid in completed:
                raise ValueError("Duplicate reservation")
            pending[rid] = D(r["amount"])
        elif r["event"] == "complete":
            if rid not in pending:
                raise ValueError("Completion without reservation")
            del pending[rid]
            completed[rid] = r["response"]
        else:
            raise ValueError("Invalid ledger event")
    spent = sum((D(r["estimated_cost_usd"]) for r in completed.values()), D(0))
    return pending, completed, spent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--provider", choices=PROVIDERS,required=True)
    p.add_argument("--benchmark-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--limit",type=int,default=5,help="Maximum new requests this invocation")
    p.add_argument("--include-icfd",action="store_true",help="Attest authorized hosted processing")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--full-run-approved",action="store_true")
    args = p.parse_args()
    if not 1 <= args.limit <= MAX_REQUESTS:
        p.error("Invalid request limit")
    if args.execute and args.limit > 5 and not args.full_run_approved:
        p.error("Full evaluation requires separate approval after smoke test")
    if args.execute and args.include_icfd and not args.full_run_approved:
        p.error("Smoke test must use the pilot only")
    requests = index(read_rows(args.benchmark_dir/"requests.jsonl"))
    refs = index(read_rows(args.benchmark_dir/"references.jsonl"))
    if requests.keys()!=refs.keys() or len(requests)>MAX_REQUESTS:
        p.error("Unexpected benchmark manifest")
    selected = [r for rid,r in sorted(requests.items())
                if refs[rid]["cohort"] == "pilot" or
                (args.include_icfd and refs[rid]["cohort"] == "icfd")]
    fingerprint = hashlib.sha256(json.dumps(requests,sort_keys=True).encode()).hexdigest()
    provider = args.provider
    cap = PROVIDERS[provider][-1]
    print(json.dumps({"provider":provider,"eligible":len(selected),"limit":args.limit,
                      "estimated_cold_run_reservation_usd":str(sum((reserve(provider,r) for r in selected),D(0))),
                      "cap_usd":str(cap),"execute":args.execute}))
    if not args.execute:
        return
    key = os.environ.get(PROVIDERS[provider][1])
    if not key:
        p.error("Required provider environment variable is missing")
    args.output_dir.mkdir(mode=0o700,parents=True,exist_ok=True)
    # Bind one ledger to one exact benchmark; never reset it to retry paid calls.
    ledger = args.output_dir/(provider + ".ledger.jsonl")
    lock = args.output_dir/(provider + ".lock")
    fd = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    os.close(fd)
    try:
        rows = read_rows(ledger) if ledger.exists() else []
        if any(r.get("fingerprint") != fingerprint for r in rows):
            raise ValueError("Ledger belongs to a different benchmark")
        pending, complete, spent = ledger_state(rows)
        if pending:
            raise ValueError("Uncertain previous request billing; reconcile manually, do not retry")
        n = 0
        for req in selected:
            rid = req["request_id"]
            if rid in complete:
                continue
            if n >= args.limit:
                break
            amount = reserve(provider, req)
            if spent + amount > cap:
                print("Budget guard stopped execution")
                break
            append(ledger,{"event":"reserve","request_id":rid,"amount":str(amount),"fingerprint":fingerprint})
            try:
                response = send(provider, req, key)
            except Exception as exc:
                # Never print exception/body since it could contain request data.
                print("Request failed; reservation retained:",type(exc).__name__)
                raise SystemExit(2) from None
            response["request_id"] = rid
            append(ledger,{"event":"complete","request_id":rid,"response":response,"fingerprint":fingerprint})
            spent += D(response["estimated_cost_usd"])
            complete[rid] = response
            n += 1
            if spent > cap or D(response["estimated_cost_usd"]) > amount:
                print("Observed usage exceeded reservation; stop and review")
                break
        # Ledger is authoritative, output is a replaceable projection for scoring.
        out = args.output_dir/(provider + ".responses.jsonl")
        tmp = args.output_dir/(provider + ".responses.tmp")
        with tmp.open("w",encoding="utf-8") as f:
            for r in complete.values():
                f.write(json.dumps(r,ensure_ascii=False)+"\n")
        tmp.chmod(0o600)
        tmp.replace(out)
        print(json.dumps({"new_requests":n,"completed":len(complete),"estimated_spent_usd":str(spent)}))
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
