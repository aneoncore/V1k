#!/usr/bin/env python3
"""
V1k Real-World Agentic Benchmark Suite
- Non-repeating real codebase corpus (zero synthetic repetition!)
- Realistic sampling: temperature=0.6, top_p=0.95, presence_penalty=1.0
- Context tiers: 64k (baseline) and 128k (headline)
- Concurrency: Solo (C=1), 2-Agent (C=2), and Bot + 3 Subagents (C=4) with shared prefix cloning
"""
import argparse
import concurrent.futures
import glob
import json
import os
import time
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def build_nonrepeating_corpus(target_chars: int) -> str:
    """Gather unique real source files from this repo so --lookup 15 and QSA see real entropy."""
    patterns = [
        os.path.join(REPO_ROOT, "crates/**/*.rs"),
        os.path.join(REPO_ROOT, "cuda/src/*.cu"),
        os.path.join(REPO_ROOT, "cuda/src/*.cuh"),
        os.path.join(REPO_ROOT, "cuda/src/*.cpp"),
        os.path.join(REPO_ROOT, "cuda/src/*.hpp"),
        os.path.join(REPO_ROOT, "cuda/tools/*.cpp"),
        os.path.join(REPO_ROOT, "cuda/tools/*.cu"),
        os.path.join(REPO_ROOT, "cuda/tools/*.py"),
    ]
    files = []
    for pat in patterns:
        files.extend(sorted(glob.glob(pat, recursive=True)))
    parts = []
    total = 0
    for path in files:
        try:
            with open(path, "r", errors="ignore") as f:
                txt = f.read()
        except Exception:
            continue
        header = f"\n\n===== FILE: {os.path.relpath(path, REPO_ROOT)} =====\n"
        chunk = header + txt
        if total + len(chunk) > target_chars:
            chunk = chunk[: max(0, target_chars - total)]
            parts.append(chunk)
            total += len(chunk)
            break
        parts.append(chunk)
        total += len(chunk)
    return "".join(parts)

def stream_request(url, api_key, model, messages, max_tokens=400, temp=0.6, seed=42):
    body = {
        "model": model,
        "messages": messages,
        "temperature": temp,
        "top_p": 0.95,
        "presence_penalty": 1.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": seed,
    }
    hdr = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    usage_toks = None
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=hdr)
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode(errors="ignore").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage") and d["usage"].get("completion_tokens"):
                usage_toks = int(d["usage"]["completion_tokens"])
            delta = (d.get("choices") or [{}])[0].get("delta", {})
            if delta.get("content") or delta.get("reasoning_content"):
                if t_first is None:
                    t_first = time.perf_counter() - t0
                chunks += 1
    total = time.perf_counter() - t0
    toks = usage_toks if usage_toks is not None else chunks
    dec_t = max(0.001, total - (t_first or 0.0))
    return {
        "ttft_s": t_first or total,
        "total_s": total,
        "chunks": toks,
        "dec_tok_s": toks / dec_t,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8084/v1/chat/completions")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--model", default="qfn-q4")
    args = ap.parse_args()

    # ~3.4 chars/tok for C++/Rust code -> 64k ~ 218k chars, 128k ~ 436k chars
    corpus_64k = build_nonrepeating_corpus(218_000)
    corpus_128k = build_nonrepeating_corpus(436_000)
    print(f"Loaded real non-repeating corpus: 64k_tier={len(corpus_64k):,} chars, 128k_tier={len(corpus_128k):,} chars")

    # 1. 64k Solo (Cold + Warm follow-up)
    print("\n--- [1] 64k Solo (C=1, temp=0.6, 500 tok) ---")
    r64_cold = stream_request(
        args.url, args.api_key, args.model,
        [{"role": "system", "content": f"You are a senior CUDA/Rust systems engineer reviewing the V1k codebase.\n\nCodebase snapshot:\n{corpus_64k}"},
         {"role": "user", "content": f"Analyze the PCIe ring synchronization strategy and list the top 5 architectural strengths."}],
        max_tokens=500, seed=101,
    )
    print(f"  64k COLD : TTFT={r64_cold['ttft_s']*1000:7.0f} ms | total={r64_cold['total_s']:6.2f}s | dec={r64_cold['dec_tok_s']:5.1f} tok/s ({r64_cold['chunks']} tok)")

    r64_warm = stream_request(
        args.url, args.api_key, args.model,
        [{"role": "system", "content": f"You are a senior CUDA/Rust systems engineer reviewing the V1k codebase.\n\nCodebase snapshot:\n{corpus_64k}"},
         {"role": "user", "content": f"Now explain how the KV cache paging and QSA sparse indexer interact during long-context decode."}],
        max_tokens=500, seed=102,
    )
    print(f"  64k WARM : TTFT={r64_warm['ttft_s']*1000:7.0f} ms | total={r64_warm['total_s']:6.2f}s | dec={r64_warm['dec_tok_s']:5.1f} tok/s ({r64_warm['chunks']} tok)")

    # 2. 64k Concurrent Agent + 3 Subagents (C=4, shared 64k prefix!)
    print("\n--- [2] 64k Concurrent Bot + 3 Subagents (C=4, shared 64k prefix, temp=0.6, 350 tok each) ---")
    tasks_64k = [
        ("Agent-Main",  "Review the Rust server HTTP streaming and tool-call parser for edge cases."),
        ("Subagent-1",  "Audit the CUDA MoE Q4_K and Q5_1 kernels for Volta register pressure."),
        ("Subagent-2",  "Explain how the GDN delta-rule state snapshots work during speculative rollback."),
        ("Subagent-3",  "Outline the top 3 concrete ideas for improving 1-GPU RAM offload performance."),
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(
                stream_request, args.url, args.api_key, args.model,
                [{"role": "system", "content": f"You are a senior CUDA/Rust systems engineer reviewing the V1k codebase.\n\nCodebase snapshot:\n{corpus_64k}"},
                 {"role": "user", "content": f"Task ({name}): {q}"}],
                350, 0.6, 200 + i,
            )
            for i, (name, q) in enumerate(tasks_64k)
        ]
        res_c4 = [(tasks_64k[i][0], f.result()) for i, f in enumerate(futs)]
    wall_c4 = time.perf_counter() - t0
    tot_c4 = sum(r["chunks"] for _, r in res_c4)
    for name, r in res_c4:
        print(f"  {name:11s}: TTFT={r['ttft_s']*1000:7.0f} ms | total={r['total_s']:6.2f}s | dec={r['dec_tok_s']:5.1f} tok/s ({r['chunks']} tok)")
    print(f"  >>> 64k C=4 AGGREGATE: {tot_c4} tok in {wall_c4:.2f}s = {tot_c4/wall_c4:.1f} wall tok/s <<<")

    # 3. 128k Solo (Cold + Warm follow-up)
    print("\n--- [3] 128k Solo Headline Tier (C=1, temp=0.6, 500 tok) ---")
    r128_cold = stream_request(
        args.url, args.api_key, args.model,
        [{"role": "system", "content": f"You are a senior CUDA/Rust systems engineer reviewing the V1k codebase.\n\nFull repository snapshot:\n{corpus_128k}"},
         {"role": "user", "content": f"Provide a comprehensive architecture walkthrough of how a request travels from HTTP to Volta CUDA kernels and back."}],
        max_tokens=500, seed=301,
    )
    print(f"  128k COLD: TTFT={r128_cold['ttft_s']*1000:7.0f} ms | total={r128_cold['total_s']:6.2f}s | dec={r128_cold['dec_tok_s']:5.1f} tok/s ({r128_cold['chunks']} tok)")

    r128_warm = stream_request(
        args.url, args.api_key, args.model,
        [{"role": "system", "content": f"You are a senior CUDA/Rust systems engineer reviewing the V1k codebase.\n\nFull repository snapshot:\n{corpus_128k}"},
         {"role": "user", "content": f"Now summarize every GPU memory buffer allocated per card and where we could reclaim another 512 MiB of VRAM."}],
        max_tokens=500, seed=302,
    )
    print(f"  128k WARM: TTFT={r128_warm['ttft_s']*1000:7.0f} ms | total={r128_warm['total_s']:6.2f}s | dec={r128_warm['dec_tok_s']:5.1f} tok/s ({r128_warm['chunks']} tok)")

    # 4. 128k Concurrent 2-Agent (C=2, shared 128k prefix!)
    print("\n--- [4] 128k Concurrent 2-Agent (C=2, shared 128k prefix, temp=0.6, 350 tok each) ---")
    tasks_128k = [
        ("Agent-A", "Audit the multi-slot BGEN admission and cancellation flow end to end."),
        ("Agent-B", "Audit the speculative verification and MTP draft-layer handoff across layers."),
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ex.submit(
                stream_request, args.url, args.api_key, args.model,
                [{"role": "system", "content": f"You are a senior CUDA/Rust systems engineer reviewing the V1k codebase.\n\nFull repository snapshot:\n{corpus_128k}"},
                 {"role": "user", "content": f"Task ({name}): {q}"}],
                350, 0.6, 400 + i,
            )
            for i, (name, q) in enumerate(tasks_128k)
        ]
        res_c2 = [(tasks_128k[i][0], f.result()) for i, f in enumerate(futs)]
    wall_c2 = time.perf_counter() - t0
    tot_c2 = sum(r["chunks"] for _, r in res_c2)
    for name, r in res_c2:
        print(f"  {name:11s}: TTFT={r['ttft_s']*1000:7.0f} ms | total={r['total_s']:6.2f}s | dec={r['dec_tok_s']:5.1f} tok/s ({r['chunks']} tok)")
    print(f"  >>> 128k C=2 AGGREGATE: {tot_c2} tok in {wall_c2:.2f}s = {tot_c2/wall_c2:.1f} wall tok/s <<<")

if __name__ == "__main__":
    main()
