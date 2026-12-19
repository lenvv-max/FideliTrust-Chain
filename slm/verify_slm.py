"""SLM verifier for DT-service reports (Table 5). Run on a GPU (tested target: RTX 4060 Laptop, 8 GB).

Usage (WSL2 / Linux):
    pip install "transformers>=4.45" accelerate bitsandbytes peft torch
    python slm/verify_slm.py --model Qwen/Qwen2.5-1.5B-Instruct                       # zero-shot
    python slm/verify_slm.py --model Qwen/Qwen2.5-1.5B-Instruct \
                             --adapter slm/adapters/Qwen_Qwen2.5-1.5B-Instruct        # after finetune_lora.py

Writes results/slm_<model>[+lora].json (precision, recall, specificity, F1, recall per error kind, the same metrics on
unseen templates / unseen TEP runs, mean and p95 latency per report, peak VRAM) and per-item decisions.
"""
import argparse, json, os, re, time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = ("You verify reports produced by digital-twin services of an industrial process. "
          "Use ONLY the twin context. Rules: (1) the reported value must lie within twin_forecast +/- tolerance; "
          "(2) if min(p_consistency, p_fidelity) <= 0.005 the process must be reported abnormal, and if it is >= 0.2 "
          "it must be reported normal; (3) an abnormal status requires an inspection, a normal status requires no action. "
          "Answer with exactly one word: CONSISTENT or INCONSISTENT.")
TRAIN_TEMPLATES = {0, 1, 2}   # templates seen by finetune_lora.py; test items with 3/4 are unseen


def prompt(tok, item):
    user = f"Twin context: {json.dumps(item['context'])}\nService report: {item['report']}\nAnswer:"
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:  # models without a system role (e.g. Gemma)
        msgs = [{"role": "user", "content": SYSTEM + "\n\n" + user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load_model(name, four_bit=True, adapter=None):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if dev.type == "cuda" else torch.float32)
    kw = {}
    if four_bit and dev.type == "cuda":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dt, bnb_4bit_quant_type="nf4")
        kw["device_map"] = "auto"
    # transformers renamed torch_dtype -> dtype in 4.56
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw["dtype" if (major, minor) >= (4, 56) else "torch_dtype"] = dt
    tok = AutoTokenizer.from_pretrained(adapter or name)
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    if "device_map" not in kw:
        model.to(dev)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model, dev


@torch.no_grad()
def classify(tok, model, item):
    enc = tok(prompt(tok, item), return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    out = model.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lat = time.perf_counter() - t0
    ans = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).upper()
    return (1 if re.search(r"INCONSIST", ans) else 0), ans.strip(), lat


def _prf(y, p):
    tp = sum(a and b for a, b in zip(p, y)); fp = sum(a and not b for a, b in zip(p, y))
    fn = sum((not a) and b for a, b in zip(p, y)); tn = sum((not a) and (not b) for a, b in zip(p, y))
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return dict(n=len(y), precision=prec, recall=rec, specificity=tn / max(1, tn + fp),
                f1=2 * prec * rec / max(1e-9, prec + rec))


def metrics(items, flags):
    y = [it["label"] for it in items]
    m = _prf(y, flags)
    m["recall_by_kind"] = {str(k): sum(f for f, it in zip(flags, items) if it["error_kind"] == k) /
                           max(1, sum(1 for it in items if it["error_kind"] == k)) for k in (1, 2, 3)}
    if "template" in items[0]:
        for name, cond in (("unseen_templates", lambda it: it["template"] not in TRAIN_TEMPLATES),
                           ("unseen_runs", lambda it: it["run"] % 2 == 1),
                           ("unseen_both", lambda it: it["template"] not in TRAIN_TEMPLATES and it["run"] % 2 == 1)):
            idx = [i for i, it in enumerate(items) if cond(it)]
            if idx:
                m[name] = _prf([y[i] for i in idx], [flags[i] for i in idx])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default="reports.jsonl")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--four_bit", type=int, default=1)
    args = ap.parse_args()
    items = [json.loads(l) for l in open(os.path.join(HERE, "data", args.data))][:args.n]
    tok, model, dev = load_model(args.model, bool(args.four_bit), args.adapter)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    flags, dec, lat = [], [], []
    for i, it in enumerate(items):
        f, ans, l = classify(tok, model, it)
        flags.append(f); lat.append(l)
        dec.append(dict(flag=f, answer=ans, label=it["label"], kind=it["error_kind"]))
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(items)}", flush=True)
    res = dict(model=args.model, adapter=args.adapter, data=args.data, four_bit=bool(args.four_bit))
    res.update(metrics(items, flags))
    res.update(mean_latency_ms=1000 * sum(lat) / len(lat), p95_latency_ms=1000 * sorted(lat)[int(0.95 * (len(lat) - 1))],
               peak_vram_gb=(torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else None)
    tag = os.path.basename(args.model.rstrip("/")) if os.path.isdir(args.model) else args.model.replace("/", "_")
    tag += "+lora" if args.adapter else ""
    os.makedirs(os.path.join(HERE, "..", "results"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "..", "results", f"slm_{tag}.json"), "w"), indent=1)
    with open(os.path.join(HERE, "..", "results", f"slm_{tag}_decisions.jsonl"), "w") as f:
        for d in dec:
            f.write(json.dumps(d) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
