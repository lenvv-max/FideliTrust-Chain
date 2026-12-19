"""QLoRA fine-tuning of a small language model as the DT-service report verifier (target: RTX 4060 Laptop, 8 GB).

Train/validation data come from slm/generate_reports.py: seeds 10-14 / 20, report templates 0-2 only and even-indexed
TEP runs only, so the test set (slm/data/reports.jsonl, Table 5) contains unseen templates (3, 4) and unseen runs.

Usage (WSL2 / Linux, inside the project's virtual environment):
    pip install "transformers>=4.45" accelerate bitsandbytes peft torch
    python slm/finetune_lora.py --model Qwen/Qwen2.5-1.5B-Instruct
    python slm/verify_slm.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter slm/adapters/Qwen_Qwen2.5-1.5B-Instruct

The adapter with the best validation F1 is kept; training statistics go to results/lora_<model>.json.
"""
import argparse, json, math, os, random, sys, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_slm import prompt, load_model, metrics, classify  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ANS = {0: "CONSISTENT", 1: "INCONSISTENT"}


def load(name, n=None):
    items = [json.loads(l) for l in open(os.path.join(HERE, "data", name))]
    return items[:n] if n else items


def encode(tok, item, max_len):
    p = prompt(tok, item)
    a = ANS[item["label"]] + (tok.eos_token or "")
    p_ids = tok(p)["input_ids"]  # same tokenisation as verify_slm.classify
    a_ids = tok(a, add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[-max_len:]
    lab = ([-100] * len(p_ids) + a_ids)[-max_len:]
    return ids, lab


def batches(examples, bs, pad_id, shuffle=True):
    order = list(range(len(examples)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), bs):
        chunk = [examples[j] for j in order[i:i + bs]]
        L = max(len(x[0]) for x in chunk)
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        lab = torch.full((len(chunk), L), -100, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for r, (a, b) in enumerate(chunk):
            ids[r, :len(a)] = torch.tensor(a); lab[r, :len(b)] = torch.tensor(b); att[r, :len(a)] = 1
        yield ids, att, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--n_val", type=int, default=None)
    ap.add_argument("--four_bit", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=None, help="for smoke tests only")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    tok, model, dev = load_model(args.model, args.four_bit)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if args.four_bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    train = [encode(tok, it, args.max_len) for it in load("train.jsonl", args.n_train)]
    val = load("val.jsonl", args.n_val)
    steps_per_epoch = math.ceil(len(train) / args.bs / args.grad_accum)
    total = args.max_steps or max(1, int(steps_per_epoch * args.epochs))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    tag = args.model.rstrip("/").replace("/", "_")
    out_dir = os.path.join(HERE, "adapters", os.path.basename(tag) if os.path.isdir(args.model) else tag)
    log = dict(model=args.model, args=vars(args), steps=[], val=[])
    best, step, t0 = -1.0, 0, time.time()
    model.train()
    done = False
    while not done:
        micro = 0
        for ids, att, lab in batches(train, args.bs, tok.pad_token_id):
            ids, att, lab = ids.to(dev), att.to(dev), lab.to(dev)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / args.grad_accum
            loss.backward()
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0 or step == total:
                log["steps"].append(dict(step=step, loss=float(loss) * args.grad_accum, lr=sched.get_last_lr()[0], sec=time.time() - t0))
                print(f"step {step}/{total} loss {float(loss) * args.grad_accum:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if step % steps_per_epoch == 0 or step == total:
                model.eval()
                dec = [classify(tok, model, it)[0] for it in val]
                m = metrics(val, dec)
                m["step"] = step
                log["val"].append(m)
                print(f"  val F1 {m['f1']:.3f} prec {m['precision']:.3f} rec {m['recall']:.3f}", flush=True)
                if m["f1"] > best:
                    best = m["f1"]; model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
                model.train()
            if step >= total:
                done = True
                break
    log["best_val_f1"] = best; log["adapter"] = out_dir; log["train_seconds"] = time.time() - t0
    if dev.type == "cuda":
        log["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    os.makedirs(os.path.join(HERE, "..", "results"), exist_ok=True)
    json.dump(log, open(os.path.join(HERE, "..", "results", f"lora_{os.path.basename(tag)}.json"), "w"), indent=1)
    print("best val F1", best, "adapter saved to", out_dir)


if __name__ == "__main__":
    main()
