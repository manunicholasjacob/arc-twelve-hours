"""Instrumented NVARC solver.

The solving logic is the ARC Prize 2025 winning solution (NVARC): a grid-SFT'd
Qwen3 with per-task LoRA test-time training, augmented decoding through a custom
depth-first beam, and augmentation re-scoring for candidate selection. That part
is not this project's contribution and is kept faithful to the original so that
measurements taken here describe the real system.

What is added:

  * a per-task telemetry record covering every stage boundary, so the cost of a
    task is decomposed rather than lumped into one wall-clock number;
  * per-decode-batch candidate logs, which let a smaller decode budget be
    *replayed* offline instead of re-run on the GPU;
  * a label-free screening block, computed straight after the first decode batch
    from quantities the pipeline already produces and currently throws away;
  * config knobs on the two budget axes (TTT augmentations, decode batches) so
    the budget-response curve can be swept.

Correctness is evaluated inline when the split has published solutions, which is
only the case off the private leaderboard.
"""
from unsloth import FastLanguageModel, UnslothTrainingArguments, UnslothTrainer
from arc_loader import ArcDataset, QwenFormatter
from arc_paths import find_data, find_model

import gc
import os
import io
import json
import time
import torch
import hashlib
import numpy as np
from datasets import Dataset
from collections import defaultdict

from typing import Any, Union
from transformers import DataCollatorForLanguageModeling

import logging
from contextlib import redirect_stdout, redirect_stderr

from peft import get_peft_model_state_dict, set_peft_model_state_dict

import bz2
import pickle

logging.disable(logging.WARNING)

ARC_VOCAB = {
    "0": 0, "1": 1, "2": 2, "3": 3, "4": 4,
    "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "Ċ": 10, "<|im_end|>": 15,
}

ARC_TOKENS = list(ARC_VOCAB.values())
USER_TOKEN_ID = 11
ASSISTANT_TOKEN_ID = 12
PAD_ID = 13
EOS_ID = 15


def cfg(name, default, cast=str):
    v = os.getenv("ARCB_" + name)
    return default if v is None or v == "" else cast(v)


N_TRAIN_AUG = cfg("N_TRAIN_AUG", 16, int)        # TTT budget axis
N_BATCH_GROUPS = cfg("N_BATCH_GROUPS", 4, int)   # decode budget axis
# Number of colour permutations used for DECODING. NVARC uses 2, which crosses
# with transpose and 3 rotations to give 16 augmented views of each test input,
# consumed as 4 batches of 4. The reference run used only 8.7 h of its 11.8 h
# budget, so more views are affordable, and both the oracle and the vote improve
# monotonically with decode batches (23.0 -> 30.3 -> 35.0 -> 36.8 oracle).
DECODE_AUG_N = cfg("DECODE_AUG_N", 2, int)
TASK_SECONDS = cfg("TASK_SECONDS", 1200.0, float)

# Proportional-share cap. Instead of a constant per-task cap, recompute it from
# what is actually left: cap = alpha * (time remaining) * (workers) / (tasks left).
# alpha < 1 because the loss around the optimal cap is asymmetric — overshooting
# starves the queue tail, which scores zero, while undershooting only gives up the
# shallow slope of the solve-cost CDF. Setting alpha = 0 restores the fixed cap.
CAP_ALPHA = cfg("CAP_ALPHA", 0.0, float)
CAP_MIN = cfg("CAP_MIN", 120.0, float)
CAP_MAX = cfg("CAP_MAX", 1800.0, float)
N_WORKERS = cfg("GPUS", 4, int)

DFS_SECONDS = cfg("DFS_SECONDS", 540.0, float)
MODEL_PATH = cfg("MODEL", "/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1")
TRACE_DIR = cfg("TRACE", "/kaggle/working/trace")
LORA_R = cfg("LORA_R", 256, int)
SCORE_TRUTH = cfg("SCORE_TRUTH", 0, int)
MAX_CONSECUTIVE_FAILURES = cfg("MAX_FAILS", 4, int)
# Staged allocation: spend STAGE1_AUG of the N_TRAIN_AUG training budget,
# decode one batch, and only finish tasks whose cheap evidence clears
# SCREEN_MIN_CAND candidates. 0 disables staging (single-shot, as NVARC).
STAGE1_AUG = cfg("STAGE1_AUG", 0, int)
SCREEN_MIN_CAND = cfg("SCREEN_MIN_CAND", 1, int)

# Staging constructs a fresh trainer per stage, which resets the AdamW moments
# and RESTARTS the cosine learning-rate schedule. A promoted task therefore runs
# two decaying schedules where an unstaged task runs one, and that is a second
# difference between the configurations on top of the schedule change itself.
# Setting both configurations to a constant learning rate removes it, at the cost
# of deviating from the published cosine schedule in the same way on both sides —
# which keeps them comparable to each other, which is what the paired design
# needs. "cosine" reproduces the original exactly.
LR_SCHED = cfg("LR_SCHED", "cosine")
WARMUP_RATIO = cfg("WARMUP_RATIO", 0.1, float)


def proportional_cap(queue, end_time, now):
    """Per-task cap implied by the budget still available, in seconds.

    Self-correcting: a run of slow tasks shrinks the cap for everything after
    them, so the tail is still reached. A fixed cap cannot do that, which is why
    an unlucky ordering costs a fixed-cap run the whole tail.
    """
    if CAP_ALPHA <= 0:
        return TASK_SECONDS
    try:
        left = max(1, queue.qsize() - N_WORKERS + 1)   # discount the poison pills
    except NotImplementedError:
        return TASK_SECONDS
    remaining = max(0.0, end_time - now)
    cap = CAP_ALPHA * remaining * N_WORKERS / left
    return float(min(CAP_MAX, max(CAP_MIN, cap)))


class UnslothFixedTrainer(UnslothTrainer):
    # https://github.com/unslothai/unsloth/issues/2435
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if self.label_smoother is not None and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None
        outputs = model(**inputs)
        if labels is not None:
            unwrapped_model = self.accelerator.unwrap_model(model)
            if hasattr(unwrapped_model, "_get_name") and "unsloth" in unwrapped_model._get_name().lower():
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)
        else:
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
        if hasattr(loss, "clone"):
            loss = loss.clone()
        if self.accelerator.num_processes > 1:
            loss = loss * self.accelerator.num_processes
        return (loss, outputs) if return_outputs else loss


class QwenDataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):
    def torch_call(self, examples: list[Union[list[int], Any, dict[str, Any]]]) -> dict[str, Any]:
        batch = super().torch_call(examples)
        for i in range(len(examples)):
            labels = batch["input_ids"][i].clone()
            user_start_idx = np.where(labels == USER_TOKEN_ID)[0].tolist()
            assistant_start_idx = np.where(labels == ASSISTANT_TOKEN_ID)[0].tolist()
            start_idx = sorted(user_start_idx + assistant_start_idx)
            end_idx = np.where(labels == EOS_ID)[0]
            batch["labels"][i, :] = -100
            for j, (start, end) in enumerate(zip(start_idx, end_idx)):
                assert start < end
                if j % 2 == 1:
                    start += 2
                    end += 1
                    batch["labels"][i, start:end] = labels[start:end]
        return batch


def turbo_dfs(model, logits, max_new_tokens, max_score, scores, pos, cache,
              start_time, end_time, dfs_seconds) -> dict:
    n = logits.size(0)
    nll = torch.tensor(scores, dtype=torch.float32).view(n, 1) - logits.float().cpu().log_softmax(-1)
    suffixes = defaultdict(list)
    candidates = dict()

    for i in range(n):
        candidates[i] = []
        for t in ARC_TOKENS:
            score = nll[i, t].item()
            if score < max_score:
                if t == EOS_ID:
                    suffixes[i].append((score, [t]))
                elif max_new_tokens > 1:
                    candidates[i].append((score, t))

    for i in range(n):
        candidates[i] = sorted(candidates[i], key=lambda x: x[0])

    while time.time() - start_time < dfs_seconds and time.time() < end_time:
        batch_tokens = []
        batch_scores = []
        num_alive_beams = 0
        for i in range(n):
            if len(candidates[i]) == 0:
                batch_tokens.append(PAD_ID)
                batch_scores.append(1000)
            else:
                score, t = candidates[i].pop(0)
                batch_tokens.append(t)
                batch_scores.append(score)
                num_alive_beams += 1
        if num_alive_beams == 0:
            break

        outputs = model(
            input_ids=torch.tensor(batch_tokens, device=model.device, dtype=torch.long).view(-1, 1),
            position_ids=torch.full((n, 1), pos, device=model.device),
            past_key_values=cache,
            return_dict=True,
            use_cache=True,
        )

        next_suffixes = turbo_dfs(
            model, logits=outputs.logits[:, -1], max_new_tokens=max_new_tokens - 1,
            max_score=max_score, scores=batch_scores, pos=pos + 1,
            cache=outputs.past_key_values, start_time=start_time, end_time=end_time,
            dfs_seconds=dfs_seconds,
        )
        for batch_id, beams in next_suffixes.items():
            for score, suffix_tokens in beams:
                suffix_tokens.insert(0, batch_tokens[batch_id])
                suffixes[batch_id].append((score, suffix_tokens))

    return suffixes


@torch.no_grad()
def inference_turbo_dfs(model, prefix_tokens, max_new_tokens, max_score, end_time, dfs_seconds):
    input_ids = torch.tensor(prefix_tokens, device=model.device, dtype=torch.long)
    outputs = model(input_ids=input_ids, return_dict=True, use_cache=True)
    suffixes = turbo_dfs(
        model, logits=outputs.logits[:, -1], max_new_tokens=max_new_tokens,
        max_score=max_score, scores=[0.0] * input_ids.size(0), pos=input_ids.size(1),
        cache=outputs.past_key_values, start_time=time.time(), end_time=end_time,
        dfs_seconds=dfs_seconds,
    )
    result = []
    for batch_id, beams in suffixes.items():
        result.append((batch_id, sorted(beams, key=lambda x: x[0])))
    return result


@torch.no_grad()
def calc_scores(queries, answers, tokenizer, model):
    batch_query_tokens, batch_answer_tokens, batch_tokens, batch_lengths = [], [], [], []
    for query, answer in zip(queries, answers):
        query_tokens = tokenizer.encode(query)
        answer_tokens = tokenizer.encode(answer)
        tokens = query_tokens + answer_tokens
        batch_query_tokens.append(query_tokens)
        batch_answer_tokens.append(answer_tokens)
        batch_tokens.append(tokens)
        batch_lengths.append(len(tokens))
    max_len = max(batch_lengths)
    padded_tokens = [t + [PAD_ID] * (max_len - len(t)) for t in batch_tokens]
    input_ids = torch.tensor(padded_tokens, device=model.device, dtype=torch.long)
    outputs = model(input_ids=input_ids, return_dict=True, use_cache=True)
    batch_logits = outputs.logits.float().cpu().log_softmax(-1)
    result = []
    for logits, query_tokens, answer_tokens in zip(batch_logits, batch_query_tokens, batch_answer_tokens):
        ql = len(query_tokens)
        answer_logits = logits[ql - 1:ql - 1 + len(answer_tokens)]
        answer_score = answer_logits[torch.arange(len(answer_tokens)), answer_tokens].sum()
        result.append(-answer_score.item())
    return result


def ghash(a):
    a = np.asarray(a)
    return hashlib.sha1(f"{a.shape}".encode() + a.astype(np.int8).tobytes()).hexdigest()[:16]


def screen_features(batches):
    """Label-free difficulty summary from the decode batches seen so far.

    Every quantity here is already computed by the pipeline for candidate
    selection. Nothing about the answer is used. The point of pulling them out
    separately is that they are available *early* — after one batch out of four —
    which is what makes them usable to decide whether to keep funding a task.
    """
    cands = [c for b in batches for c in b["cands"]]
    if not cands:
        return {"n_cand": 0, "n_distinct": 0, "best_beam": None,
                "top_aug_mean": None, "aug_spread": None, "top_share": 0.0}
    beams = [c["beam"] for c in cands]
    order = int(np.argmin(beams))
    hashes = [c["hash"] for c in cands]
    uniq = {}
    for c in cands:
        uniq.setdefault(c["hash"], []).append(c)
    top_hash = hashes[order]
    aug_all = [float(np.mean(c["aug"])) for c in cands if c["aug"]]
    return {
        "n_cand": len(cands),
        "n_distinct": len(uniq),
        "best_beam": float(min(beams)),
        "top_aug_mean": float(np.mean(uniq[top_hash][0]["aug"])) if uniq[top_hash][0]["aug"] else None,
        "aug_spread": float(np.std(aug_all)) if len(aug_all) > 1 else 0.0,
        # fraction of candidates agreeing with the best one: a consensus measure
        "top_share": len(uniq[top_hash]) / len(cands),
    }


def worker(rank, queue, end_time):

    peft_params = dict(
        r=LORA_R,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                        "up_proj", "down_proj", "embed_tokens", "lm_head"],
        lora_alpha=32, lora_dropout=0.0, bias="none",
        use_gradient_checkpointing=False, random_state=42,
        use_rslora=True, loftq_config=None,
    )
    train_args = dict(
        per_device_eval_batch_size=1, per_device_train_batch_size=1,
        gradient_accumulation_steps=1, num_train_epochs=1,
        warmup_steps=0, warmup_ratio=WARMUP_RATIO, max_grad_norm=1.0,
        learning_rate=5e-5, optim="adamw_torch", weight_decay=0.0,
        lr_scheduler_type=LR_SCHED, seed=42, report_to="none",
        save_strategy="no", eval_strategy="no", logging_strategy="steps",
        logging_steps=4,
        fp16=False, bf16=True, fsdp="", ddp_find_unused_parameters=False,
        dataloader_num_workers=0, gradient_checkpointing=False,
    )
    max_seq_length = 8192

    model_dir = find_model(MODEL_PATH)
    if rank == 0:
        print(f"[Rank 0] model dir: {model_dir}", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_dir, full_finetuning=False, load_in_4bit=False,
        local_files_only=True, use_gradient_checkpointing=False,
        max_seq_length=max_seq_length,
    )
    model = FastLanguageModel.get_peft_model(model, **peft_params)
    for name, param in model.named_parameters():
        if param.dtype == torch.float32:
            param.data = param.data.to(torch.bfloat16)

    default_weights = get_peft_model_state_dict(model, adapter_name="default")
    default_weights = {k: v.clone().detach() for k, v in default_weights.items()}

    collator = QwenDataCollatorForCompletionOnlyLM(tokenizer=tokenizer, mlm=False)
    formatter = QwenFormatter(tokenizer=tokenizer)
    max_new_tokens = formatter.max_new_tokens()
    max_score = -np.log(0.2)

    rerun_mode = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
    base = find_data()
    test_path = os.path.join(
        base, "arc-agi_test_challenges.json" if rerun_mode else "arc-agi_evaluation_challenges.json")
    sol_path = os.path.join(base, "arc-agi_evaluation_solutions.json")
    truth = {}
    truth_grids = {}
    if not rerun_mode and os.path.exists(sol_path):
        with open(sol_path) as f:
            sols = json.load(f)
        truth = {k: [ghash(g) for g in v] for k, v in sols.items()}
        if SCORE_TRUTH:
            truth_grids = sols

    arc_test_set = ArcDataset.from_file(test_path)

    dir_outputs = cfg("OUTPUTS", "/kaggle/inference_outputs")
    os.makedirs(dir_outputs, exist_ok=True)
    os.makedirs(TRACE_DIR, exist_ok=True)
    trace_file = open(os.path.join(TRACE_DIR, f"rank{rank}.jsonl"), "a", buffering=1)

    t_worker0 = time.time()
    order = 0
    consecutive_failures = 0

    def solve_one(key, pass_idx, order):
        """One task, start to finish.

        Split out of the loop so that a failure here costs a single task
        instead of every task still queued. With a 12 h deadline and no
        retry, one unhandled exception used to end the run for that GPU.
        """
        nonlocal model
        start_time = time.time()
        task_cap = proportional_cap(queue, end_time, start_time)
        try:
            q_left = queue.qsize()
        except NotImplementedError:
            q_left = -1
        rec = {"key": key, "pass": pass_idx, "rank": rank, "order": order,
               "t_get": round(time.time() - t_worker0, 2),
               "n_train_aug": N_TRAIN_AUG, "n_batch_groups": N_BATCH_GROUPS,
               "lora_r": LORA_R, "task_seconds": round(task_cap, 1),
               "cap_alpha": CAP_ALPHA, "queue_left": q_left,
               "time_left": round(max(0.0, end_time - start_time), 1),
               "batches": [], "stopped": "complete"}

        # ---------------------------------------------------------- TTT
        torch.cuda.reset_peak_memory_stats()
        set_peft_model_state_dict(model, default_weights.copy(), adapter_name="default")
        puzzle_ds = arc_test_set.change_keys([key])
        puzzle_ds_multi = puzzle_ds.split_multi_replies()

        ttt_log = {"n_samples": 0, "seconds": 0.0, "chunks": [],
                   "train_loss": float("nan"), "loss_history": [],
                   "peak_mem_mb": 0, "prompt_tokens": 0}

        # Build the FULL training set once, then hand slices of it to run_ttt.
        # A staged run therefore trains on exactly the same samples in exactly the
        # same order as an unstaged one — it just pauses in the middle to look.
        # Generating a fresh augmentation per stage instead would change the
        # training data as well as its timing, and any difference in outcome
        # could no longer be attributed to the schedule.
        full_ds = puzzle_ds.augment(n=N_TRAIN_AUG, shfl_keys=True, seed=1 + 977 * pass_idx)
        full_ds = full_ds.cut_to_len(formatter=formatter, name="text", max_len=max_seq_length)
        full_list = full_ds.as_list(formatter)

        def run_ttt(lst, tag):
            """Train on a slice of this task's augmented demonstrations.

            The adapter is NOT reset between calls, so a second call continues
            training the first one's adapter instead of starting over. That is
            what makes a cheap screening stage free: its gradient work is kept
            rather than thrown away.
            """
            nonlocal model
            if not lst:
                return
            t0 = time.time()
            model = FastLanguageModel.for_training(model)
            with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):
                trainer = UnslothFixedTrainer(
                    model=model, tokenizer=tokenizer, data_collator=collator,
                    dataset_text_field="text", max_seq_length=max_seq_length,
                    train_dataset=Dataset.from_list(lst),
                    args=UnslothTrainingArguments(**train_args),
                )
                st = trainer.train()
                hist = [h for h in trainer.state.log_history if "loss" in h]
                model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
                del trainer
            model = FastLanguageModel.for_inference(model)
            gc.collect()
            torch.cuda.empty_cache()
            ttt_log["n_samples"] += len(lst)
            ttt_log["seconds"] = round(ttt_log["seconds"] + time.time() - t0, 2)
            ttt_log["train_loss"] = float(st.metrics.get("train_loss", float("nan")))
            ttt_log["loss_history"] += [round(float(h["loss"]), 5) for h in hist]
            ttt_log["peak_mem_mb"] = max(
                ttt_log["peak_mem_mb"], int(torch.cuda.max_memory_allocated() // 1024 ** 2))
            if not ttt_log["prompt_tokens"]:
                ttt_log["prompt_tokens"] = int(np.mean(
                    [len(tokenizer.encode(x["text"])) for x in lst[:4]]))
            ttt_log["chunks"].append({"tag": tag, "n_samples": len(lst),
                                      "seconds": round(time.time() - t0, 2)})

        # ---------------------------------------------------------- decode setup
        eval_ds = puzzle_ds_multi.augment(n=DECODE_AUG_N, seed=2 + 977 * pass_idx)
        eval_ds = eval_ds.cut_to_len(formatter=formatter, name="input",
                                     max_len=max_seq_length - max_new_tokens)

        test_id_to_subkeys = defaultdict(list)
        for subkey in sorted(eval_ds.keys):
            test_id = subkey.split(".")[0].split("_")[1]
            test_id_to_subkeys[test_id].append(subkey)

        # NVARC's grouping for the first 16 views, kept bit-identical so that
        # DECODE_AUG_N=2 reproduces the original exactly. Extra views beyond the
        # first 16 are grouped in fours after it, so raising DECODE_AUG_N only
        # ever appends batches and never reshuffles the existing ones.
        groups = defaultdict(list)
        for test_id, subkeys in test_id_to_subkeys.items():
            for gi, offs in enumerate(((0, 4), (2, 6), (8, 12), (10, 14))):
                batch = []
                for offset in offs:
                    batch.extend(subkeys[offset:offset + 2])
                if batch:
                    groups[gi].append(batch)
            extra = subkeys[16:]
            for j in range(0, len(extra), 4):
                chunk = extra[j:j + 4]
                if chunk:
                    groups[4 + j // 4].append(chunk)
        batches = []
        for gi in range(N_BATCH_GROUPS):
            batches.extend(groups.get(gi, []))

        known_scores = {}
        dec_seconds = [0.0]

        # Flat record index -> decode-group index. One record is emitted per
        # (group, test output), so the flat index conflates the two whenever a
        # task has more than one output — which 41% of them do.
        group_of = {}
        _seen = defaultdict(int)
        for _i, _sk in enumerate(batches):
            _ti = _sk[0].split(".")[0].split("_")[1] if _sk else "?"
            group_of[_i] = _seen[_ti]
            _seen[_ti] += 1

        def decode_batches(batch_list, first_index):
            """Decode a slice of the batch schedule. Returns False if time ran out.

            Split out of one long loop so that training can happen between
            slices: a staged budget decodes once, decides, and only then spends
            the rest of its training.
            """
            t_dec0 = time.time()
            with torch.inference_mode():
                for off, subkeys in enumerate(batch_list):
                    bi = first_index + off
                    if time.time() - start_time > task_cap:
                        rec["stopped"] = "task_timeout"
                        dec_seconds[0] += time.time() - t_dec0
                        return False
                    if time.time() > end_time:
                        rec["stopped"] = "global_deadline"
                        dec_seconds[0] += time.time() - t_dec0
                        return False

                    t_b0 = time.time()
                    tokens = [tokenizer.encode(eval_ds.get(sk, formatter)["input"])
                              for sk in subkeys]
                    dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens,
                                                     max_score, end_time, DFS_SECONDS)

                    brec = {"i": bi, "g": group_of[bi], "cands": []}
                    for subkey_id, scored_beams in dfs_result:
                        subkey = subkeys[subkey_id]
                        bk = subkey.split(".")[0]
                        test_idx = int(bk.split("_")[1])
                        base_id = bk.split("_")[0]
                        decoded_result = []
                        for beam_score, tks in scored_beams:
                            array = formatter.convert_tokens_to_array(tks)
                            if array is None:
                                continue
                            solution = puzzle_ds_multi.invert_mod(array, subkey, inv_perm=True)
                            grid_id = (bk, tuple(map(tuple, solution)))
                            if grid_id in known_scores:
                                augmented_scores = known_scores[grid_id]
                            else:
                                aug_dataset = ArcDataset(
                                    keys=[bk], queries={bk: puzzle_ds_multi.queries.get(bk)},
                                    replies={bk: [solution.tolist()]},
                                )
                                aug_dataset = aug_dataset.augment(seed=hash(bk) % 1024 ** 2)
                                aug_dataset = aug_dataset.cut_to_len(
                                    formatter=formatter, name="input",
                                    max_len=max_seq_length - max_new_tokens)
                                aq, aa = [], []
                                for s in aug_dataset.as_list(formatter):
                                    aq.append(s["input"])
                                    aa.append(s["reply"])
                                augmented_scores = (calc_scores(aq[:4], aa[:4], tokenizer, model)
                                                    + calc_scores(aq[4:], aa[4:], tokenizer, model))
                                known_scores[grid_id] = augmented_scores

                            h = ghash(solution)
                            corr = None
                            if truth.get(base_id) and test_idx < len(truth[base_id]):
                                corr = bool(h == truth[base_id][test_idx])
                            brec["cands"].append({
                                "sub": subkey, "test_idx": test_idx,
                                "beam": round(float(beam_score), 5),
                                "aug": [round(float(s), 5) for s in augmented_scores],
                                "hash": h, "shape": list(np.shape(solution)), "correct": corr,
                            })
                            decoded_result.append({
                                "beam_score": beam_score,
                                "score_aug": augmented_scores,
                                "solution": solution,
                            })
                        if decoded_result:
                            fname = subkey if pass_idx == 0 else f"{subkey}.p{pass_idx}"
                            with bz2.BZ2File(os.path.join(dir_outputs, fname), "w") as f:
                                pickle.dump(decoded_result, f)

                    brec["seconds"] = round(time.time() - t_b0, 2)
                    rec["batches"].append(brec)
                    if group_of.get(bi, 0) == 0:
                        rec["screen_after_1"] = screen_features(
                            [b for b in rec["batches"] if b.get("g", 0) == 0])
            dec_seconds[0] += time.time() - t_dec0
            return True

        # --------------------------------------------- staged or single-shot
        # Staged: spend a small slice of the training budget, decode one batch,
        # and only finish the task if that cheap evidence looks like anything.
        # Justified by measurement rather than intuition: training degrades the
        # tasks it cannot solve (dNLL +5.37, p=0.012), a majority of tasks are
        # never solved at any budget, and the candidate count after one cheap
        # decode predicts solvability out of sample at AUC 0.70.
        staged = 0 < STAGE1_AUG < N_TRAIN_AUG and len(batches) > 1
        rec["staged"] = bool(staged)
        if staged:
            n1 = max(1, len(full_list) * STAGE1_AUG // N_TRAIN_AUG)
            run_ttt(full_list[:n1], "probe")
            # Group 0 for EVERY test output. `batches` is laid out group-major,
            # so the first len(groups[0]) records are exactly that. Slicing [:1]
            # would probe only the first output of a multi-output task and screen
            # the rest on no evidence at all.
            n_probe = max(1, len(groups.get(0, [])))
            alive = decode_batches(batches[:n_probe], 0)
            screen = rec.get("screen_after_1") or screen_features(rec["batches"])
            promote = screen["n_cand"] >= SCREEN_MIN_CAND
            rec["screen_decision"] = {"n_cand": screen["n_cand"],
                                      "threshold": SCREEN_MIN_CAND, "promoted": bool(promote)}
            if alive and promote:
                run_ttt(full_list[n1:], "promote")
                decode_batches(batches[n_probe:], n_probe)
            elif alive:
                rec["stopped"] = "screened_out"
        else:
            run_ttt(full_list, "single")
            decode_batches(batches, 0)

        rec["ttt"] = ttt_log

        # ------------------------------------------- ground-truth likelihood
        # A diagnostic, not something a submission could do: score the *correct*
        # answer under the finished adapter. Continuous, so a dose-response curve
        # is readable at small n where a binary solve count is not. Off by
        # default; only meaningful where solutions are published.
        if SCORE_TRUTH and truth_grids.get(key):
            t_s0 = time.time()
            scores = {}
            for sk in puzzle_ds_multi.keys:
                ti = int(sk.split("_")[1])
                grids = truth_grids[key]
                if ti >= len(grids):
                    continue
                gt = ArcDataset(keys=[sk],
                                queries={sk: puzzle_ds_multi.queries.get(sk)},
                                replies={sk: [grids[ti]]})
                gt = gt.augment(seed=7)
                gt = gt.cut_to_len(formatter=formatter, name="input",
                                   max_len=max_seq_length - max_new_tokens)
                q, an = [], []
                for s in gt.as_list(formatter):
                    q.append(s["input"])
                    an.append(s["reply"])
                with torch.inference_mode():
                    vals = (calc_scores(q[:4], an[:4], tokenizer, model)
                            + calc_scores(q[4:], an[4:], tokenizer, model))
                scores[ti] = [round(float(v), 4) for v in vals]
            vals_all = [v for vs in scores.values() for v in vs]
            rec["truth_nll"] = {
                "per_test": scores,
                "mean": round(float(np.mean(vals_all)), 4) if vals_all else None,
                "best": round(float(np.min(vals_all)), 4) if vals_all else None,
                "seconds": round(time.time() - t_s0, 2),
            }

        rec["decode_seconds"] = round(dec_seconds[0], 2)
        rec["total_seconds"] = round(time.time() - start_time, 2)
        rec["decode_peak_mem_mb"] = int(torch.cuda.max_memory_allocated() // 1024 ** 2)
        rec["screen_final"] = screen_features(rec["batches"])
        rec["n_test"] = len(puzzle_ds_multi.keys)
        rec["any_correct"] = any(c.get("correct") for b in rec["batches"] for c in b["cands"])
        trace_file.write(json.dumps(rec) + "\n")
        print(f"[Rank {rank}] {key} ttt={ttt_log['seconds']}s dec={rec['decode_seconds']}s "
              f"tot={rec['total_seconds']}s cands={rec['screen_final']['n_cand']} "
              f"hit={rec['any_correct']} {'STAGED' if staged else ''}"
              f"{'' if not staged else ('promoted' if rec['screen_decision']['promoted'] else 'SCREENED-OUT')}",
              flush=True)

    while not queue.empty():
        if time.time() > end_time:
            print(f"[Rank {rank}] global deadline reached, {queue.qsize()} tasks unserved", flush=True)
            break
        key = queue.get()
        if key is None:
            break

        # "<task>#p<k>" marks a repeat pass: same task, different augmentation
        # seed, results written under a distinct filename so the decoder pools
        # both passes instead of the second overwriting the first.
        pass_idx = 0
        if "#p" in key:
            key, _, tag = key.partition("#p")
            pass_idx = int(tag)

        try:
            solve_one(key, pass_idx, order)
            consecutive_failures = 0
        except Exception as exc:                    # never let one task end the run
            import traceback
            consecutive_failures += 1
            print(f"[Rank {rank}] TASK FAILED {key} pass={pass_idx}: "
                  f"{type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            trace_file.write(json.dumps({"key": key, "pass": pass_idx,
                                         "rank": rank, "order": order,
                                         "error": f"{type(exc).__name__}: {exc}"}) + "\n")
            gc.collect()
            torch.cuda.empty_cache()
            # Isolating failures is right for a bad task; it is wrong for a bad
            # environment, where every task fails identically and the loop would
            # spend the whole budget rediscovering that. Stop after a run of them.
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                print(f"[Rank {rank}] {consecutive_failures} consecutive failures — "
                      f"this is environmental, not task-specific. Stopping.", flush=True)
                break
        order += 1

    # How much of the queue never got served: the tail of a FIFO queue under a
    # hard global deadline. Read the size rather than draining it — draining
    # would steal work from the other three ranks that are still running.
    try:
        left = queue.qsize()
    except NotImplementedError:
        left = -1
    trace_file.write(json.dumps({"rank": rank, "queue_left_at_exit": left,
                                 "tasks_served": order,
                                 "worker_seconds": round(time.time() - t_worker0, 2)}) + "\n")
    trace_file.close()
