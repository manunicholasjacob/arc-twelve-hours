"""Generate numbers.tex and the result tables for the manuscript.

Every number the paper prints comes from here. Inputs: results/*.json from this repo, the
data/ traces, and the arc-budget symbolic theory output. Values that only the arc-budget scripts
compute (selection-miss ranks) are read from that repository's check.py output and are listed as
such in VERIFICATION_LOG.md.

    python src/make_numbers.py --out <manuscript>/src
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda f: json.load(open(os.path.join(HERE, "results", f)))


def fmt(x, d=2):
    return f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    M = {}

    # ---------------------------------------------------------------- traces
    ref = [r for r in json.load(open(os.path.join(HERE, "data", "reference_full_trace.json")))["records"]
           if "ttt" in r]
    stg = [r for r in json.load(open(os.path.join(HERE, "data", "staged_full_trace.json")))["records"]
           if "ttt" in r]
    tot = np.array([r["total_seconds"] for r in ref])
    ttt = np.array([r["ttt"]["seconds"] for r in ref])
    hit = np.array([bool(r.get("any_correct")) for r in ref])
    M["refN"] = len(ref)
    M["refCorrectTasks"] = int(hit.sum())
    M["refMeanSec"] = f"{tot.mean():.0f}"
    M["refMeanTTT"] = f"{ttt.mean():.0f}"
    M["refTTTShare"] = f"{100*ttt.sum()/tot.sum():.0f}"
    M["refGPUh"] = fmt(tot.sum() / 3600)
    M["refCapped"] = sum(1 for r in ref if r["stopped"] == "task_timeout")
    M["multiOut"] = sum(1 for r in ref if (r.get("n_test") or 1) > 1)

    e = R("e3_e4.json")
    M["shareNever"], M["shareNeverLo"], M["shareNeverHi"] = [fmt(100 * v, 1) for v in e["e4_share_never"]]
    for k, tag in (("total seconds", "Run"), ("prompt tokens", "Tok"), ("TTT seconds", "TTT")):
        v, lo, hi = e[f"e4_auc_{k}"]
        M[f"auc{tag}"], M[f"auc{tag}Lo"], M[f"auc{tag}Hi"] = fmt(v, 3), fmt(lo, 3), fmt(hi, 3)
    q = np.argsort(np.argsort(tot)) * 4 // len(tot)
    M["qOneShare"] = fmt(100 * tot[q == 0].sum() / tot.sum(), 1)
    M["qFourShare"] = fmt(100 * tot[q == 3].sum() / tot.sum(), 1)
    M["qOneSolved"] = int(hit[q == 0].sum())
    M["qFourSolved"] = int(hit[q == 3].sum())
    M["headroom"], M["headroomLo"], M["headroomHi"] = [fmt(v) for v in e["e4_headroom"]]
    M["probmulGain"], M["probmulGainLo"], M["probmulGainHi"] = [fmt(v) for v in e["e4_probmul_gain"]]
    M["dnllNever"], M["dnllNeverLo"], M["dnllNeverHi"] = [fmt(v) for v in e["e4_dnll_never solved"][:3]]
    M["nNever"] = e["e4_dnll_never solved"][3]
    M["dnllSolved"], M["dnllSolvedLo"], M["dnllSolvedHi"] = [fmt(v) for v in e["e4_dnll_solved at some budget"][:3]]
    M["nSolvedLadder"] = e["e4_dnll_solved at some budget"][3]
    for tag, key in (("LFour", "e4_fit_L4"), ("Ahundred", "e4_fit_A100")):
        c, m, r2, lo, hi = e[key]
        M[f"rsq{tag}"], M[f"rsq{tag}Lo"], M[f"rsq{tag}Hi"] = fmt(r2, 3), fmt(lo, 3), fmt(hi, 3)
    M["lenRatio"], M["lenRatioLo"], M["lenRatioHi"] = [fmt(v, 1) for v in e["e4_ratio"]]

    # ---- selection misses, recounted independently of arc-budget's gpu_trace.py
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from e3_e4_intervals import group_index, task_credit
    miss, rank3 = 0, 0
    for r in ref:
        if task_credit(r, oracle=True) > task_credit(r):
            miss += 1
            byt = defaultdict(lambda: defaultdict(list))
            for b, g in group_index(r["batches"]):
                if g < 4:
                    for c in b["cands"]:
                        byt[c["test_idx"]][c["hash"]].append(c)
            for groups in byt.values():
                sc = sorted(((len(cs) - np.mean([np.mean(c["aug"]) for c in cs]),
                              any(c.get("correct") for c in cs)) for cs in groups.values()),
                            key=lambda x: -x[0])
                pos = [i + 1 for i, (_, cor) in enumerate(sc) if cor]
                if pos and pos[0] == 3:
                    rank3 += 1
                    break
    M["selMiss"], M["selRankThree"] = miss, rank3

    # ---- staged, E3
    for lab, tag in (("all tasks", "All"), ("single-output tasks (probe bug-free)", "Single"),
                     ("multi-output tasks (probe saw output 0 only)", "Multi")):
        d = e["e3"][lab]
        M[f"st{tag}N"] = d["n"]
        M[f"st{tag}Ref"] = d["ref"]
        M[f"st{tag}Staged"] = d["staged"]
        M[f"st{tag}Gain"] = d["gained"]
        M[f"st{tag}Lost"] = d["lost"]
        M[f"st{tag}P"] = fmt(d["p"], 3)
        M[f"st{tag}LostPct"] = fmt(100 * d["lost_fraction"][0], 1)
        M[f"st{tag}LostLo"] = fmt(100 * d["lost_fraction"][1], 1)
        M[f"st{tag}LostHi"] = fmt(100 * d["lost_fraction"][2], 1)
        M[f"st{tag}Screened"] = d["screened_solvable"]
        M[f"st{tag}ScreenedPct"] = fmt(100 * d["screened_solvable"] / d["ref"], 1)
        M[f"st{tag}Wall"] = fmt(-100 * d["wall_clock_change"], 1)
    sk = {r["key"]: r for r in stg}
    M["stScreenedOut"] = sum(1 for r in stg if not r.get("screen_decision", {}).get("promoted", True))
    M["stRecall"] = sum(1 for r in ref if r.get("any_correct")
                        and sk[r["key"]].get("screen_decision", {}).get("promoted", True))
    rs, ss = tot.sum(), sum(r["total_seconds"] for r in stg)
    M["stSolvesPerHour"] = fmt(100 * ((M["stAllStaged"] / ss) / (M["stAllRef"] / rs) - 1), 1)

    # ---- TTT ladder
    sweep = [json.loads(l) for l in open(os.path.join(HERE, "data", "ttt_sweep.jsonl")) if l.strip()]
    by = defaultdict(dict)
    for s in sweep:
        by[s["key"]][s["sweep_aug"]] = s
    keys = sorted(by)
    settings = sorted({b for k in keys for b in by[k]})
    common = [k for k in keys if all(b in by[k] for b in settings)]
    loss = {b: float(np.median([by[k][b]["ttt"]["train_loss"] for k in common])) for b in settings}
    M["ladderN"] = len(common)
    M["ladderLossLo"], M["ladderLossHi"] = fmt(loss[settings[-1]], 4), fmt(loss[settings[0]], 4)
    M["ladderLossRatio"] = fmt(loss[settings[0]] / loss[settings[-1]], 1)
    M["ladderSpan"] = f"{settings[-1] // settings[0]}"
    never = [k for k in common if not any(by[k][b].get("any_correct") for b in settings)]
    best_min = sum(1 for k in never
                   if min(settings, key=lambda b: by[k][b]["truth_nll"]["mean"]) == settings[0])
    M["bestAtMin"] = best_min

    # ---------------------------------------------------------------- symbolic
    th = json.load(open(os.path.join(HERE, "data", "theory_training.json")))
    rb = json.load(open(os.path.join(HERE, "data", "robustness_training.json")))
    half, dbl = [], []
    for row in th["rows"]:
        g, v = np.array(row["grid"]), np.array(row["vals"])
        rsm = row["r_meas"]
        at = lambda x: float(v[int(np.argmin(np.abs(g - x)))])
        if at(rsm) > 0:
            half.append(at(rsm / 2) / at(rsm))
            dbl.append(at(rsm * 2) / at(rsm))
    M["symHalf"], M["symDouble"] = fmt(np.median(half)), fmt(np.median(dbl))
    pen = np.array(rb["penalty_167"])
    M["symPenalty"] = fmt(100 * np.median(pen), 1)
    M["symPenaltyLo"] = fmt(100 * np.percentile(pen, 2.5), 1)
    M["symPenaltyHi"] = fmt(100 * np.percentile(pen, 97.5), 1)
    ten = [r for r in th["rows"] if abs(r["B"] / th["total"] - 0.1) < 1e-6][0]
    M["symPenaltyFile"] = fmt(100 * (1 - ten["v_167"] / ten["v_best"]), 1)
    loose = R("symbolic_e1_shares.json")["e1_shares"]
    M["symLooseHalf"], M["symLooseDouble"] = fmt(loose["half_median"]), fmt(loose["double_median"])
    M["symRPredMean"] = fmt(np.mean([r["r_pred"] for r in th["rows"]]))
    M["symRMeasMean"] = fmt(np.mean([r["r_meas"] for r in th["rows"]]))

    # ---------------------------------------------------------------- E1
    e1 = R("e1_deadline_replay.json")
    pts = e1["points"]
    h1 = [p for p in pts if p["v_pred"] is not None and p["v_pred"] >= 0.95 * p["v_best"]]
    h4 = [p for p in pts if p["v_ctrl"] >= 0.95 * p["v_best"]]
    M["eOneNBudgets"] = len(pts)
    M["eOneHOnePass"] = len(h1)
    M["eOneHFourPass"] = len(h4)
    M["eOneHalf"], M["eOneDouble"] = fmt(e1["h2"]["median_half"]), fmt(e1["h2"]["median_double"])
    M["eOneUncapped"] = fmt(e1["uncapped_credit"])
    sig = [s for s, b in e1["boot"].items() if b["pred_minus_nom"][1] > 0 and int(s) <= 450]
    M["eOneHThreeSig"] = len(sig)
    fl = R("e1_fluid_exploratory.json")
    M["fluidWithin"] = sum(1 for r in fl if r["v_fluid_in_replay"] >= 0.95 * r["v_replay_best"])
    M["critWithin"] = sum(1 for r in fl if r["v_crit"] == r["v_crit"] and r["v_crit"] >= 0.95 * r["v_replay_best"])
    p250 = [p for p in pts if p["share"] == 250][0]
    b250 = e1["boot"]["250"]
    M["eTwoPredNom"], M["eTwoPredCtrl"] = fmt(p250["v_nominal"]), fmt(p250["v_ctrl"])
    M["eTwoPredNomServed"], M["eTwoPredCtrlServed"] = p250["served_nominal"], p250["served_ctrl"]
    M["eTwoPredDiff"] = fmt(p250["v_ctrl"] - p250["v_nominal"])
    M["eTwoPredDiffLo"], M["eTwoPredDiffHi"] = fmt(b250["ctrl_minus_nom"][1]), fmt(b250["ctrl_minus_nom"][2])

    # ---------------------------------------------------------------- results/r1.json
    r1 = R("r1.json")
    b = r1["base"]
    M["shareNeverTasks"] = fmt(100 * b["never_task_share"], 1)
    M["nNeverTasks"] = b["never_tasks"]
    M["costNever"], M["costSolved"] = f"{b['cost_never']:.0f}", f"{b['cost_solved']:.0f}"
    M["workerHoursLo"], M["workerHoursHi"] = fmt(min(b["worker_hours"])), fmt(max(b["worker_hours"]))
    M["timeLeftStartH"] = fmt(b["time_left_start"] / 3600, 1)
    M["hiddenEstH"] = fmt(b["hidden_estimate_h"], 1)
    st = r1["staged"]
    M["stSingleNetPct"] = fmt(100 * st["single"]["net"], 1)
    M["stAllNetPct"] = fmt(100 * st["all"]["net"], 1)
    M["stMultiNetPct"] = fmt(100 * st["multi"]["net"], 1)
    M["stFisherP"] = fmt(st["fisher_lost_single_vs_multi"], 2)
    L = r1["ladder"]
    M["dnllNeverEnd"], M["dnllNeverEndP"] = fmt(L["never_ladder_16to256"]["mean"]), fmt(L["never_ladder_16to256"]["p"], 3)
    M["dnllSolvedEnd"], M["dnllSolvedEndP"] = fmt(L["solved_ladder_16to256"]["mean"]), fmt(L["solved_ladder_16to256"]["p"], 3)
    M["dnllSolvedEndRising"] = L["solved_ladder_16to256"]["rising"]
    M["dnllNeverRef"], M["dnllNeverRefP"] = fmt(L["never_ref_16to128"]["mean"]), fmt(L["never_ref_16to128"]["p"], 3)
    M["dnllSolvedRef"] = fmt(L["solved_ref_16to128"]["mean"])
    sb = L["solves_by_budget"]
    M["ladderSolves"] = ", ".join(str(sb[k]) for k in sorted(sb, key=int))
    rr = r1["run2run"]
    M["rtrCreditCmp"], M["rtrCreditCmpPct"] = fmt(rr["credit_cmp"]), fmt(100 * rr["credit_cmp"] / 120)
    M["rtrSame"] = rr["identical_candidate_sets"]
    M["rtrWallLo"], M["rtrWallHi"] = fmt(rr["wall_ratio_p5_p95"][0]), fmt(rr["wall_ratio_p5_p95"][1])
    M["rtrSolvedCmp"], M["rtrGain"], M["rtrLost"] = rr["solved_cmp"], rr["gained"], rr["lost"]
    M["rtrHeadroom"] = fmt(rr["headroom_cmp_pts"])
    M["rtrNeverTasks"], M["rtrNeverTime"] = fmt(100 * rr["never_task_share_cmp"], 1), fmt(100 * rr["never_time_share_cmp"], 1)
    sc = r1["scorer_cv"]
    M["scorerDiff"], M["scorerLo"], M["scorerHi"] = fmt(sc["diff"]), fmt(sc["ci"][0]), fmt(sc["ci"][1])
    M["scorerGrid"] = sc["grid"]
    rf = r1["roofline"]
    M["rmseLFour"], M["rmseAhundred"] = fmt(rf["L4"]["rmse"], 1), fmt(rf["A100"]["rmse"], 1)
    M["mapeLFour"], M["mapeAhundred"] = fmt(rf["L4"]["mape"], 1), fmt(rf["A100"]["mape"], 1)
    M["constMapeAhundred"] = fmt(rf["A100"]["const_mape"], 1)
    M["aHundredLo"], M["aHundredHi"] = fmt(rf["A100"]["range"][0], 1), fmt(rf["A100"]["range"][1], 1)
    M["tokMaxLadder"], M["tokMaxSplit"] = f"{rf['tok_max']:,.0f}", f"{rf['tok_max_split']:,.0f}"
    M["ratioDropped"] = rf["ratio_dropped"]
    M["missPartial"] = len(r1["misses_partial"])
    M["subFileCredit"] = fmt(r1["submission_file_credit"]) if r1.get("submission_file_credit") is not None else "not checked"
    ro = r1["robust"]
    M["hOneCmp"], M["hFourCmp"] = ro["compete_logged"][0], ro["compete_logged"][1]
    M["hOneRefOrders"] = fmt(100 * ro["reference_random200"]["h1_ge6"], 1)
    M["hOneCmpOrders"] = fmt(100 * ro["compete_random200"]["h1_ge6"], 1)
    M["hTwoRefOrders"] = fmt(100 * ro["reference_random200"]["h2_reversed"], 1)
    M["hTwoCmpOrders"] = fmt(100 * ro["compete_random200"]["h2_reversed"], 0)
    M["eOneHalfCmp"], M["eOneDoubleCmp"] = fmt(ro["compete_logged"][2]), fmt(ro["compete_logged"][3])
    cf = r1["crossfit"]
    M["crossfitPass"] = sum(1 for v in cf.values() if v["pred_over_crossfit_median"] >= 0.95)
    pol = r1["policies"]
    fa_beats = sum(1 for v in pol.values() if v["floor_aware"][0] > v["best_fixed"])
    M["floorAwareBeats"] = fa_beats
    s7 = r1["s720"]
    M["sSevenTwentyNom"], M["sSevenTwentyCtrl"] = fmt(s7["v_nominal"]), fmt(s7["v_ctrl"])

    t = [r"\begin{tabular}{lrrl}", r"\toprule",
         r"trace and queue order & H1 passes (of 8) & H4 passes (of 8) & H2 (asymmetry) \\", r"\midrule",
         f"reference, logged order (pre-registered) & {ro['reference_logged'][0]} & {ro['reference_logged'][1]} & reversed ({ro['reference_logged'][2]:.2f} vs {ro['reference_logged'][3]:.2f}) \\\\",
         f"second run, logged order & {ro['compete_logged'][0]} & {ro['compete_logged'][1]} & reversed ({ro['compete_logged'][2]:.2f} vs {ro['compete_logged'][3]:.2f}) \\\\"]
    for lab, key in (("reference, 200 random orders", "reference_random200"), ("second run, 200 random orders", "compete_random200")):
        v = ro[key]
        t.append(f"{lab} & median {v['h1_median']:.0f}; $\\geq 6$ in {100*v['h1_ge6']:.1f}\\% & median {v['h4_median']:.0f} & reversed in {100*v['h2_reversed']:.1f}\\% \\\\")
    FLr = R("r2.json")["floor"]
    for run, lab in (("ref", "reference"), ("cmp", "second run")):
        v = FLr[f"{run}_1.0"]
        t.append(f"{lab}, training time kept, {v['orders']} orders & & & reversed in {100*v['reversed_share']:.0f}\\% ({v['half_median']:.2f} vs {v['double_median']:.2f}) \\\\")
    for run, lab in (("ref", "reference"), ("cmp", "second run")):
        v = FLr[f"{run}_0.0"]
        t.append(f"{lab}, training time removed, {v['orders']} orders & & & reversed in {100*v['reversed_share']:.0f}\\% ({v['half_median']:.2f} vs {v['double_median']:.2f}) \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.out, "table_e1_robust.tex"), "w").write("\n".join(t) + "\n")

    names = [("nominal", "fixed, $r = 1.67$"), ("controller_0.8", "controller, $\\alpha = 0.8$"),
             ("floor_aware", "floor-aware controller"), ("nominal_admission", "fixed + admission"),
             ("sjf_nominal", "fixed, shortest prompt first"), ("thang_phuong_like", "remaining share, 1200 to 3000 s")]
    t = [r"\begin{tabular}{l" + "r" * len(pol) + "}", r"\toprule",
         "policy & " + " & ".join(pol.keys()) + r" \\", r"\midrule"]
    for k, lab in names:
        t.append(lab + " & " + " & ".join(f"{pol[s_][k][0]:.2f}" for s_ in pol) + r" \\")
    t.append("best fixed cap (in sample) & " + " & ".join(f"{pol[s_]['best_fixed']:.2f}" for s_ in pol) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.out, "table_policies.tex"), "w").write("\n".join(t) + "\n")

    SHARES = [250, 300, 350, 400, 450, 500, 550, 600]
    # ---------------------------------------------------------------- results/r2.json
    r2 = R("r2.json")
    G, FL, LA, MI, BO = r2["groups"], r2["floor"], r2["ladder"], r2["misc"], r2["boot_vs_nominal"]
    M["grpAllEightRef"], M["grpAllEightCmp"] = fmt(100 * G["ref"]["groups_all8_within95_share"], 0), fmt(100 * G["cmp"]["groups_all8_within95_share"], 0)
    M["grpBeatsRef"], M["grpBeatsCmp"] = f"{G['ref']['groups_beats_best_median']:.0f}", f"{G['cmp']['groups_beats_best_median']:.0f}"
    M["faLeadRef"], M["faLeadCmp"] = fmt(G["ref"]["fa_mean_lead_over_best"], 1), fmt(G["cmp"]["fa_mean_lead_over_best"], 1)
    M["faWinSixRef"] = fmt(100 * G["ref"]["rows"]["600"]["fa_win_vs_best"], 0)
    M["faWinSixCmp"] = fmt(100 * G["cmp"]["rows"]["600"]["fa_win_vs_best"], 0)
    sig = lambda run, key: [s_ for s_ in BO[run] if BO[run][s_][key][1] > 0]
    M["grpBoot"] = BO["ref_resamples"]
    M["grpSigRef"] = ", ".join(sig("ref", "g")); M["grpSigCmp"] = ", ".join(sig("cmp", "g"))
    M["faSigRef"] = ", ".join(sig("ref", "f")); M["faSigCmp"] = ", ".join(sig("cmp", "f"))
    M["floorHalfRef"], M["floorRevRef"] = fmt(FL["ref_0.0"]["half_median"]), fmt(100 * FL["ref_0.0"]["reversed_share"], 0)
    M["floorHalfCmp"], M["floorRevCmp"] = fmt(FL["cmp_0.0"]["half_median"]), fmt(100 * FL["cmp_0.0"]["reversed_share"], 0)
    M["floorKeepRevRef"], M["floorKeepRevCmp"] = fmt(100 * FL["ref_1.0"]["reversed_share"], 0), fmt(100 * FL["cmp_1.0"]["reversed_share"], 0)
    M["floorOrders"] = FL["ref_0.0"]["orders"]
    M["ladAllOne"], M["ladAllOneP"] = fmt(LA["all_128"]["mean"]), fmt(LA["all_128"]["p"], 3)
    M["ladAllTwo"], M["ladAllTwoP"] = fmt(LA["all_256"]["mean"]), fmt(LA["all_256"]["p"], 4)
    M["ladBetweenP"], M["ladBetweenRefP"], M["ladBetweenEndP"] = fmt(LA["ladder_128"]["mw_p"], 3), fmt(LA["ref_128"]["mw_p"], 3), fmt(LA["ladder_256"]["mw_p"], 2)
    M["ladNeverMedian"], M["ladNeverRising"] = fmt(LA["never_128_median"]), LA["never_128_rising"]
    M["ladStartUn"], M["ladStartSo"] = fmt(LA["start_nll"]["unsolved"], 1), fmt(LA["start_nll"]["solved"], 1)
    M["optHOne"], M["optHFour"] = MI["optimistic_h1"], MI["optimistic_h4"]
    sg = MI["staged_gpuh"]
    M["stScrN"], M["stScrStaged"], M["stScrRef"] = sg["screened_n"], fmt(sg["screened_staged"]), fmt(sg["screened_ref"])
    M["stProN"], M["stProStaged"], M["stProRef"] = sg["promoted_n"], fmt(sg["promoted_staged"]), fmt(sg["promoted_ref"])
    M["grpThreeRef"], M["grpFourRef"] = fmt(MI["groups3_vs4_ref"][0]), fmt(MI["groups3_vs4_ref"][1])
    M["grpThreeCmp"], M["grpFourCmp"] = fmt(MI["groups3_vs4_cmp"][0]), fmt(MI["groups3_vs4_cmp"][1])
    cr = MI["crossrun_caps_ref"]
    M["crossRunRef"] = ", ".join(f"{cr[s_]:.2f}" for s_ in sorted(cr, key=int))
    M["hOneRateRefThree"] = f"{100*G['ref']['rows']['300']['h1_rate']:.0f}"
    M["hOneRateRef"] = ", ".join(f"{100*G['ref']['rows'][s_]['h1_rate']:.0f}" for s_ in sorted(G['ref']['rows'], key=int))
    M["hOneRateCmp"] = ", ".join(f"{100*G['cmp']['rows'][s_]['h1_rate']:.0f}" for s_ in sorted(G['cmp']['rows'], key=int))
    tp = MI["tp_sjf"]
    M["tpSjfBeats"] = ", ".join(s_ for s_ in sorted(tp, key=int) if s_ != "720" and tp[s_]["tp_sjf"] > pol[s_]["sjf_nominal"][0])
    GR = r2["grid"]
    M["gridFineRef"], M["gridFineCmp"] = GR["ref"]["97"], GR["cmp"]["97"]

    # policy means table over 200 random orders
    t = [r"\begin{tabular}{ll" + "r" * 8 + "}", r"\toprule", "run & policy & " + " & ".join(str(x) for x in SHARES) + r" \\", r"\midrule"]
    for run, lab in (("ref", "reference"), ("cmp", "second")):
        rows = G[run]["rows"]
        for key, name in (("nominal", "fixed, $r = 1.67$"), ("best", "best fixed cap (in sample)"),
                          ("floor_aware_x", "floor-aware controller"), ("groups", "decode-group rule")):
            t.append(f"{lab} & {name} & " + " & ".join(f"{rows[str(x)]['mean'][key]:.2f}" for x in SHARES) + r" \\")
        t.append(f"{lab} & groups used & " + " & ".join(str(rows[str(x)]['k']) for x in SHARES) + r" \\")
        if run == "ref":
            t.append(r"\midrule")
    t += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.out, "table_policy_means.tex"), "w").write("\n".join(t) + "\n")

    # ---------------------------------------------------------------- write
    lines = ["% Generated by src/make_numbers.py. Do not edit by hand."]
    for k, v in M.items():
        assert k.isalpha(), k
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    open(os.path.join(a.out, "numbers.tex"), "w").write("\n".join(lines) + "\n")

    # E1 table
    t = [r"\begin{tabular}{rrrrrrrr}", r"\toprule",
         r"$B/N$ (s) & deadline (h) & $r^*_{\mathrm{pred}}$ & $V(r^*_{\mathrm{pred}})$ & best $r$ & best $V$ & $V(1.67)$ & $V_{\mathrm{ctrl}}$ \\",
         r"\midrule"]
    for p in pts:
        rp = f"{p['r_pred']:.2f}" if p["r_pred"] else "n/a"
        vp = f"{p['v_pred']:.2f}" if p["v_pred"] is not None else "n/a"
        t.append(f"{p['share']} & {p['D']/3600:.2f} & {rp} & {vp} & {p['r_best']:.2f} & "
                 f"{p['v_best']:.2f} & {p['v_nominal']:.2f} & {p['v_ctrl']:.2f} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.out, "table_e1.tex"), "w").write("\n".join(t) + "\n")

    t = [r"\begin{tabular}{rllll}", r"\toprule",
         r"$B/N$ (s) & critical minus $V(1.67)$ (H3) & critical / best & controller minus $V(1.67)$ & controller / best \\", r"\midrule"]
    for s_, b_ in e1["boot"].items():
        f = lambda k: f"{b_[k][0]:+.2f} [{b_[k][1]:+.2f}, {b_[k][2]:+.2f}]"
        g = lambda k: f"{b_[k][0]:.3f} [{b_[k][1]:.3f}, {b_[k][2]:.3f}]"
        t.append(f"{s_} & {f('pred_minus_nom')} & {g('pred_over_best')} & {f('ctrl_minus_nom')} & {g('ctrl_over_best')} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.out, "table_e1_boot.tex"), "w").write("\n".join(t) + "\n")
    print(f"wrote {len(M)} macros and two tables to {a.out}")


if __name__ == "__main__":
    main()
