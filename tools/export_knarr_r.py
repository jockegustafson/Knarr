"""Exports Knarr r (2026-12-02, user: "make knarr r the default model") for the knarr package: per seed the state dict without the
training-only heads (v_*, d_creak) and the feature mu / sd -> <weights dir>/knarr_r.npz + MANIFEST_knarr.json (the default model's
manifest); the previous default's manifest (Knarr v2) is kept as MANIFEST_knarr_v2.json beside knarr_v2.npz. The figures in the manifest are
read from the evaluation outputs (runs/test_eval.json, test_boot_r.json, evalsample_r_vs_v.json, robust_r.json, r8_eval.json).
  python export_knarr_r.py <weights dir>   [~/knarr_data/venv]"""
import hashlib, io, json, shutil, sys
from pathlib import Path
import numpy as np, torch
R = Path.home() / "knarr_data/runs"; o = Path(sys.argv[1]); arr, src = {}, {}
for s in (1, 2, 3):
    p = R / f"r_s{s}.pt"; ck = torch.load(p, weights_only=False, map_location="cpu"); k = f"Knarr_r_s{s}"
    assert ck["abl"] == "r" and ck["seed"] == s, (p, ck["abl"], ck["seed"])
    for n, v in ck["state"].items():
        if n.startswith("heads.v_") or n.startswith("heads.d_creak"): continue
        arr[f"{k}/{n}"] = v.float().numpy()
    arr[f"{k}/mu"] = np.asarray(ck["mu"], np.float32); arr[f"{k}/sd"] = np.asarray(ck["sd"], np.float32)
    src[k] = {"best_step": ck["step"], "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
buf = io.BytesIO(); np.savez(buf, **arr); raw = buf.getvalue(); (o / "knarr_r.npz").write_bytes(raw)
old = json.load(open(o / "MANIFEST_knarr.json"))
if old["model"] == "knarr_v2": shutil.copy(o / "MANIFEST_knarr.json", o / "MANIFEST_knarr_v2.json")
assert json.load(open(o / "MANIFEST_knarr_v2.json"))["model"] == "knarr_v2"
T = json.load(open(R / "test_eval.json"))["auc"]; TB = json.load(open(R / "test_boot_r.json")); E = json.load(open(R / "evalsample_r_vs_v.json"))
RB = json.load(open(R / "robust_r.json")); r8 = json.load(open(R / "r8_eval.json"))["macro"]
er, ev = E["models"]["Knarr r"], E["models"]["Knarr v"]; dv = E["diff_vs_n"]["Knarr r"]
ci = lambda d: f'{d["diff"]:+.3f} [{d["ci"][0]:+.3f}, {d["ci"][1]:+.3f}]'
man = {"model": "knarr_r", "date": "2026-12-02", "trained": "2026-12-01", "seeds": list(src), "npz_sha256": hashlib.sha256(raw).hexdigest(),
       "source_checkpoints": src,
       "what": "Knarr r (docs/REPORT.md section 11): like every Knarr version, F4N2's three seeds fine-tuned for 2,000 steps (best development step "
               "kept), on Knarr v2's training data plus the lab's later labelling rounds - Swedish round 3 (words chosen by uncertainty), round 4 (Knarr / "
               "context-model disagreements), EGG-labelled windows of the EGG corpora's training speakers, English round 6 (ESD, MSP-Podcast, MAGES) and "
               "Swedish Round 9 (182 words where Knarr, VAP and the certainty tagger fail or disagree; Nord-Parl left out); same network, features, channel "
               "augmentation and reserved test channels as v2",
       "word_rule": "as Knarr v2: 150-frame window centred on the word, top-3 frames of the perc head, mean over seeds, no voicing gate",
       "test": f'Swedish creak test set (274 words, user labels): AUC {T["Knarr r"]["all"]} (Knarr v2 {T["Knarr v"]["all"]}; r - v2 {TB["r-v word"]["diff"]:+.3f}, '
               f'95 % CI words {TB["r-v word"]["ci95"]}, speakers {TB["r-v speaker"]["ci95"]}); women {T["Knarr r"]["women"]}, men {T["Knarr r"]["men"]}',
       "evaluation_sample": f'{E["n_labelled"]} random words of held-out speakers (Spontal, SR interviews, Spanarna, 18 other radio / podcast corpora; '
                            f'weighted to the corpora): macro AUC {er["auc_macro"]:.3f} (v2 {ev["auc_macro"]:.3f}, r - v2 {ci(dv["auc_macro"])}), pooled '
                            f'{er["auc_pooled"]:.3f} (v2 {ev["auc_pooled"]:.3f}, r - v2 {ci(dv["auc_pooled"])}); precision / recall at 0.5 '
                            f'{er["pr_0.5"]["precision"]:.2f} / {er["pr_0.5"]["recall"]:.2f} (v2 {ev["pr_0.5"]["precision"]:.2f} / {ev["pr_0.5"]["recall"]:.2f})',
       "round8_within_person": f'"more creaky than usual" vs "as usual", macro over 11 speakers, top-3 logit: {r8["Knarr r | top3_logit"]["more"]} (v2 {r8["Knarr v2 | top3_logit"]["more"]})',
       "robustness": f'development words ({RB["n"]}), 8 channel conditions: mean |score change| {RB["mean_abs_change"]["Knarr r"]} (Knarr v2 {RB["mean_abs_change"]["Knarr v"]})',
       "previous_default": "knarr_v2 (MANIFEST_knarr_v2.json, knarr_v2.npz), model=\"knarr_v2\""}
(o / "MANIFEST_knarr.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
print(json.dumps(man, indent=1, ensure_ascii=False)); print("wrote", o / "knarr_r.npz", round(len(raw) / 1e6, 1), "MB")
