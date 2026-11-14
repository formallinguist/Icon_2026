"""Build the LaTeX results table from results/scores.jsonl.

  python common/make_table.py --model sarvam-30b > paper/table_results_filled.tex
  python common/make_table.py --model sarvam-30b --scripts nat,rom_xlit      # two script columns only

Rows = 12 directions. Columns = translit-only floor, then (zero_shot, 1shot, 3shot, lora) x scripts.
Latest record per cell wins. Reference row: IndicTrans2 zero-shot (model tag starting 'indictrans2'), if present.
"""
import argparse
import json
import os

PAIRS = [("Assamese--Bodo", "Beng$\\leftrightarrow$Deva", "asm_Beng", "brx_Deva"),
         ("Bengali--Odia", "Beng$\\leftrightarrow$Orya", "ben_Beng", "ory_Orya"),
         ("Gujarati--Marathi", "Gujr$\\leftrightarrow$Deva", "guj_Gujr", "mar_Deva"),
         ("Dogri--Punjabi", "Deva$\\leftrightarrow$Guru", "doi_Deva", "pan_Guru"),
         ("Kannada--Malayalam", "Knda$\\leftrightarrow$Mlym", "kan_Knda", "mal_Mlym"),
         ("Urdu--Sindhi", "Arab$\\leftrightarrow$Deva", "urd_Arab", "snd_Deva")]
SETTINGS = [("zero_shot", "Zero-shot"), ("1shot", "1-shot"), ("3shot", "3-shot"), ("lora", "LoRA")]
LABEL = {"nat": "nat.", "rom_uro": "uro.", "rom_xlit": "xlit"}


def fmt(v):
    return "--" if v is None else f"{v:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="results/scores.jsonl")
    ap.add_argument("--model", required=True, help="model tag(s) as recorded in scores.jsonl, comma-separated for multi-model rows")
    ap.add_argument("--labels", default=None, help="display names for --model, comma-separated (default: the tags)")
    ap.add_argument("--scripts", default="nat,rom_uro,rom_xlit")
    ap.add_argument("--split", default="dev_eval")
    ap.add_argument("--metric", default="chrF", choices=["chrF", "bleu"])
    args = ap.parse_args()
    scripts = args.scripts.split(",")
    models = args.model.split(",")
    labels = args.labels.split(",") if args.labels else models

    cell, floor, ref_it2 = {}, {}, {}
    if os.path.exists(args.scores):
        for line in open(args.scores, encoding="utf-8"):
            r = json.loads(line)
            if r.get("split", "dev_eval") != args.split:
                continue
            v = r.get(args.metric)
            if r["setting"] == "translit_only":
                floor[r["direction"]] = v
            elif r["model"].lower().startswith("indictrans2"):
                ref_it2[r["direction"]] = v
            elif r["model"] in models and r["script"] in scripts:
                cell[(r["model"], r["direction"], r["setting"], r["script"])] = v

    cols = [(st, sc) for st, _ in SETTINGS for sc in scripts]
    n = len(scripts)
    multi = len(models) > 1
    size = r"\scriptsize" if multi else r"\footnotesize"
    L = [r"\begin{table*}[t]\centering" + size + r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{l l " + ("l " if multi else "") + "c " + " ".join("c" * n for _ in SETTINGS) + r"}\toprule",
         " & & " + ("& " if multi else "") + "\\textbf{Translit.} & " + " & ".join(f"\\multicolumn{{{n}}}{{c}}{{\\textbf{{{h}}}}}" for _, h in SETTINGS) + r" \\"]
    off = 1 if multi else 0
    rules = [f"\\cmidrule(lr){{{3 + off}-{3 + off}}}"]
    c0 = 4 + off
    for _ in SETTINGS:
        rules.append(f"\\cmidrule(lr){{{c0}-{c0 + n - 1}}}"); c0 += n
    L.append(" ".join(rules))
    L.append(r"\textbf{Pair (scripts)} & \textbf{Dir.} & " + (r"\textbf{Model} & " if multi else "") + "only & " + " & ".join(LABEL.get(sc, sc) for _, sc in cols) + r" \\ \midrule")
    sums = {(m, c): [] for m in models for c in cols}; fl = []
    rows_per_pair = 2 * len(models)
    for name, scr, a, b in PAIRS:
        L.append(f"\\multirow{{{rows_per_pair}}}{{*}}{{{name} ({scr})}}")
        for s, t in [(a, b), (b, a)]:
            d = f"{s}-{t}"
            if floor.get(d) is not None:
                fl.append(floor[d])
            for mi, (m, lab) in enumerate(zip(models, labels)):
                vals = [cell.get((m, d, st, sc)) for st, sc in cols]
                best = max((v for v in vals if v is not None), default=None)
                out = []
                for c, v in zip(cols, vals):
                    if v is not None:
                        sums[(m, c)].append(v)
                    out.append(f"\\textbf{{{fmt(v)}}}" if v is not None and v == best else fmt(v))
                dir_cell = f"\\multirow{{{len(models)}}}{{*}}{{{s[:3]}$\\rightarrow${t[:3]}}}" if (multi and mi == 0) else ("" if multi else f"{s[:3]}$\\rightarrow${t[:3]}")
                fl_cell = f"\\multirow{{{len(models)}}}{{*}}{{{fmt(floor.get(d))}}}" if (multi and mi == 0) else ("" if multi else fmt(floor.get(d)))
                L.append(f"  & {dir_cell} & " + (f"{lab} & " if multi else "") + f"{fl_cell} & " + " & ".join(out) + r" \\")
            if multi and (s, t) == (a, b):
                L.append(r"\cmidrule(l){2-" + str(3 + off + 1 + len(cols) - 1) + "}")
        L.append(r"\addlinespace[2pt]")
    L[-1] = r"\midrule"
    fl_avg = fmt(sum(fl) / len(fl) if fl else None)
    for mi, (m, lab) in enumerate(zip(models, labels)):
        avg = {c: (sum(v) / len(v) if v else None) for c, v in ((c, sums[(m, c)]) for c in cols)}
        head = (r"\textbf{Average} & & " + f"{lab} & " + (fl_avg if mi == 0 else "") + " & ") if multi else (r"\textbf{Average} & & " + fl_avg + " & ")
        L.append(head + " & ".join(fmt(avg[c]) for c in cols) + r" \\")
        if n > 1:
            d_cells = []
            for st, _ in SETTINGS:
                base = avg[(st, scripts[0])]
                d_cells.append("")
                for sc in scripts[1:]:
                    v = avg[(st, sc)]
                    d_cells.append("--" if base is None or v is None else f"{v - base:+.1f}")
            L.append((f"$\\Delta$ vs.\\ {LABEL[scripts[0]]} & & " + (f"{lab} & " if multi else "") + "& ") + " & ".join(d_cells) + r" \\")
    L.append(r"\midrule")
    it2 = sum(ref_it2.values()) / len(ref_it2) if ref_it2 else None
    L.append(r"\multicolumn{" + str(3 + off) + r"}{l}{\textit{Reference:} IndicTrans2 1B, zero-shot (avg.\ over directions)} & \multicolumn{" + str(len(cols)) + "}{c}{" + fmt(it2) + r"} \\")
    L.append(r"\bottomrule\end{tabular}")
    L.append(f"\\caption{{{args.metric} of {' and '.join(labels)} on the held-out development split (200 sentences per direction). "
             r"\textit{Translit.\ only}: source converted into the target script with IndicXlit, no translation (floor). "
             r"Source script fed to the model: \textit{nat.}\ = original; \textit{uro.}\ = romanized with \texttt{uroman} (deterministic, phonemic); "
             r"\textit{xlit} = romanized with IndicXlit (learned, colloquial). Targets are always generated in the native script. "
             r"Best setting per direction in bold.}")
    L.append(r"\label{tab:results}\end{table*}")
    print("\n".join(L))


if __name__ == "__main__":
    main()
