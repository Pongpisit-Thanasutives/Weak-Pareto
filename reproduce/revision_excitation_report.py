"""Generate author-facing snippets and secondary summaries from completed fits."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np


from reproduce._revision_io import OUTPUT_ROOT, REFERENCE_ROOT, check_output

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REFERENCE_ROOT/"revision_excitation")
    parser.add_argument("--out", type=Path, default=OUTPUT_ROOT/"excitation_report")
    args = parser.parse_args()
    check_output(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    ROOT = args.input
    HERE = args.out
    records = [json.loads(p.read_text()) for p in sorted((ROOT/"runs").glob("*.json"))]
    assert len(records) == 164
    summary = json.loads((ROOT/"summary.json").read_text())
    lookup = {(r["system"], r["noise"], r["method"]): r for r in summary}
    fields = [json.loads(p.read_text()) for p in sorted((ROOT/"fields").glob("*.json"))]
    assert len(fields) == 40
    labels = {"space": "Space", "time_space": "Time--space"}

    main = [r"\begin{table}[t]", r"\centering", r"\small",
            r"\caption{Prespecified eight-mode Riesz control at the original observation horizons. Each cell reports support/power and complete-operator recovery among 20 runs, using the declared recovery tolerances. The unrestricted fit is the discovery result. The oracle diagnostic fixes the true temporal order and branch but retains the full RHS search.}",
            r"\label{tab:riesz-excitation}", r"\begin{tabular}{llcc}", r"\toprule",
            r"System & Noise (\%) & \shortstack{Unrestricted\\support; complete} & \shortstack{Known time operator\\support; complete} \\", r"\midrule"]
    for system in labels:
        for noise in (5, 10):
            a = lookup[system, noise, "unrestricted"]
            b = lookup[system, noise, "oracle_time"]
            main.append(f"{labels[system]} & {noise} & {a['support']}/20; {a['complete']}/20 & "
                        f"{b['support']}/20; {b['complete']}/20 " + r"\\")
    main += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (HERE/"main_table.tex").write_text("\n".join(main)+"\n")

    geometry = []
    for system in labels:
        rows = [r for r in fields if r["system"]==system]
        rec = {"system": system, "n": len(rows)}
        for field, section, key in [
            ("s_beta_original", "baseline_geometry", "s_beta"),
            ("s_beta_rich", "geometry", "s_beta"),
            ("endpoint_change_original", "baseline_geometry", "relative_endpoint_field_change"),
            ("endpoint_change_rich", "geometry", "relative_endpoint_field_change"),
        ]:
            values = [r[section][key] for r in rows]
            rec[field+"_mean"] = float(np.mean(values))
            rec[field+"_min"] = float(np.min(values))
            rec[field+"_max"] = float(np.max(values))
        for field in ("reference_relative_l2", "reference_quadrature_relative_l2"):
            rec[field+"_max"] = max(r[field] for r in rows)
        geometry.append(rec)
    (HERE/"geometry_summary.json").write_text(json.dumps(geometry, indent=2)+"\n")

    detail = []
    for system in labels:
        for noise in (5, 10):
            for method in ("unrestricted", "oracle_time"):
                rows = [r for r in records if (r["system"],r["noise"],r["method"])==(system,noise,method)]
                s = lookup[system,noise,method]
                supported = [r for r in rows if r["metrics"]["support_power_ok"]]
                rec = {"system": system, "noise": noise, "method": method,
                       "support": s["support"], "complete": s["complete"],
                       "alpha_mean": s["alpha_mean"], "alpha_min": s["alpha_min"], "alpha_max": s["alpha_max"],
                       "lower_alpha_bound_hits": s["lower_alpha_bound_hits"],
                       "alpha_mode_hits": s["alpha_mode_hits"],
                       "one_term_selections": sum(r["selected"]["c"]==1 for r in rows),
                       "positive_order_replaces_identity": sum(
                           r["metrics"]["support_power_ok"] and all(b>1e-8 for b in r["selected"]["beta_tuple"])
                           for r in rows)}
                for metric in ("e_alpha", "e_beta_max", "e_xi_max", "e_xi_l2"):
                    values = [r["metrics"][metric] for r in supported]
                    rec[metric+"_mean"] = float(np.mean(values)) if values else None
                    rec[metric+"_sd"] = float(np.std(values, ddof=1)) if len(values)>1 else None
                values = [r["metrics"]["full_data_rel_l2"] for r in rows]
                rec["fit_residual_all_mean"] = float(np.mean(values))
                rec["fit_residual_all_sd"] = float(np.std(values, ddof=1))
                detail.append(rec)
    with (HERE/"detail_summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=detail[0].keys()); writer.writeheader(); writer.writerows(detail)

    def mean_sd(r, key):
        if r[key+"_mean"] is None:
            return "--"
        return "$"+f"{r[key+'_mean']:.3f}\\pm{r[key+'_sd']:.3f}"+"$"

    table = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Eight-mode control: mean and sample standard deviation across 20 seeds. Order and coefficient errors are conditional on support/power recovery; the fit residual uses all runs. A dash means that no run recovered the support and powers. The known-time rows supply the true temporal order and branch as an oracle diagnostic.}",
             r"\label{tab:excitation-detail}", r"\begin{tabular}{lllrllll}", r"\toprule",
             r"System & Noise (\%) & Time search & Support & $e_\alpha$ & $e_\beta^{\max}$ & $e_\xi^{\max}$ & $\mathcal E_{\mathrm{fit}}$ \\", r"\midrule"]
    for r in detail:
        method = "Free" if r["method"]=="unrestricted" else "Known"
        table.append(f"{labels[r['system']]} & {r['noise']} & {method} & {r['support']}/20 & " +
                     " & ".join(mean_sd(r,key) for key in ("e_alpha", "e_beta_max", "e_xi_max", "fit_residual_all")) + r" \\")
    table += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (HERE/"supplement_table.tex").write_text("\n".join(table)+"\n")

    # A cheap secondary audit: keep operator modes strict and vary only the two
    # continuous-order tolerances. This does not refit or select any equation.
    tolerances = []
    for system in labels:
        alpha = 1. if system=="space" else .82
        for noise in (5, 10):
            for method in ("unrestricted", "oracle_time"):
                rows = [r for r in records if (r["system"],r["noise"],r["method"])==(system,noise,method)]
                for tol in (.05, .10, .15):
                    count = sum(r["metrics"]["support_power_ok"] and r["metrics"]["alpha_mode_ok"]
                                and r["metrics"]["e_alpha"] <= tol and r["metrics"]["e_beta_max"] <= tol
                                and min(r["selected"]["beta_tuple"]) <= 1e-8 for r in rows)
                    if tol==.15:
                        assert count == lookup[system,noise,method]["complete"]
                    tolerances.append(dict(system=system, noise=noise, method=method,
                                           alpha_tolerance=tol, beta_tolerance=tol, complete=count, n=20))
    with (HERE/"tolerance_rescoring.csv").open("w") as f:
        writer=csv.DictWriter(f, fieldnames=tolerances[0].keys());writer.writeheader();writer.writerows(tolerances)

    print(json.dumps({"geometry": geometry, "detail": detail}, indent=2))


if __name__ == "__main__":
    main()
