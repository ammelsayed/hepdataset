import ROOT
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
ROOT.gROOT.SetBatch(True)
ROOT.gROOT.SetStyle("ATLAS")

percision=0

def mass_at(df, col, value=1.0):
    x = df[col].to_numpy()
    y = df["mass"].to_numpy()
    order = np.argsort(x)          # works for both increasing and decreasing cols
    return float(np.interp(value, x[order], y[order]))

def mass_exclustion_upper_limit(fn):
    fn = Path(fn).resolve()
    if not fn.exists(): return
    df = pd.read_csv(fn)
    m = mass_at(df, col="mu_exp")
    m_h = mass_at(df, col="mu_exp_m1s")
    m_l = mass_at(df, col="mu_exp_p1s")
    print(f"Result ${{{m:.{percision}f}}}^{{+{m_h-m:.{percision}f}}}_{{-{m-m_l:.{percision}f}}}$ GeV")

def signfiance_upper_limit(fn, sigma=3):
    fn = Path(fn).resolve()
    if not fn.exists(): return
    df = pd.read_csv(fn)
    m = mass_at(df, col="z_exp", value=float(sigma))
    print(f"Result ${{{m:.{percision}f}}}$ GeV at ${sigma}\\sigma$")


def get_expected_significance_plot(
    data_dir = "./HistFactoryResults", 
    plot_name="significance",
    bkg_sys_unc = 0.0,
    lumi_unc = 0.0
    ):

    data_dir = Path(data_dir).resolve()

    options = {
        "1L" : {
            "Name" : "1L",
            "Color": ROOT.kRed
        },
        "2OSL" : {
            "Name" : "2OSL",
            "Color": ROOT.kBlue
        },
        "2SSL" : {
            "Name" : "2SSL",
            "Color": ROOT.kGreen+1
        },
        "3L" : {
            "Name" : "3L",
            "Color": ROOT.kMagenta
        },
        "4L" : {
            "Name" : "4L",
            "Color": ROOT.kTeal
        },
        "Combined" : {
            "Name" : "Combined",
            "Color": ROOT.kBlack
        }
    }

    legend = ROOT.TLegend(0.62, 0.52, 0.85, 0.91)
    legend.SetBorderSize(0)
    legend.SetFillColor(0)
    legend.SetTextSize(0.04)

    multigraph = ROOT.TMultiGraph()

    for k, v in options.items():
        f = data_dir / f"{k}_sys{bkg_sys_unc*100:g}pct_lumi{lumi_unc*100:g}pct_results.csv"
        if f.exists():
            df = pd.read_csv(f)
            mass  = df["mass"].values.astype("double") 
            z_exp = df["z_exp"].values.astype("double") 
            n = len(mass)
            graph = ROOT.TGraph(n, mass, z_exp)
            graph.SetLineColor(v["Color"])
            graph.SetLineStyle(1)
            graph.SetLineWidth(3)
            graph.SetMarkerColor(v["Color"])
            graph.SetMarkerSize(0.7)
            multigraph.Add(graph, "lp")
            legend.AddEntry(graph, v["Name"], "l")

    multigraph.SetTitle("graph; #it{m_{N}} [GeV]; Expected Discovery Significance (#sigma)")
    multigraph.GetXaxis().SetNdivisions(1010, ROOT.kTRUE)
    max_y = multigraph.GetYaxis().GetXmax()
    multigraph.GetYaxis().SetRangeUser(0, 1.5 * max_y)

    x_min = multigraph.GetXaxis().GetXmin()
    x_max = multigraph.GetXaxis().GetXmax()
    line_5sigma = ROOT.TLine(x_min, 5, x_max, 5)
    line_5sigma.SetLineColorAlpha(ROOT.kBlue, 0.5)
    line_5sigma.SetLineStyle(2)  
    line_5sigma.SetLineWidth(2)

    line_3sigma = ROOT.TLine(x_min, 3, x_max, 3)
    line_3sigma.SetLineColorAlpha(ROOT.kGreen+2, 0.5)
    line_3sigma.SetLineStyle(2) 
    line_3sigma.SetLineWidth(2)

    label = ROOT.TLatex()
    label.SetNDC()
    label.SetTextSize(0.04)

    canvas = ROOT.TCanvas("Canvas", "Canvas", 800, 600)    
    multigraph.Draw("ALP")
    legend.Draw("same")
    label.DrawLatex(0.20, 0.86, "#scale[1.1]{#bf{#sqrt{s} = %s TeV, %s fb^{-1}}}" % (13.6, 500))
    label.DrawLatex(0.20, 0.80, "#it{B_{e} = B_{#mu} = B_{#tau} = 1/3}")

    if 1.5*max_y >= 10:
        y_range = multigraph.GetYaxis().GetXmax() - multigraph.GetYaxis().GetXmin()
        offset = 0.005 * y_range          # 4% of y-range keeps gap proportional
        x_label = x_max - 100
        line_5sigma.Draw("same")
        line_3sigma.Draw("same")
        label_thr = ROOT.TLatex()
        label_thr.SetTextSize(0.03)
        label_thr.SetTextAlign(11) 
        label_thr.DrawLatex(x_label, 5 + offset, "5 #sigma")
        label_thr.DrawLatex(x_label, 3 + offset, "3 #sigma")

    canvas.Update()
    output_dir = Path(data_dir).resolve()
    canvas.SaveAs(str((output_dir / f"{plot_name}_sys{bkg_sys_unc*100:g}pct_lumi{lumi_unc*100:g}pct_results.png").resolve()))
    canvas.SaveAs(str((output_dir / f"{plot_name}_sys{bkg_sys_unc*100:g}pct_lumi{lumi_unc*100:g}pct_results.pdf").resolve()))
    canvas.Close()
    return None

def draw_expected_upper_limits_plot(
    cv_file_path, 
    plot_tag="Combined Channels", 
    plot_name="upper_limits",
    prefix=""
    ):

    cv_file_path = Path(cv_file_path).resolve()
    if not (cv_file_path.is_file() and cv_file_path.exists()):
        return None

    output_dir = Path(cv_file_path).parent.resolve()
    
    df = pd.read_csv(cv_file_path)
    mass = df["mass"].values.astype("int")
    mass_d = mass.astype("double") 
    n = len(mass)
    zeros = np.zeros(n)

    # cross sections
    dfx = pd.read_csv(Path(__file__).resolve().parent / "kinematics/tables/xsec_13p6TeV_nlo_ps.csv", index_col="mass")
    xsec = dfx.loc[mass.tolist(), "xsec"].to_numpy().astype("double")
    xsec_y_err_low = dfx.loc[mass.tolist(), "xsec_y_err_low"].to_numpy().astype("double")
    xsec_y_err_high = dfx.loc[mass.tolist(), "xsec_y_err_high"].to_numpy().astype("double")
    gTh = ROOT.TGraphAsymmErrors(n, mass_d, xsec, zeros, zeros, xsec_y_err_low, xsec_y_err_high)
    gTh.SetLineWidth(2)
    gTh.SetLineColor(ROOT.kRed)
    gTh.SetFillColorAlpha(ROOT.kRed,0.2)
    gTh.SetFillStyle(1001)

    # expected upper limits
    exp_median = df["mu_exp"].values.astype("double") * xsec
    gExp = ROOT.TGraph(n, mass_d, exp_median)
    gExp.SetLineStyle(2) # dashed
    gExp.SetLineWidth(3)
    gExp.SetLineColor(ROOT.kBlack)

    # ±2 sigma (yellow)
    exp_plus_2sigma = df["mu_exp_p2s"].values.astype("double") * xsec
    exp_minus_2sigma = df["mu_exp_m2s"].values.astype("double") * xsec
    y_err_low = exp_median - exp_minus_2sigma
    y_err_high = exp_plus_2sigma - exp_median
    g2sigma = ROOT.TGraphAsymmErrors(n, mass_d, exp_median, zeros, zeros, y_err_low, y_err_high)
    g2sigma.SetFillColorAlpha(ROOT.kYellow, 1)
    g2sigma.SetLineColor(ROOT.kYellow)

    # ±1 sigma (green)
    exp_plus_1sigma = df["mu_exp_p1s"].values.astype("double") * xsec
    exp_minus_1sigma = df["mu_exp_m1s"].values.astype("double") * xsec
    y_err_low = exp_median - exp_minus_1sigma
    y_err_high = exp_plus_1sigma - exp_median
    g1sigma = ROOT.TGraphAsymmErrors(n, mass_d, exp_median, zeros, zeros, y_err_low, y_err_high)
    g1sigma.SetFillColorAlpha(ROOT.kGreen, 1)
    g1sigma.SetLineColor(ROOT.kGreen)


    multigraph = ROOT.TMultiGraph()
    multigraph.Add(g2sigma, "3l")
    multigraph.Add(g1sigma, "3l")
    multigraph.Add(gTh, "3l")
    multigraph.Add(gExp, "l")

    multigraph.SetTitle("graph; #it{m_{N}} [GeV]; Total cross-section [fb]")
    multigraph.GetXaxis().SetNdivisions(1010, ROOT.kTRUE)
    all_vals = np.concatenate([xsec, exp_median, exp_plus_2sigma, exp_minus_2sigma])
    min_val = max(all_vals.min() * 0.5, 1e-12)
    max_val = all_vals.max() * 50
    multigraph.GetYaxis().SetRangeUser(min_val, max_val)

    label = ROOT.TLatex()
    label.SetNDC()
    label.SetTextSize(0.04)

    legend = ROOT.TLegend(0.58, 0.55, 0.85, 0.92)
    legend.SetBorderSize(0)
    legend.SetFillColor(0)
    legend.SetTextSize(0.04)
    legend.AddEntry(gExp, "Expected Limit", "l")
    legend.AddEntry(g1sigma, "Expected #pm 1#sigma", "f")
    legend.AddEntry(g2sigma, "Expected #pm 2#sigma", "f")
    legend.AddEntry(gTh, "#sigma_{tot}(pp #rightarrow NN)", "lf")

    canvas = ROOT.TCanvas("Canvas", "Canvas", 800, 600)
    canvas.SetLogy(True)
    multigraph.Draw("ALP")
    label.DrawLatex(0.20, 0.86, "#scale[1.1]{#bf{#sqrt{s} = %s TeV, %s fb^{-1}}}" % (13.6, 500))
    label.DrawLatex(0.20, 0.80, "#it{B_{e} = B_{#mu} = B_{#tau} = 1/3}")
    label.DrawLatex(0.20, 0.74, "Upper Limits at 95% CL")
    label.DrawLatex(0.20, 0.68, plot_tag)
    legend.Draw("same")
    canvas.Update()
    canvas.SaveAs(str((output_dir / f"{plot_name}{prefix}.png").resolve()))
    canvas.SaveAs(str((output_dir / f"{plot_name}{prefix}.pdf").resolve()))
    canvas.Close()
    return None


def main():
    parser = argparse.ArgumentParser(description="Draw expected-significance and CLs limits calculations.")
    parser.add_argument("-i", "--input-dir", default="./AnalysisOutput", help="Directory containing the data")
    parser.add_argument("--bkg-sys-unc", type=float, default=0.0, help="Flat relative background systematic uncertainty.")
    parser.add_argument("--lumi-unc", type=float, default=0.0, help="Relative luminosity uncertainty.")
    args = parser.parse_args()

    fn = f"{args.input_dir}/Combined_sys{args.bkg_sys_unc*100:g}pct_lumi{args.lumi_unc*100:g}pct_results.csv"

    mass_exclustion_upper_limit(fn)
    signfiance_upper_limit(fn, sigma=3)
    signfiance_upper_limit(fn, sigma=5)

    draw_expected_upper_limits_plot(fn, plot_name=f"combined_upper_limits", prefix=f"_sys{args.bkg_sys_unc*100:g}pct_lumi{args.lumi_unc*100:g}pct_results")

    get_expected_significance_plot(data_dir=f"{args.input_dir}", bkg_sys_unc=args.bkg_sys_unc, lumi_unc=args.lumi_unc)

if __name__ == '__main__':
    main()