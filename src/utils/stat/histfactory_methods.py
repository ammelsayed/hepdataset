#!/usr/bin/env python3
"""
Run HistFactory expected-significance and CLs limits calculations.
"""
import ROOT
import json
import argparse
import pandas as pd
import tempfile
from shutil import copy2
from pathlib import Path
from collections import defaultdict
ROOT.EnableImplicitMT()
ROOT.gROOT.SetBatch(True)
ROOT.Math.MinimizerOptions.SetDefaultMinimizer("Minuit2")
ROOT.Math.MinimizerOptions.SetDefaultStrategy(2)

# # Keep only ROOT errors; suppress INFO, PROGRESS, DEBUG, and WARNING messages.
# msg = ROOT.RooMsgService.instance()
# msg.setGlobalKillBelow(ROOT.RooFit.ERROR)

# # Suppress Minuit minimizer printing.
# ROOT.Math.MinimizerOptions.SetDefaultPrintLevel(-1)

class HistFactoryHelper():

    def __init__(self, channel_name, root_files):
        self.channel_name = channel_name
        self.root_files= root_files
        self.bkg_sys_unc = 0.0
        self.lumi_unc = 0.0
        self.lumi = 1.0
        print(f"You are working with a flat background systematics error of {self.bkg_sys_unc*100:.2f}%")
        print(f"You are working with a luminosity systematics error of {self.lumi_unc*100:.2f}%")
        
        self.tmp_parent = Path(__file__).resolve().parent / "HistFactoryTempFiles"
        self.tmp_parent.mkdir(parents=True, exist_ok=True)
        self.tmpdir = tempfile.mkdtemp(prefix="tmp_", dir=self.tmp_parent)

        self.poi_max = 20.0

    def make_channel(self, channel_name, root_file, bkg_hist_name="hist_bkg", sig_hist_name="hist_sig_1"):
        ch = ROOT.RooStats.HistFactory.Channel(channel_name)
        ch.SetData("hist_bkg", root_file)
        # Set signal
        sig = ROOT.RooStats.HistFactory.Sample("signal", sig_hist_name, root_file)
        sig.SetNormalizeByTheory(True)
        sig.AddNormFactor("mu", 1.0, 0.0, self.poi_max)
        ch.AddSample(sig)
        # Set background
        bkg = ROOT.RooStats.HistFactory.Sample("background", bkg_hist_name, root_file)
        bkg.SetNormalizeByTheory(True)
        bkg.ActivateStatError()
        if self.bkg_sys_unc > 0:
            # Background norm systematic: UNCORRELATED per channel (was shared "bkg_norm").
            # Correlated = one nuisance alpha -> insensitive channels (4L, *lepJJ) push the
            # shared alpha to its boundary at large mu, dragging sensitive channels and
            # inflating the combined limit 2-5x above the best single channel (impossible).
            # Uncorrelated = N independent alpha_i, each constrained by its own channel only.
            # Loses the sqrt(N) tightening (~1.1-1.3x larger mu_exp than ideal correlated),
            # but is stable and correct for an unjustified flat 20% placeholder.
            bkg.AddOverallSys(f"bkg_norm_{channel_name}", 1.0-self.bkg_sys_unc, 1.0+self.bkg_sys_unc)
        ch.AddSample(bkg)
        return ch
    
    def model(self):
        meas = ROOT.RooStats.HistFactory.Measurement("meas", "meas")
    
        meas.SetPOI("mu")
        meas.SetLumi(self.lumi)
        meas.SetLumiRelErr(self.lumi_unc)
        # Add channels
        for index, root_file in enumerate(self.root_files):
            meas.AddChannel(self.make_channel(f"ch_{self.channel_name}_{index}", root_file))
        meas.CollectHistograms()

        meas.SetOutputFilePrefix(str(Path(self.tmpdir) / "hf"))
        ws = ROOT.RooStats.HistFactory.MakeModelAndMeasurementFast(meas)
        sb = ws.obj("ModelConfig")
        b = ROOT.RooStats.ModelConfig("ModelConfig_bonly", ws)
        b.SetPdf(sb.GetPdf())
        b.SetObservables(sb.GetObservables())
        b.SetParametersOfInterest(sb.GetParametersOfInterest())
        b.SetNuisanceParameters(sb.GetNuisanceParameters())
        b.SetGlobalObservables(sb.GetGlobalObservables())
        mu = ws.var("mu")
        mu.setVal(1.0)
        sb.SetSnapshot(ROOT.RooArgSet(mu))
        mu.setVal(0.0)
        b.SetSnapshot(ROOT.RooArgSet(mu))
        return ws, sb, b

    def get_results(self):
        ws, sb, b = self.model()
        data = ws.data("obsData")
        # Expected discovery significance: s+b Asimov data tested against b-only.
        ac0 = ROOT.RooStats.AsymptoticCalculator(data, sb, b)
        ac0.SetOneSidedDiscovery(True)
        globobs = ROOT.RooArgSet(sb.GetGlobalObservables())
        asimov = ROOT.RooStats.AsymptoticCalculator.MakeAsimovData(data, sb, sb.GetSnapshot(), globobs)
        ac = ROOT.RooStats.AsymptoticCalculator(asimov, sb, b)
        ac.SetOneSidedDiscovery(True)
        z = ac.GetHypoTest().Significance()

        # Median expected CLs limit 
        # For discovery: alt=s+b, null=b. For an upper limit, test s+b as null
        # against b as alternate (the ordering used by ROOT's inversion tutorial).
        aclim = ROOT.RooStats.AsymptoticCalculator(data, b, sb)
        aclim.SetOneSided(True)
        inv = ROOT.RooStats.HypoTestInverter(aclim)
        inv.SetConfidenceLevel(0.95)
        inv.UseCLs(True)
        scan_max = min(self.poi_max, max(1.0, 15.0 / max(z, 0.1)))
        inv.SetFixedScan(301, 0.0, scan_max)
        self.r = inv.GetInterval()
        return [z] + [self.r.GetExpectedUpperLimit(i) for i in [0,-1,1,-2,2]]
    
    def get_CLs_scan_plot(self, method="root"):
        if method == "root":
            plot = ROOT.RooStats.HypoTestInverterPlot("scan", "CL_{s} scan", self.r)
            c = ROOT.TCanvas("c", "c", 800, 600)
            c.cd()
            plot.Draw("CLb 2CL")   # draws CLb, CLs+b and CLs
            c.SaveAs(str(Path(self.tmpdir) / "plots" / f"cls_scan_{channel_name}.pdf")) 
            # if you want only the observed CLs curve without the CLb bands:
            # plot.Draw("CLs")


def create_input_dict(input_dir, json_dir, root_file_name="publ_bdt_score_histograms.root", output_dir=None):
    input_dir = Path(input_dir).resolve()

    with open(Path(json_dir).resolve()) as f:
        config = json.load(f)
    signal_regions = config["signal_regions"]
        
    M_min, M_max, M_step = 1000, 2000, 50
    M_list = range(M_min, M_max + M_step, M_step)

    in_dict = {}
    for m in M_list:
        files_by_channel = defaultdict(list)
        combined = []
        for ch, regions in signal_regions.items():
            for rg, rg_config in regions.items():
                nbins = rg_config["nbins"]
                rootFile = (input_dir / ch / rg / "bdt_strategy_A/featLevel_6"
                            / f"M{m}" / "VariedNbins" / f"{nbins}_bins" / root_file_name)
                files_by_channel[ch].append(str(rootFile))
                combined.append(str(rootFile))

                if len(regions) > 1:
                    files_by_channel[f"{ch}_{rg}"].append(str(rootFile))

                if output_dir is not None:
                    dst = output_dir / "score_histograms"
                    dst.mkdir(parents=True, exist_ok=True)
                    copy2(rootFile.parent / "publ_bdt_score.png", dst / f"{ch}_{rg}_M{m}_publ_bdt_score.png")
                    copy2(rootFile.parent / "debug_bdt_score.png", dst / f"{ch}_{rg}_M{m}_debug_bdt_score.png")

                    if m==M_min:
                        copy2(rootFile.parent / "publ_bdt_score.pdf", dst / f"{ch}_{rg}_M{m}_publ_bdt_score.pdf")

        files_by_channel["Combined"] = combined
        in_dict[m] = dict(files_by_channel)
    
    return in_dict

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input-dir", required=True,
                        help="Directory containing the data")
    parser.add_argument("--json", required=True,
                        help="Json settings file name.")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Directory where the per-channel results are written.")
    parser.add_argument("--root-file-name", default="publ_bdt_score_histograms.root",
                        help="ROOT histogram file name inside each region directory.")
    parser.add_argument("--bkg-sys-unc", type=float, default=0.0,
                        help="Flat relative background systematic uncertainty.")
    parser.add_argument("--lumi-unc", type=float, default=0.0,
                        help="Relative luminosity uncertainty.")
    parser.add_argument("--lumi", type=float, default=1.0,
                        help="Luminosity ratio.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    json_dir = Path(args.json).resolve()
        
    if args.output_dir is None:
        output_dir = input_dir / ("HistFactoryResults" + "_" + str(json_dir.stem))
    else:
        output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    in_dict = create_input_dict(input_dir, json_dir, root_file_name=args.root_file_name, output_dir=output_dir)
    
    for ch_name in next(iter(in_dict.values())).keys():
        print(f"\nProcessing channel: {ch_name}")
        rows = []
        for m, data in in_dict.items():
            ch_files = data[ch_name]
            hf = HistFactoryHelper(ch_name, ch_files)
            hf.bkg_sys_unc = args.bkg_sys_unc
            hf.lumi_unc = args.lumi_unc
            hf.lumi = args.lumi
            res = hf.get_results()
            rows.append({
                "mass": m,
                "z_exp": res[0],
                "mu_exp": res[1],
                "mu_exp_m1s": res[2], 
                "mu_exp_p1s": res[3],  
                "mu_exp_m2s": res[4],  
                "mu_exp_p2s": res[5],  
            })
            print(f"Mass {m}: z_exp={res[0]:.4f}, mu_exp_m1s={res[2]:.4f}, mu_exp_p1s={res[3]:.4f}, mu_exp_m2s={res[4]:.4f}, mu_exp_p2s={res[5]:.4f}")
            df = pd.DataFrame(rows)
            df.to_csv(output_dir / f"{ch_name}_sys{args.bkg_sys_unc*100:g}pct_lumi{args.lumi_unc*100:g}pct_results.csv", index=False)

if __name__ == '__main__':
    main()
