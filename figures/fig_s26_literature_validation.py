"""Fig. S26: redraw final panels (a, c), keeping the Hailun panel intact."""
from pathlib import Path
import argparse
import csv
import numpy as np
from scipy.stats import pearsonr
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg


def read_pairs(path, reference, predicted):
    def num(text):
        return float(text.replace("−", "-").replace("≈", ""))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [(num(row[reference]), num(row[predicted]),
                 "NEC" if "(NEC)" in row["site"] or row["site"].startswith("NEC ") else "NA")
                for row in csv.DictReader(stream)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock_csv", type=Path, help="CSV: site,reference_stock,predicted_stock")
    parser.add_argument("change_csv", type=Path, help="CSV: site,reference_change,predicted_change")
    parser.add_argument("base_plate", type=Path, help="9240 × 2940 original plate containing the unchanged Hailun panel")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stock = read_pairs(args.stock_csv, "reference_stock", "predicted_stock")
    delta = read_pairs(args.change_csv, "reference_change", "predicted_change")
    if len(stock) != 32 or len(delta) != 10:
        parser.error("expected the final 32 stock pairs and 10 change pairs")
    x, y = np.array([(a,b) for a,b,_ in stock]).T
    r, p = pearsonr(x,y)
    rmse = np.mean((y-x)**2)**.5
    R = 1 - np.sum((y-x)**2) / np.sum((x-x.mean())**2)
    iq = np.diff(np.percentile(x,[25,75]))[0] / rmse
    de = np.mean([(a-b)**2 for a,b,_ in delta])**.5
    agree = sum(np.sign(a)==np.sign(b) for a,b,_ in delta)
    original=Image.open(args.base_plate).convert('RGB')
    W,H=original.size
    plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','font.size':13,'axes.linewidth':0.9})
    blue,orange,red='#193866','#d77b37','#a32c20'
    for tag,start,end,data,lim in [('a',0,3060,stock,(20,90)),('c',6150,W,delta,(-13,8))]:
        width=end-start
        fig=plt.figure(figsize=(width/600,H/600),dpi=600)
        ax=fig.add_axes([.165,.14,.80,.77],xlim=lim,ylim=lim)
        ax.plot(lim,lim,'--',color=red,lw=1.05,label='1:1 line',zorder=1)
        for region in ('NEC','NA'):
            xy=[(x,y) for x,y,g in data if g==region]
            if xy:
                ax.scatter(*zip(*xy),s=43 if region=='NEC' else 29,marker='D' if region=='NEC' else 's',color=blue if region=='NEC' else orange,edgecolors='white',linewidths=.3,label=f'{region} (n = {len(xy)})',zorder=3)
        unit=r'(Mg C ha$^{-1}$)'
        if tag=='a':
            ax.set(xlabel=f'SOC stocks in external literature {unit}',ylabel=f'Predicted SOC stocks in this study {unit}')
            ax.legend(loc='upper left',fontsize=11)
            report=f'RMSE = {rmse:.2f}\n$R^2$ = {R:.3f}\nRPIQ = {iq:.2f}\n$p$ < 0.001\n$r$ = {r:.3f}'
        else:
            ax.set(xlabel=f'ΔSOC in published literature {unit}',ylabel=f'Predicted ΔSOC in this study {unit}')
            ax.axhline(0,color='#94a5bd',ls=':',lw=.8)
            ax.axvline(0,color='#94a5bd',ls=':',lw=.8)
            handles,labels=ax.get_legend_handles_labels()
            ax.legend(handles[1:],labels[1:],loc='upper left',fontsize=11)
            report=f'N = {len(delta)} paired changes\nDir. agree = {agree}/{len(delta)} ({agree / len(delta):.0%})\nRMSE = {de:.2f}'
        ax.text(.96,.06,report,transform=ax.transAxes,ha='right',fontsize=11.5)
        fig.text(.052,.94,f'({tag})',fontweight='bold',fontsize=17)
        canvas=FigureCanvasAgg(fig)
        canvas.draw()
        panel=Image.fromarray(np.asarray(canvas.buffer_rgba())).convert('RGB')
        assert panel.size==(width,H)
        original.paste(panel,(start,0))
        plt.close(fig)
    original.save(args.output, dpi=(600, 600))


if __name__ == "__main__":
    main()
