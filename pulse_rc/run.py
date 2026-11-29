"""P1-N1 v1.0. Run python run.py from any directory."""
from pathlib import Path
import csv
import platform
import sys
import numpy as np
import scipy
from scipy import integrate, optimize, signal, special
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
A, TAU, F0 = 1., 1e-4, 3000.
RATE = 2*np.pi*F0
EG = A*A*TAU
PEAK = A*(-np.expm1(-RATE*TAU))
EY = A*A*(TAU + np.expm1(-RATE*TAU)/RATE)


def save_table(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def sample_run(fs, duration, fft_duration):
    dt = 1/fs
    n = round(fs*duration)
    m = round(fs*fft_duration)
    assert m >= n and m % 2 == 0 and np.isclose(fs*TAU, round(fs*TAU))
    index = np.arange(n)
    t = index*dt
    x = A*(index < round(fs*TAU)).astype(float)
    f = np.fft.rfftfreq(m, dt)
    spectrum = dt*np.fft.rfft(x, n=m)
    power = abs(spectrum)**2
    df = fs/m
    # Positive and negative interior bins paired; endpoints appear once.
    eg_fft = df*(power[0]+power[-1]+2*power[1:-1].sum())
    cumulative = 2*integrate.cumulative_trapezoid(power, f, initial=0)
    half_index = np.flatnonzero(power <= power[0]/2)[0]
    sel = slice(half_index-1, half_index+1)
    half = np.interp(power[0]/2, power[sel][::-1], f[sel][::-1])
    b90 = np.interp(.9*eg_fft, cumulative, f)
    minima = signal.find_peaks(-power)[0][:3]
    # Digital numerator starts with zero: x[n] acts during [t[n],t[n+1]).
    num, den, _ = signal.cont2discrete(([RATE], [1., RATE]), dt, method="zoh")
    y = signal.lfilter(num.ravel(), den, x)
    eg = dt*np.dot(x,x)
    ey = dt*np.dot(y,y)
    band = f <= 50000.
    zref = A*TAU*np.sinc(f[band]*TAU)*np.exp(-1j*np.pi*f[band]*TAU)
    magerr = abs(abs(spectrum[band])-abs(zref)).max()
    valid = abs(zref) > .01*A*TAU
    local = np.max(abs(abs(spectrum[band][valid])/abs(zref[valid])-1))
    yref = np.where(index < round(fs*TAU), -A*np.expm1(-RATE*t),
                    PEAK*np.exp(-RATE*(t-TAU)))
    test_bin = np.argmin(abs(f-5000))
    assert abs(f[test_bin]-5000) < 1e-8
    metrics = dict(dc=abs(spectrum[0]), complex5=spectrum[test_bin],
                   eg=eg, eg_fft=eg_fft, half=half, b90=b90, ey=ey,
                   ratio=ey/eg, peak=y.max(), peak_time=t[y.argmax()],
                   wave_err=max(abs(y-yref)), mag_err=magerr, local=local)
    for j, pos in enumerate(minima,1):
        metrics[f"null{j}"] = f[pos]
        metrics[f"null{j}_amp"] = abs(spectrum[pos])
    return metrics, (f,spectrum,t,x,y,yref)


def comparisons(v):
    rows = []
    def add(key, ref, value, unit, scale=None, metric="relative"):
        if scale is None:
            scale = abs(ref)
        error = abs(value-ref)
        pct = 100*error/scale
        rows.append(dict(result=key,reference=ref,measured=value,unit=unit,
                         absolute_error=error,metric=metric,scale=scale,
                         error_percent=pct,passed=bool(pct <= 1)))
    add("R12.2 DC", A*TAU,v["dc"],"V s")
    for j in range(1,4):
        add(f"R12.3 null {j}",j/TAU,v[f"null{j}"],"Hz")
        add(f"null {j} magnitude",0,v[f"null{j}_amp"],"V s",A*TAU,"DC-normalized")
    ref = -1j*2*A*TAU/np.pi
    add("R12.1 G(5 kHz)",ref,v["complex5"],"V s")
    add("real component",0,v["complex5"].real,"V s",abs(ref),"complex-amplitude-normalized")
    add("imag component",ref.imag,v["complex5"].imag,"V s")
    add("R18 worst magnitude error",0,v["mag_err"],"V s",A*TAU,"DC-normalized")
    add("R18 worst local error (reference > 1% DC)",0,v["local"],"fraction",1,"maximum local relative")
    for key, target in [("null1",1/TAU),("half",4429.464706894523),("b90",8485.308606437342)]:
        for factor in [1,2]:
            add(f"R14 {key} {'B' if factor==1 else '2B'}",factor*target,factor*v[key],"Hz")
    for key, target in [("eg",EG),("eg_fft",EG),("ey",EY),("ratio",EY/EG),
                        ("peak",PEAK),("peak_time",TAU)]:
        unit = {"ratio":"1","peak":"V","peak_time":"s"}.get(key,"V^2 s")
        add(key,target,v[key],unit)
    add("R15.1 worst waveform error",0,v["wave_err"],"V",PEAK,"peak-normalized")
    return rows


def reference_check():
    # Python reproduction of V1's continuous mathematics, separate from sampled data.
    half = optimize.brentq(lambda u: np.sinc(u)**2-.5,0,1,xtol=1e-14)
    def fraction(b):
        return 2*integrate.quad(lambda u: np.sinc(u)**2,0,b,epsabs=2e-14)[0]
    b = optimize.brentq(lambda u:fraction(u)-.9,0,1,xtol=1e-14)
    si = special.sici(2*np.pi*b)[0]
    k = F0*TAU
    U = 1024
    nodes, weights = special.roots_legendre(32)
    u = np.arange(U)[:,None]+(1+nodes)/2
    integral = A*A*TAU*np.sum(weights*np.sinc(u)**2/(1+(u/k)**2))
    tail = PEAK**2/(2*RATE)
    return dict(half_root=half,half_residual=np.sinc(half)**2-.5,b90_root=b,
                fraction=fraction(b),fraction_si=2*si/np.pi-2*np.sin(np.pi*b)**2/(np.pi**2*b),
                rise_energy=EY-tail,decay_energy=tail,spectral_integral=integral,
                upper_bound_omitted=2*EG*k*k/(3*np.pi**2*U**3),ratio=EY/EG)


def figures(data, sweeps):
    f,z,t,x,y,yr = data
    mask = f<=50000
    freq = np.r_[-f[mask][:0:-1],f[mask]]
    magnitude = np.r_[abs(z[mask])[:0:-1],abs(z[mask])]
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(freq/1000, EG/A*abs(np.sinc(freq*TAU)),label="Continuous Fourier transform")
    ax.plot(freq[::37]/1000,magnitude[::37],"o",ms=3,mfc="none",label="Scaled FFT (selected bins)")
    ax.set(xlabel="Frequency (kHz)",ylabel="Magnitude (V s)",title="Rectangular pulse spectrum")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT/"main_spectrum.png",dpi=165); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    ax.step(t*1e6,x,where="post",color="0.7",label="Sampled input")
    ax.plot(t*1e6,yr,label="Analytical RC output")
    ax.plot(t[::100]*1e6,y[::100],"o",ms=3,mfc="none",label="ZOH RC output (selected samples)")
    ax.set(xlim=(-5,500),xlabel="Time (microseconds)",ylabel="Voltage (V)",title="RC response to the rectangular pulse")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT/"main_output.png",dpi=165); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    r=[s for s in sweeps if s["test"]=="sampling"]
    ax.loglog([s["fs_Hz"]/1e6 for s in r],[s["complex_error_pct"] for s in r],"o-",label="Complex spectrum at 5 kHz")
    ax.axhline(1,ls="--",color="0.4",label="1% criterion")
    ax.set(xlabel="Sampling frequency (MHz)",ylabel="Relative error (%)",title="Sampling-rate convergence")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT/"support_convergence.png",dpi=150); plt.close(fig)


def main():
    print("P1-N1 v1.0",sys.version,platform.platform(),np.__version__,scipy.__version__,matplotlib.__version__)
    v,data = sample_run(8000000,.001,.04)
    rows=comparisons(v)
    save_table("comparison.csv",rows)
    for r in rows: print(r["result"],r["measured"],r["error_percent"],r["passed"])
    sweeps=[]
    for label,configs in [
        ("sampling",[(fs,.001,.04) for fs in (500000,1000000,2000000,4000000,8000000)]),
        ("duration",[(8000000,t,.04) for t in (.00015,.0003,.0006,.001)]),
        ("fft_grid",[(8000000,.001,t) for t in (.002,.01,.02,.04,.08)])]:
        for fs,duration,fft_duration in configs:
            m,_=sample_run(fs,duration,fft_duration)
            item=dict(test=label,fs_Hz=fs,record_s=duration,df_Hz=1/fft_duration,
                      complex_error_pct=100*abs(m["complex5"]/(-2j*A*TAU/np.pi)-1),
                      energy_error_pct=100*abs(m["ey"]/EY-1),
                      half_Hz=m["half"],b90_Hz=m["b90"],spectrum_error_pct=100*m["mag_err"]/(A*TAU))
            sweeps.append(item)
            print(item)
    save_table("convergence.csv",sweeps)
    validation=reference_check()
    save_table("V1_python.csv",[validation])
    print("V1 Python",validation)
    figures(data,sweeps)
    print("Main acceptance:",sum(r["passed"] for r in rows),"of",len(rows))
    if not all(r["passed"] for r in rows):
        raise RuntimeError("Main configuration failed acceptance")


if __name__ == "__main__":
    main()
