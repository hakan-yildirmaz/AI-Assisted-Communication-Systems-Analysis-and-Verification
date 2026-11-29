"""Measure conventional AM and Hilbert-transform SSB on a coherent record."""
from pathlib import Path
import csv
import platform
import numpy as np
import scipy
from scipy.signal import find_peaks, hilbert
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG = OUT / "main_figures"
FIG.mkdir(parents=True, exist_ok=True)
FM, FC, AC, MU = 1000, 70000, 1.0, 0.6
FS, PERIODS = 1200000, 12
rows = []


def write_csv(name, records):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def check(signal, quantity, ref, value, unit, method, absolute=False):
    if value is None:
        metric, error, status = "not measurable from one line", "", "THEORY ONLY"
    else:
        absolute = absolute or ref == 0
        error = abs(value-ref) if absolute else abs(value-ref)/abs(ref)
        metric = "absolute" if absolute else "relative fraction"
        status = "PASS" if error <= 1e-9 else "FAIL"
    rows.append(dict(signal=signal, quantity=quantity, analytical=ref, measured=value,
                     unit=unit, metric=metric, error=error, method=method, status=status))


def generate(fs, periods):
    t = np.arange(round(fs*periods/FM))/fs
    m = np.cos(2*np.pi*FM*t)
    multi = (2*m + np.cos(4*np.pi*FM*t))/3
    c = np.cos(2*np.pi*FC*t)
    q = hilbert(m).imag
    usb = AC/2*(m*c - q*np.sin(2*np.pi*FC*t))
    return t, (m, multi), (AC*(1+MU*m)*c, AC*(1+MU*multi)*c, usb), q


def spectrum(y, fs):
    coeff = np.fft.fft(y)/len(y)
    freq = np.fft.fftfreq(len(y), 1/fs)
    mag = abs(coeff[:len(y)//2])
    peaks = find_peaks(mag, height=1e-6*max(mag))[0]
    return freq, coeff, peaks


def figure(name, xlabel, ylabel, title):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(loc="upper right", fontsize=8)
    plt.grid(alpha=.2)
    plt.tight_layout()
    plt.savefig(FIG / (name+".png"), dpi=180)
    plt.close()


def verify_envelope(name, msg, y, t, two):
    env = abs(hilbert(y))
    nper = FS//FM
    first = env[:nper]
    minima = np.flatnonzero((first < np.roll(first, 1)) & (first < np.roll(first, -1)))
    maxima = np.flatnonzero(first >= first.max()-1e-12)
    lo, hi = first.min(), first.max()
    expected_times = [1/3, 2/3] if two else [.5]
    check(name, "local minima count per period", len(expected_times), len(minima), "count", "circular neighbors")
    for i, (k, ref) in enumerate(zip(minima, expected_times)):
        check(name, f"minimum {i+1} time", ref, 1000*t[k], "ms", "circular neighbors")
    check(name, "global maximum time", 0, 1000*t[maxima[0]], "ms", "first period maximum")
    check(name, "minimum envelope", .7 if two else .4, lo, "V", "RF analytic magnitude")
    check(name, "maximum envelope", 1.6, hi, "V", "RF analytic magnitude")
    check(name, "extrema ratio", 9/23 if two else .6, (hi-lo)/(hi+lo), "1", "measured envelope")
    index = (hi-lo)/(lo*msg.max()-hi*msg.min())
    check(name, "modulation index", MU, index, "1", "L02A p39 using measured RF and baseband extrema")
    check(name, "negative excursion depth", .3 if two else .6, index*abs(msg.min()), "1", "recovered index times negative excursion")
    signed = (hilbert(y)*np.exp(-2j*np.pi*FC*t)).real
    check(name, "nonpositive signed envelope samples", 0, np.count_nonzero(signed <= 0), "count", "coherent complex demodulation")
    theory = AC*(1+MU*msg)
    check(name, "full envelope max residual", 0, max(abs(env-theory)), "V", "all RF analytic magnitudes")
    show = t <= 3/FM
    plt.figure(figsize=(11, 4))
    plt.plot(t[show]*1000, y[show], lw=.65, label="Sampled AM")
    plt.plot(t[show]*1000, theory[show], color="darkorange", label="Upper theoretical envelope")
    plt.plot(t[show]*1000, -theory[show], color="green", label="Lower theoretical envelope")
    marks = np.flatnonzero(show)[::48]
    plt.plot(t[marks]*1000, env[marks], "k.", ms=2.5, label="Measured envelope (selected samples)")
    plt.xlim(0, 3)
    figure(name+"_wave", "Time (ms)", "Voltage (V)", name+" waveform over three message periods")


def verify_spectrum(name, y, refs, total, width):
    f, c, peaks = spectrum(y, FS)
    check(name, "positive line count", len(refs), len(peaks), "count", "peak detection")
    powers = 2*abs(c[peaks])**2
    for i, (k, (hz, coeff)) in enumerate(zip(peaks, refs)):
        for sign in (1, -1):
            j = sign*k
            tag = f"line {sign*hz/1000:g} kHz "
            check(name, tag+"frequency", sign*hz, f[j], "Hz", "detected peak and mirror bin")
            check(name, tag+"coefficient real", coeff, c[j].real, "V", "complex FFT/N")
            check(name, tag+"coefficient imaginary", 0, c[j].imag, "V", "complex FFT/N")
        check(name, f"tone {hz} peak", 2*coeff, 2*abs(c[k]), "V", "paired FFT amplitude")
        check(name, f"tone {hz} power", 2*coeff**2, powers[i], "V^2", "paired FFT power")
    check(name, "conjugacy max residual", 0, max(abs(c-np.conj(c[(-np.arange(len(c)))%len(c)]))), "V", "all FFT bins")
    for label, value in [("detected pairs", sum(powers)), ("Parseval all bins", sum(abs(c)**2)), ("time mean square", np.mean(y*y))]:
        check(name, "total power "+label, total, value, "V^2", label)
    span = np.ptp(f[peaks])
    if name != "USB":
        center = np.argmax(powers)
        lsb, usb = sum(powers[:center]), sum(powers[center+1:])
        sb = .09 if name=="Single-tone AM" else .05
        for label, ref, val in [("carrier", .5, powers[center]), ("LSB", sb/2, lsb), ("USB", sb/2, usb), ("all sidebands", sb, lsb+usb)]:
            check(name, label+" power", ref, val, "V^2", "detected pairs grouped around largest peak")
        check(name, "efficiency", sb/total, (lsb+usb)/sum(powers), "1", "measured sideband/line power")
        check(name, "transmission bandwidth", width, span, "Hz", "outer detected positive peaks")
    else:
        check(name, "positive line span", 0, span, "Hz", "outer detected positive peaks")
        check(name, "nominal channel bandwidth", FM, None, "Hz", "course channel definition")
        for label, hz in [("carrier", FC), ("unwanted LSB", FC-FM)]:
            k = np.argmin(abs(f-hz))
            check(name, label+" residual", 0, abs(c[k]), "V", "probe at specified rejection frequency")
            check(name, label+" / wanted amplitude", 0, abs(c[k])/max(abs(c[peaks])), "1", "amplitude normalized to USB")
    plt.figure(figsize=(8, 4))
    band = (f>=65000)&(f<=75000)
    plt.plot(f[band]/1000, abs(c[band]), ".", ms=2, color="gray", label="FFT bins")
    plt.stem(f[peaks]/1000, abs(c[peaks]), label="Detected positive-frequency lines", basefmt=" ")
    plt.xlim(65,75)
    plt.ylim(0, 1.25*max(abs(c[peaks])))
    figure(name+"_fft", "Frequency (kHz)", "Two-sided coefficient magnitude (V)", name+" spectrum (positive RF detail)")


def main():
    print(platform.python_version(), np.__version__, scipy.__version__, matplotlib.__version__)
    t, messages, signals, q = generate(FS, PERIODS)
    print("fs, N, T, df:", FS, len(t), len(t)/FS, FS/len(t))
    for i, name in enumerate(("Single-tone AM", "Two-tone AM")):
        verify_envelope(name, messages[i], signals[i], t, bool(i))
    for name, y, refs, power, bw in zip(
            ("Single-tone AM","Two-tone AM","USB"), signals,
            ([(69000,.15),(70000,.5),(71000,.15)],
             [(68000,.05),(69000,.1),(70000,.5),(71000,.1),(72000,.05)], [(71000,.25)]),
            (.59,.55,.125), (2000,4000,None)):
        verify_spectrum(name,y,refs,power,bw)
    check("Hilbert", "signed sine max residual", 0, max(abs(q-np.sin(2*np.pi*FM*t))), "1", "pointwise comparison")
    phasor = 2*np.mean(q*np.exp(-2j*np.pi*FM*t))
    check("Hilbert", "peak amplitude", 1, abs(phasor), "1", "complex projection")
    check("Hilbert", "phase versus cosine", -90, np.angle(phasor,deg=True), "deg", "complex projection")
    write_csv("comparison.csv", rows)
    tests = []
    for fs, periods in [(240000,12),(400000,12),(FS,12),(FS,3),(FS,6),(FS,3.25)]:
        _, _, sig, _ = generate(fs, periods)
        f,c,k = spectrum(sig[1],fs)
        included = np.zeros(len(c),dtype=bool)
        included[np.r_[k,-k]] = True
        tests.append(dict(fs=fs,periods=periods,N=len(c),df=fs/len(c),detected=len(k),
                          carrier_est_Hz=f[k[np.argmax(abs(c[k]))]],strongest_coefficient=max(abs(c[k])),
                          total_time=np.mean(sig[1]**2),min_envelope=min(abs(hilbert(sig[1]))),
                          power_outside_detected_pairs=sum(abs(c[~included])**2)))
    write_csv("controlled_tests.csv",tests)
    for item in tests:
        print(item)
    for row in rows:
        print(row["signal"], row["quantity"], row["measured"], row["status"])
    print("Status totals:", {s:sum(row["status"]==s for row in rows) for s in ("PASS","FAIL","THEORY ONLY")})
    if any(row["status"]=="FAIL" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
