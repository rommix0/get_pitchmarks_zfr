# pitchmark distance (samples) to hertz:
#
#       f0 = sample_rate / pitchmark_distance
#
# pitch mark detector (zfr method)
#
# author: anthony c. bartman (@rommix0)
# date:   6/23/2026

from scipy.signal import filtfilt
import soundfile as sf
import numpy as np
import sys

# zero frequency resonator filter
def zfr(aud, sr=16000, r=0.98):
    winSize = int(sr * 0.015)
    window = np.ones(winSize)
    def detrender(x):
        rm = np.convolve(x, window, mode='full')
        rm = rm[int(winSize/2):len(rm)-int(winSize/2)]
        norm = np.convolve(np.ones(len(x)), window, mode='full')
        norm = norm[int(winSize/2):len(norm)-int(winSize/2)]
        rm = rm / norm
        return x[:-1] - rm

    # difference the signal
    new_data = np.zeros_like(data)
    for x in range(1, len(data)):
        new_data[x] = data[x] - data[x-1]

    # IIR zero phase zero frequency resonator
    new_data = filtfilt([1.0], [1.0, -r], new_data)
    new_data = filtfilt([1.0], [1.0, -r], new_data)

    # detrend signal
    for i in range(4):
        new_data = detrender(new_data)

    # scale it down
    new_data /= np.amax(np.abs(new_data))

    return new_data

# get pitchmarks (all-in-one function)
def get_pitchmarks(aud, sr=16000):
    filtered = zfr(aud, sr)
    return np.append(0, np.nonzero((filtered[:-1] > 0) & (filtered[1:] < 0))[0])

# determine good pitchmark distance range
# using the z-score method
def determine_good_range(pm, alpha=3.0):
    diffs = np.diff(pm)
    mn = np.mean(diffs)
    sd = np.std(diffs)
    min_pmd = np.floor(mn - alpha * sd)
    max_pmd = np.floor(mn + alpha * sd)
    return min_pmd, max_pmd

# parse arguments
args = sys.argv[1:]
if len(args) != 1:
    print('usage: get_pitchmarks.py {wav_file}')
    sys.exit(1)
in_file = args[0]

# MAIN PROGRAM
if __name__ == '__main__':
    # load in the audio file to evaluate
    data, sr = sf.read(in_file)

    # get pitchmarks
    pm = get_pitchmarks(data, sr)

    # determine good range
    pm_min, pm_max = determine_good_range(pm)

    # find the best pitchmarks
    best_pm = [pm[0]]; mod = None
    for x in range(1, len(pm)):
        if mod is not None:
            # fallback if pitchmark distance too short
            diff = pm[x] - mod
        else:
            diff = pm[x] - pm[x-1]
        if diff >= pm_min and diff <= pm_max:
            best_pm.append(pm[x])
            mod = None
        elif diff < pm_min and mod is None:
            mod = pm[x-1]
    # add last pitchmark if not seen
    if best_pm[-1] != pm[-1]:
        best_pm.append(pm[-1])

    # output best pitchmarks to standard output
    prev_mark = 0
    for mark in best_pm:
        dist = mark - prev_mark
        prev_mark = mark
        if dist >= pm_min and dist <= pm_max:
            # simple voicing detection
            # and conversion to F0 (hz)
            f0 = sr / dist
        else:
            f0 = 0.0

        # pitchmark in seconds
        pmark = mark / sr

        # print to standard output
        print(f'{pmark:.6f}\t{f0:.1f}')
