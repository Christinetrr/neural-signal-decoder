
from pathlib import Path
import csv
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from scipy.stats import wilcoxon

all_trials = []
band = (10.5, 13.5)  # mu band

# Target codes in the .mat files -> direction names 
# 1 = right in LR and up in UD, 2 = left in LR and down in UD
tasks = {"LR": {1: "Right", 2: "Left"},
         "UD": {1: "Up", 2: "Down"}}

# Load data
for task in tasks:
    for participant, session in enumerate(["Session 1", "Session 2"], start=1):
        # Skip each participant's first run of each task: those were practice runs
        for path in sorted(Path("data", session).glob(f"*{task}*.mat"))[1:]:
            run_data = loadmat(path)["runData"][0, 0]
            labels = [str(label.item()) for label in run_data["label"].flatten()]
            fs = run_data["fs"].item()

            #PREPROCESSING
            # Select EEG channels
            excluded_channels = ["VEO", "HEO", "EKG", "EMG"]
            eeg_indices = [i for i, ch in enumerate(labels) if ch not in excluded_channels]

            # Bandpass filter the continuous recording (mu band), then cut out trials.
            # Filtering each short trial separately distorts its edges.
            sos = butter(4, band, btype="bandpass", fs=fs, output="sos")
            filtered = sosfiltfilt(sos, run_data["allData"][eeg_indices].astype(float), axis=1)

            for start, end, target, outcome in zip(
                run_data["trialStart"].flatten().astype(int),
                run_data["trialEnd"].flatten().astype(int),
                run_data["target"].flatten(),
                run_data["outcome"].flatten(),
            ):
                all_trials.append({
                    "task": task,
                    "participant": participant,
                    "run": path.stem,
                    "eeg": filtered[:, start:end],
                    "target": int(target),
                    "outcome": int(outcome),
                    "labels": [labels[i] for i in eeg_indices],
                    "fs": fs,
                })


# MDM: Minimum Distance to Mean
channels = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
            "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]


# Feature: normalized covariance matrix of the mu-band motor-cortex EEG
def covariance(trial):
    indices = [trial["labels"].index(ch) for ch in channels]
    cov = np.cov(trial["eeg"][indices])
    cov = cov / np.trace(cov)
    return 0.9 * cov + 0.1 * np.eye(len(channels)) / len(channels)  # shrinkage keeps it invertible


# Apply a function (log, exp, ...) to a symmetric matrix through its eigenvalues
def matrix_function(matrix, function):
    values, vectors = np.linalg.eigh(matrix)
    return vectors @ np.diag(function(values)) @ vectors.T


def mean_covariance(covs):
    return matrix_function(np.mean([matrix_function(c, np.log) for c in covs], axis=0), np.exp)


def riemannian_distance(a, b):
    a_inv_sqrt = matrix_function(a, lambda v: v ** -0.5)
    return np.linalg.norm(np.log(np.linalg.eigvalsh(a_inv_sqrt @ b @ a_inv_sqrt)))


# Classifier: training = average covariance per class; prediction = closest class mean
def mdm_predict(covs, y, train_idx, test_idx):
    means = {target: mean_covariance(covs[train_idx & (y == target)]) for target in [1, 2]}
    return np.array([
        min(means, key=lambda target: riemannian_distance(means[target], cov))
        for cov in covs[test_idx]
    ])


# Leave-one-run-out evaluation
summary_rows, class_rows, run_rows = [], [], []

for task, names in tasks.items():
    for participant in [1, 2]:
        task_trials = [t for t in all_trials if t["task"] == task and t["participant"] == participant]
        online_pvc = (np.sum([t["outcome"] == 1 for t in task_trials])
                      / np.sum([t["outcome"] != 0 for t in task_trials]))  # all trials, as recorded online

        trials = [t for t in task_trials if t["eeg"].shape[1] >= 160]
        runs = np.array([t["run"] for t in trials])
        y = np.array([t["target"] for t in trials])
        outcome = np.array([t["outcome"] for t in trials])
        covs = np.array([covariance(t) for t in trials])

        predictions = np.zeros_like(y)
        for test_run in np.unique(runs):
            test_idx = runs == test_run
            predictions[test_idx] = mdm_predict(covs, y, ~test_idx, test_idx)
            non_aborted = test_idx & (outcome != 0)  # same trials the online PVC is scored on
            run_rows.append({"task": task, "participant": participant, "run": test_run,
                             "trials": int(test_idx.sum()),
                             "accuracy": round((predictions[test_idx] == y[test_idx]).mean(), 4),
                             "accuracy_non_aborted": round((predictions[non_aborted] == y[non_aborted]).mean(), 4),
                             "online_pvc": round(np.mean(outcome[non_aborted] == 1), 4)})

        correct = predictions == y
        completed = outcome != 0  # online PVC ignores timed-out trials

        summary_rows.append({"task": task, "participant": participant, "trials": len(y),
                             "accuracy_all": round(correct.mean(), 4),
                             "accuracy_non_timeout": round(correct[completed].mean(), 4),
                             "online_pvc": round(online_pvc, 4)})

        print(f"\n{task} Participant {participant}: MDM")
        print(f"Trials evaluated: {len(y)}")
        print(f"Accuracy (all trials): {correct.mean():.2%}")
        print(f"Accuracy (non-timeout trials): {correct[completed].mean():.2%}")
        print(f"Online decoder PVC: {online_pvc:.2%}")

        for target, name in names.items():
            is_class = y == target
            class_rows.append({"task": task, "participant": participant, "class": name,
                               "trials": int(is_class.sum()), "correct": int(correct[is_class].sum()),
                               "accuracy": round(correct[is_class].mean(), 4)})
            print(f"  {name}: {correct[is_class].sum()}/{is_class.sum()} correct "
                  f"({correct[is_class].mean():.2%})")


# Wilcoxon signed-rank test: MDM vs online decoder, paired by run (non-aborted trials)
print("\nWilcoxon signed-rank test: MDM vs online decoder, paired by run (non-aborted trials)")
for task in tasks:
    for participant in [1, 2, "both"]:
        pairs = [r for r in run_rows if r["task"] == task and participant in (r["participant"], "both")]
        mdm = np.array([r["accuracy_non_aborted"] for r in pairs])
        online = np.array([r["online_pvc"] for r in pairs])
        result = wilcoxon(mdm, online)  # two-sided; runs with identical scores are dropped
        print(f"{task} Participant {participant}: {len(pairs)} runs, MDM higher in {np.sum(mdm > online)}, "
              f"median difference {np.median(mdm - online):+.1%}, W={result.statistic:.1f}, p={result.pvalue:.4f}")


# Write results
output = Path("results")
output.mkdir(exist_ok=True)
for filename, rows in [("mdm_summary.csv", summary_rows),
                       ("mdm_per_class.csv", class_rows),
                       ("mdm_per_run.csv", run_rows)]:
    with open(output / filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
print(f"\nResults written to {output}/")
