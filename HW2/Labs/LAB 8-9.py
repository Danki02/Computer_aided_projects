import random
from queue import PriorityQueue
import matplotlib.pyplot as plt
from itertools import count
import pandas as pd
import numpy as np
from scipy import stats as st
from tqdm import tqdm
import seaborn as sns

class Ecosystem:
    def __init__(self, seed=42, init_c=10, init_h=50, params=None):
        # Initialize RNG for reproducibility
        random.seed(seed)
        self.time = 0
        # store simulation parameters (dict). Caller should provide keys used below.
        self.params = params if params else {}
        # monotonic counter used to break ties in PriorityQueue entries
        self.counter = count()

        # Populations: each individual is represented as a dict with sex, pregnancy flag and age
        self.carnivores = [{'sex': random.choice(['M','F']), 'pregnant': False, 'age':0} for _ in range(init_c)]
        self.herbivores = [{'sex': random.choice(['M','F']), 'pregnant': False, 'age':0} for _ in range(init_h)]

        # Future Event Set (FES) implemented as a priority queue of (time, tie-breaker, event_type, species_list, individual)
        self.events = PriorityQueue()

        # Time series and population history
        self.time_series = []
        self.history_c = []
        self.history_h = []

        # Metrics (lists accumulating daily counts)
        self.n_births_H = []
        self.n_births_C = []
        self.n_natural_deaths_H = []
        self.n_natural_deaths_C = []
        self.n_predation = []
        self.n_conflict_H = []
        self.n_conflict_C = []
        self.HC_ratio = []

    def schedule_event(self, time, event_type, species, individual):
        """
        Schedule an event into the FES.
        Stored tuple: (event_time, tie_breaker, event_type, species_reference, individual_reference)
        tie_breaker ensures deterministic ordering for events with identical time.
        """
        self.events.put((time, next(self.counter), event_type, species, individual))

    def run(self, max_time=365):
        """
        Run the discrete-time simulation for max_time steps (interpreted here as days).
        Returns a pandas DataFrame with daily metrics.
        """
        for t in range(int(max_time)):
            self.time = t
            self.time_series.append(t)

            # Daily counters reset
            daily_birth_H = daily_birth_C = 0
            daily_death_H = daily_death_C = 0
            daily_predation = 0
            daily_conflict_H = daily_conflict_C = 0

            # Aging and natural death:
            # For each species, remove individuals with probability mu (natural death rate).
            for species, mu, deaths, name in [
                (self.carnivores, self.params['mu_C'], daily_death_C, 'C'),
                (self.herbivores, self.params['mu_H'], daily_death_H, 'H')
            ]:
                removed = 0
                new_species = []
                for ind in species:
                    # survive with probability (1 - mu)
                    if random.random() > mu:
                        new_species.append(ind)
                    else:
                        removed += 1
                # assign the daily death counts to the appropriate variable
                if name == 'C':
                    daily_death_C = removed
                else:
                    daily_death_H = removed
                # update the species list in-place
                species[:] = new_species

            # Reproduction: if there is at least one available male and a female,
            # each available female becomes pregnant with probability beta.
            # A birth event is scheduled after a gestation period.
            for species, beta, gestation, daily_birth, name in [
                (self.carnivores, self.params['beta_C'], self.params['gestation_mean'], daily_birth_C, 'C'),
                (self.herbivores, self.params['beta_H'], self.params['gestation_mean'], daily_birth_H, 'H')
            ]:
                males = [ind for ind in species if ind['sex'] == 'M' and not ind['pregnant']]
                females = [ind for ind in species if ind['sex'] == 'F' and not ind['pregnant']]
                for f in females:
                    # if there is at least one male and chance permits, mark pregnant and schedule birth
                    if males and random.random() < beta:
                        f['pregnant'] = True
                        self.schedule_event(self.time + gestation, 'birth', species, f)

            # Handle scheduled births whose time has come (or passed).
            # Events are processed in time order; if the female is still in the population,
            # the newborn is appended and the mother's pregnant flag cleared.
            while not self.events.empty() and self.events.queue[0][0] <= self.time:
                _, _, event_type, species, f = self.events.get()
                if event_type == 'birth' and f in species:
                    species.append({'sex': random.choice(['M','F']), 'pregnant': False, 'age':0})
                    f['pregnant'] = False
                    if species == self.herbivores:
                        daily_birth_H += 1
                    else:
                        daily_birth_C += 1

            # Intra-specific conflicts (same species, same sex).
            # For each pair of same-sex individuals, with probability gamma a fight occurs and a victim is removed.
            for species, gamma, name in [
                (self.carnivores, self.params['gamma_C'], 'C'),
                (self.herbivores, self.params['gamma_H'], 'H')
            ]:
                for sex in ['M', 'F']:
                    same_sex = [ind for ind in species if ind['sex'] == sex]
                    # number of unordered pairs among same-sex individuals
                    n_pairs = len(same_sex) * (len(same_sex) - 1) // 2
                    removed = 0
                    # iterate possible conflicts
                    for _ in range(n_pairs):
                        if same_sex and random.random() < gamma:
                            victim = random.choice(same_sex)
                            # remove victim from population and the same_sex temporary list
                            species.remove(victim)
                            same_sex.remove(victim)
                            removed += 1
                    if name == 'C':
                        daily_conflict_C += removed
                    else:
                        daily_conflict_H += removed

            # Predation: each carnivore may attempt predation with prob alpha,
            # and if successful (probability p_kill) a randomly chosen herbivore is removed.
            predation_today = 0
            for c in self.carnivores:
                if self.herbivores and random.random() < self.params['alpha']:
                    if random.random() < self.params['p_kill']:
                        victim = random.choice(self.herbivores)
                        self.herbivores.remove(victim)
                        predation_today += 1
            daily_predation = predation_today

            # Resource competition effects (modeled here as accelerated aging).
            # If herbivore population exceeds H_thresh, herbivores age faster (approximation).
            if len(self.herbivores) > self.params['H_thresh']:
                for h in self.herbivores:
                    if random.random() < 0.05:
                        h['age'] += 1
            # If H/C ratio falls below threshold, carnivores age faster (approximation).
            if len(self.herbivores) / max(len(self.carnivores), 1) < self.params['HC_ratio_thresh']:
                for c in self.carnivores:
                    if random.random() < 0.05:
                        c['age'] += 1

            # Save daily metrics
            self.history_c.append(len(self.carnivores))
            self.history_h.append(len(self.herbivores))
            self.n_births_H.append(daily_birth_H)
            self.n_births_C.append(daily_birth_C)
            self.n_natural_deaths_H.append(daily_death_H)
            self.n_natural_deaths_C.append(daily_death_C)
            self.n_predation.append(daily_predation)
            self.n_conflict_H.append(daily_conflict_H)
            self.n_conflict_C.append(daily_conflict_C)
            # safe division for HC ratio (avoid division by zero)
            self.HC_ratio.append(len(self.herbivores) / max(len(self.carnivores), 1))

        # Return a pandas DataFrame containing the recorded time-series and metrics
        data = pd.DataFrame({
            "time": self.time_series,
            "C": self.history_c,
            "H": self.history_h,
            "birth_H": self.n_births_H,
            "birth_C": self.n_births_C,
            "death_H": self.n_natural_deaths_H,
            "death_C": self.n_natural_deaths_C,
            "predation": self.n_predation,
            "conflict_H": self.n_conflict_H,
            "conflict_C": self.n_conflict_C,
            "HC_ratio": self.HC_ratio
        })
        return data

def plot_population(time_series, carnivores, herbivores):
    plt.figure(figsize=(10, 6))
    plt.plot(time_series, carnivores, label="Carnivores (C)")
    plt.plot(time_series, herbivores, label="Herbivores (H)")
    plt.xlabel("Time")
    plt.ylabel("Population")
    plt.title("Dynamics of Carnivores and Herbivores")
    plt.legend()
    plt.show()

# Funzione per plotting metriche
def plot_metric(time_series, values, title, ylabel):
    plt.figure(figsize=(10,6))
    plt.plot(time_series, values)
    plt.xlabel("Time (days)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.show()

def plot_all_cumulative(time_series, births_H, births_C, predation, conflict_H, conflict_C, scenario_name=None):
    # Calcola cumulativi
    births_H_cum = np.cumsum(births_H)
    births_C_cum = np.cumsum(births_C)
    predation_cum = np.cumsum(predation)
    conflict_H_cum = np.cumsum(conflict_H)
    conflict_C_cum = np.cumsum(conflict_C)

    plt.figure(figsize=(12,6))

    plt.plot(time_series, births_H_cum, label="Herbivore Births", color='green', linewidth=2)
    plt.plot(time_series, births_C_cum, label="Carnivore Births", color='red', linewidth=2)
    plt.plot(time_series, predation_cum, label="Predation Events", color='orange', linewidth=2)
    plt.plot(time_series, conflict_H_cum, label="Herbivore Conflicts", color='lightgreen', linewidth=2)
    plt.plot(time_series, conflict_C_cum, label="Carnivore Conflicts", color='pink', linewidth=2)

    plt.xlabel("Time (days)")
    plt.ylabel("Cumulative Events")
    if scenario_name:
        plt.title(f"Cumulative Population Events - Scenario: {scenario_name.replace('_',' ').title()}")
    else:
        plt.title("Cumulative Population Events")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_correlation_heatmap(births_H, births_C, deaths_H, deaths_C, predation, conflict_H, conflict_C, scenario_name=None):

    # Costruisce DataFrame
    df = pd.DataFrame({
        "H_births": births_H,
        "C_births": births_C,
        "H_deaths": deaths_H,
        "C_deaths": deaths_C,
        "predation": predation,
        "H_conflict": conflict_H,
        "C_conflict": conflict_C
    })

    # Matrice di correlazione
    corr = df.corr()

    #rimpiazza NaN/infinite → 0
    corr = corr.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Heatmap con clustering
    sns.clustermap(
        corr,
        annot=True,
        cmap="coolwarm",
        linewidths=0.8,
        figsize=(10, 10)
    )

    if scenario_name:
        plt.suptitle(f"Correlation Heatmap with Clustering – Scenario: {scenario_name}", y=1.02, fontsize=14)
    else:
        plt.suptitle("Correlation Heatmap with Clustering", y=1.02, fontsize=14)

    plt.show()

params_extreme = {
    "beta_H": 0.008,
    "beta_C": 0.003,
    "gamma_H": 0.002,
    "gamma_C": 0.002,
    "alpha": 0.005,
    "p_kill": 0.85,
    "mu_H": 1/3650.0,
    "mu_C": 1/3650.0,
    "gestation_mean": 90,
    "H_thresh": 80,
    "HC_ratio_thresh": 3.0
}

eco = Ecosystem(seed=42, init_c=20, init_h=60, params=params_extreme)
df_metrics = eco.run(max_time=365)  # df_metrics has all the metrics

plt.figure(figsize=(14,5))
plt.plot(df_metrics['time'], df_metrics['H'], label="Herbivores (H)", color="green")
plt.plot(df_metrics['time'], df_metrics['C'], label="Carnivores (C)", color="red")
plt.xlabel("Time (days)")
plt.ylabel("Population")
plt.title("Ecosystem Population Over Time")
plt.legend()
plt.grid(True, ls="--", alpha=0.5)
plt.show()

metrics_to_plot = ['birth_H','birth_C','predation','conflict_H','conflict_C']
for metric in metrics_to_plot:
    plt.figure(figsize=(12,4))
    plt.plot(df_metrics['time'], df_metrics[metric], label=metric)
    plt.xlabel("Time (days)")
    plt.ylabel("Count")
    plt.title(f"{metric} over Time")
    plt.grid(True, ls="--", alpha=0.5)
    plt.legend()
    plt.show()

plot_all_cumulative(
    df_metrics['time'],
    df_metrics['birth_H'],
    df_metrics['birth_C'],
    df_metrics['predation'],
    df_metrics['conflict_H'],
    df_metrics['conflict_C']
)

# Medium scenario
params_medium = {
    "beta_H": 0.005,        # herbivore mating/encounter rate (medium–high)
    "beta_C": 0.002,        # carnivore mating/encounter rate (medium)
    "gamma_H": 0.001,       # intraspecific conflict rate among herbivores (moderate)
    "gamma_C": 0.001,       # intraspecific conflict rate among carnivores (moderate)
    "alpha": 0.004,         # encounter rate between carnivores and herbivores
    "p_kill": 0.7,          # probability of a successful kill given a predation attempt
    "mu_H": 1/3650.0,       # natural mortality rate for herbivores
    "mu_C": 1/3650.0,       # natural mortality rate for carnivores
    "gestation_mean": 90,   # mean gestation period (days)
    "H_thresh": 70,         # herbivore overpopulation threshold for resource competition
    "HC_ratio_thresh": 2.5  # minimum H/C ratio before carnivores face resource competition
}


# Extreme-low scenario
params_extreme_low = {
    "beta_H": 0.002,        # herbivore mating rate (low)
    "beta_C": 0.001,        # carnivore mating rate (low)
    "gamma_H": 0.003,       # strong intraspecific conflict among herbivores
    "gamma_C": 0.003,       # strong intraspecific conflict among carnivores
    "alpha": 0.008,         # very high carnivore–herbivore encounter rate
    "p_kill": 0.95,         # near-certain kill once a predation attempt occurs
    "mu_H": 1/3000.0,       # slightly higher natural mortality for herbivores
    "mu_C": 1/3000.0,       # slightly higher natural mortality for carnivores
    "gestation_mean": 80,   # shorter gestation period (faster reproduction cycle)
    "H_thresh": 50,         # lower threshold before herbivores face resource stress
    "HC_ratio_thresh": 3.5  # higher minimum H/C ratio needed to sustain carnivores
}


# Extreme-high scenario
params_extreme_high = {
    "beta_H": 0.01,         # herbivore mating rate (very high)
    "beta_C": 0.004,        # carnivore mating rate (higher than baseline)
    "gamma_H": 0.001,       # low intraspecific conflict among herbivores
    "gamma_C": 0.001,       # low intraspecific conflict among carnivores
    "alpha": 0.003,         # low predator–prey encounter rate
    "p_kill": 0.6,          # lower kill probability per predation attempt
    "mu_H": 1/4000.0,       # reduced natural mortality (herbivores)
    "mu_C": 1/4000.0,       # reduced natural mortality (carnivores)
    "gestation_mean": 100,  # longer gestation period (slower reproduction)
    "H_thresh": 100,        # high herbivore threshold before resource competition emerges
    "HC_ratio_thresh": 2.0  # lower minimum H/C ratio required for carnivores
}

eco_medium = Ecosystem(seed=42, init_c=20, init_h=60, params=params_medium )
df_metrics_medium = eco_medium.run(max_time=365)

eco_extreme_low = Ecosystem(seed=42, init_c=20, init_h=60, params=params_extreme_low )
df_metrics_extreme_low= eco_extreme_low.run(max_time=365)

eco_extreme_high = Ecosystem(seed=42, init_c=20, init_h=60, params=params_extreme_high )
df_metrics_extreme_high= eco_extreme_high.run(max_time=365)

total_df_metrics = [(df_metrics_medium,"Case 1"),(df_metrics_extreme_low,"Case 2"),(df_metrics_extreme_high,"Case 3")]

for df_data, scenario_name in total_df_metrics:
    plt.figure(figsize=(14,5))
    plt.plot(df_data['time'], df_data['H'], label="Herbivores (H)", color="green")
    plt.plot(df_data['time'], df_data['C'], label="Carnivores (C)", color="red")
    plt.xlabel("Time (days)")
    plt.ylabel("Population")
    plt.title(f"Ecosystem Population Over Time for scenario {scenario_name}")
    plt.legend()
    plt.grid(True, ls="--", alpha=0.5)
    plt.show()

for df_data, scenario_name in total_df_metrics:
    metrics_to_plot = ['birth_H','birth_C','predation','conflict_H','conflict_C']
    for metric in metrics_to_plot:
        plt.figure(figsize=(12,4))
        plt.plot(df_metrics['time'], df_metrics[metric], label=metric)
        plt.xlabel("Time (days)")
        plt.ylabel("Count")
        plt.title(f"{metric} over Time for scenario {scenario_name}")
        plt.grid(True, ls="--", alpha=0.5)
        plt.legend()
        plt.show()

for df_data, scenario_name in total_df_metrics:
    plot_all_cumulative(
        df_data['time'],
        df_data['birth_H'],
        df_data['birth_C'],
        df_data['predation'],
        df_data['conflict_H'],
        df_data['conflict_C'],
        scenario_name=scenario_name
    )

for data, scenario_name in total_df_metrics:
    plot_correlation_heatmap(
        data["birth_H"], data["birth_C"],
        data["death_H"], data["death_C"],
        data["predation"],
        data["conflict_H"], data["conflict_C"],
        scenario_name= scenario_name
    )

def run_sequential_ecosystem_warmup(
    params,
    init_h=50,
    init_c=10,
    max_time=365,             # simulation length (days)
    metric_key="H",           # metric to analyze: "H", "C", "HC_ratio", etc.
    initial_n=10,
    precision_P=0.05,         # target relative precision
    alpha=0.05,               # confidence level parameter (for CI)
    max_batches=2000,
    window=30,                # window size for local averages (in same units as df["time"])
    step=10,                  # step between windows
    warmup_days=2             # number of days discarded as warm-up
):
    """
    Sequential replication procedure for the ecosystem simulation, including warm-up removal.
    After removing the first `warmup_days` from each simulation, moving-window means are computed,
    and batch-independent replications are added until the target relative precision is achieved.

    Parameters:
    - params:         ecosystem parameters dictionary
    - init_h, init_c: initial population sizes
    - max_time:       total simulated days
    - metric_key:     which column of the dataframe to estimate (e.g., "H", "C", "HC_ratio")
    - initial_n:      initial number of independent replications
    - precision_P:    stopping condition on max relative CI width
    - alpha:          significance level (1-alpha = CI level)
    - max_batches:    maximum number of allowed replications
    - window:         averaging window length (days)
    - step:           step between consecutive windows
    - warmup_days:    number of days to discard at the beginning (burn-in)
    """

    print(f"\n--- Sequential Ecosystem with Warm-up ---")
    print(f"Metric: {metric_key} | Target rel precision: {precision_P*100:.1f}% | CI: {100*(1-alpha):.0f}%")
    print(f"Simulation horizon={max_time} days | Warm-up={warmup_days} days | "
          f"Window={window} step={step} | Max batches={max_batches}")

    # Warm-up removal threshold (same unit as df["time"], i.e., days)
    warmup_time = warmup_days

    # Window start times after warm-up
    times = np.arange(0, max_time - warmup_days - window + 1, step)
    W = len(times)
    if W == 0:
        raise ValueError("Window/step too large for available horizon after warm-up.")

    per_rep_list = []

    # Run a single Monte Carlo replication
    def run_one_sim(seed):
        eco = Ecosystem(seed=seed, init_c=init_c, init_h=init_h, params=params)
        df = eco.run(max_time=max_time)  # dataframe with all metrics

        # ---- Warm-up removal ----
        df = df[df["time"] >= warmup_time].copy()
        df["time"] = df["time"] - warmup_time  # rebase time starting at zero

        # ---- Moving-window mean computation ----
        reps_vals = []
        for t0 in times:
            sel = df[(df["time"] >= t0) & (df["time"] < t0 + window)][metric_key].values
            if len(sel) > 0:
                reps_vals.append(np.mean(sel))
            else:
                reps_vals.append(np.nan)

        return np.array(reps_vals)


    # Step 1: Initial replications

    for i in range(initial_n):
        per_rep_list.append(run_one_sim(seed=i))

    per_rep_matrix = np.array(per_rep_list)   # shape (n_reps, W)

    # Compute window-based means, CIs, and relative errors

    def compute_stats(matrix):
        n = matrix.shape[0]

        # Handle small-sample edge cases
        if n < 2:
            means = np.nanmean(matrix, axis=0) if n == 1 else np.full(W, np.nan)
            return means, np.full(W, np.nan), np.full(W, np.nan), np.full(W, float('inf'))

        means = np.nanmean(matrix, axis=0)
        stds = np.nanstd(matrix, axis=0, ddof=1)

        tval = st.t.ppf(1 - alpha/2, df=n-1)
        half_width = tval * stds / np.sqrt(n)

        ci_low = means - half_width
        ci_high = means + half_width

        # Relative error: CI width divided by mean magnitude
        rel_err = (2 * half_width) / (np.abs(means) + 1e-9)
        rel_err[np.isnan(means)] = float('inf')

        return means, ci_low, ci_high, rel_err

    # Initial computation
    means, ci_low, ci_high, rel_err = compute_stats(per_rep_matrix)
    max_rel_err = np.nanmax(rel_err)
    print(f"After {per_rep_matrix.shape[0]} reps: max relative error = {max_rel_err:.4f}")


    # Add more replications until precision is reached
    while (per_rep_matrix.shape[0] < max_batches) and (
        not np.isfinite(max_rel_err) or max_rel_err > precision_P
    ):
        next_seed = per_rep_matrix.shape[0]
        per_rep_list.append(run_one_sim(seed=next_seed))
        per_rep_matrix = np.array(per_rep_list)

        means, ci_low, ci_high, rel_err = compute_stats(per_rep_matrix)
        max_rel_err = np.nanmax(rel_err)

        print(f"Reps: {per_rep_matrix.shape[0]} | max_rel_err: {max_rel_err:.4f}")

    n_reps = per_rep_matrix.shape[0]
    if max_rel_err <= precision_P:
        print(f"\nPrecision reached: max relative error = {max_rel_err:.4f} with {n_reps} reps.")
    else:
        print(f"\nPrecision NOT reached after {n_reps} reps; max_rel_err = {max_rel_err:.4f}")

    return {
        "times": times,
        "means": means,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "rel_err_per_window": rel_err,
        "n_reps": n_reps,
        "per_rep_matrix": per_rep_matrix
    }

# Run sequential estimation with warm-up
out = run_sequential_ecosystem_warmup(
    params=params_extreme,
    init_h=50,
    init_c=10,
    max_time=365,        # total simulated days
    metric_key="H",
    initial_n=10,
    precision_P=0.05,
    alpha=0.05,
    window=30,
    step=10,
    warmup_days=100      # discard the first 100 days
)

# Extract results
times_days = out["times"]       # window start times (days after warm-up)
means = out["means"]
ci_low = out["ci_low"]
ci_high = out["ci_high"]
rel_err = out["rel_err_per_window"]

# Plot: moving-window mean with confidence intervals
plt.figure(figsize=(14, 5))
plt.plot(times_days, means, label="Mean Herbivores (ensemble avg)", color="blue")
plt.fill_between(times_days, ci_low, ci_high, alpha=0.3, color="blue",
                 label="95% CI")

plt.xlabel("Time (days) [After 100-day Warm-up]")
plt.ylabel("Herbivore Population (H)")
plt.title(f"Sequential Ecosystem Estimate (n_reps={out['n_reps']})")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

if len(times_days) > 0:
    plt.xlim(times_days[0], times_days[-1])

plt.show()

# Plot: relative error per window
plt.figure(figsize=(14, 3))
plt.plot(times_days, rel_err, 'r.-', label="Relative Error per Window")
plt.axhline(0.05, color='k', linestyle='--', label="Target Precision (0.05)")

plt.xlabel("Time (days) [After 100-day Warm-up]")
plt.ylabel("Relative Error")
plt.title("Final Relative Error per Window")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

if len(times_days) > 0:
    plt.xlim(times_days[0], times_days[-1])

plt.show()

# Final aggregated summary over all windows
final_mean = np.nanmean(means)
final_ci_low = np.nanmean(ci_low)
final_ci_high = np.nanmean(ci_high)
final_rel_err = np.nanmax(rel_err)

print("\n--- Final Summary ---")
print("Metric: Herbivore population (H)")
print(f"Number of replications performed: {out['n_reps']}")
print(f"Final mean over all windows: {final_mean:.2f}")
print(f"95% Confidence Interval: [{final_ci_low:.2f}, {final_ci_high:.2f}]")
print(f"Maximum relative error across windows: {final_rel_err:.4f}")