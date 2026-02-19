import numpy as np
import matplotlib.pyplot as plt
from queue import PriorityQueue
from dataclasses import dataclass, field
import random
import statistics
import math, scipy.stats as st
from tqdm import tqdm
import pandas as pd
import math

class AirportSimulation:
    def __init__(self, numero_arrivi_hour=100, service_time_mean=1.5, service_time_sigma=0.5, n_controlli=2,
                 Tempo_run=8, seed=42):

        # Main parameters
        self.numero_arrivi = numero_arrivi_hour
        self.lmbd = numero_arrivi_hour / 60  # arrivals per minute
        self.n_controlli = n_controlli
        self.T_max = Tempo_run * 60  # simulation time in minutes

        self.service_mean = service_time_mean
        self.service_sigma = service_time_sigma

        random.seed(seed)
        np.random.seed(seed)

        # Landside activities
        self.landside = {
            "bar": {"p_visit": 0.3, "time": (5, 15)},
            "restaurant": {"p_visit": 0.1, "time": (10, 25)},
            "newsstand": {"p_visit": 0.2, "time": (5, 15)},
            "vending_machine": {"p_visit": 0.5, "time": (2, 8)}
        }

        # Airside activities
        self.airside = {
            "duty_free": {"p_visit": 0.4, "time": (10, 30)},
            "airside_bar": {"p_visit": 0.2, "time": (5, 15)},
            "electronics_store": {"p_visit": 0.15, "time": (5, 20)},
        }

        # Security checkpoints
        self.controllo = [{"state": "idle", "use_time": 0, "last": 0, "queue": []}
                          for _ in range(n_controlli)]

        self.events = PriorityQueue()
        self.time = 0
        self.queue_sicurezza = []  # security queue
        self.requests = []

        # Sampling variables used for plots
        self.samples = []       # Availability (fraction idle)
        self.util_samples = []  # Utilization (fraction busy)
        self.block_samples = [] # Blocking fraction (all busy)
        self.queue_samples = [] # Queue length
        self.sample_times = []
        self.sample_interval = 5  # minutes

    # --- Distribution and scheduling functions ---
    def _service_duration(self):
        duration = np.random.normal(self.service_mean, self.service_sigma)
        return max(0.1, duration)

    def _next_arrival(self, t):
        return t + np.random.exponential(1 / self.lmbd)

    def choose_randomic_side(self, locations):
        times_spent = []
        for _, info in locations.items():
            if random.random() < info["p_visit"]:
                a, b = info["time"]
                times_spent.append(random.uniform(a, b))
        return sum(times_spent)

    def choose_randomic_landside(self):
        return self.choose_randomic_side(self.landside)

    def choose_randomic_airside(self):
        return self.choose_randomic_side(self.airside)

    def _schedule(self, time, etype, data=None, prio=0):
        self.events.put((time, prio, etype, data))

    # --- Event handlers ---

    def _handle_arrival(self):
        time_at_security_check = self.time + self.choose_randomic_landside()

        req_data = {
            "id": len(self.requests),
            "arrival_terminal": self.time,
            "arrival_security": time_at_security_check,
            "start_service": None,
            "end_service": None,
            "end_airside": None,
            "served": False,
            "trip": None,
            "queued": False  # Flag to track blocking (queued)
        }
        self.requests.append(req_data)

        self._schedule(time_at_security_check, "security_queue", req_data, prio=5)
        self._schedule(self._next_arrival(self.time), "arrival")

    def _handle_security_queue(self, passenger):
        server_idx = next((i for i, c in enumerate(self.controllo)
                           if c["state"] == "idle"), None)

        # A checkpoint is free
        if server_idx is not None:
            server = self.controllo[server_idx]
            server["state"] = "busy"
            server["last"] = self.time
            service_time = self._service_duration()

            passenger["start_service"] = self.time
            passenger["end_service"] = self.time + service_time
            passenger["served"] = True
            passenger["trip"] = service_time

            self._schedule(self.time + service_time, "end_security",
                           {"server": server, "passenger": passenger})

        else:
            # All checkpoints busy → passenger enters queue
            passenger["queued"] = True
            self.queue_sicurezza.append(passenger)

    def _handle_end_security(self, data):
        server = data["server"]
        passenger = data["passenger"]

        time_airside = self.choose_randomic_airside()
        self._schedule(self.time + time_airside, "gate_arrival",
                       {"passenger": passenger})

        # Free the server
        server["state"] = "idle"
        server["use_time"] += self.time - server["last"]
        server["last"] = self.time

        # Serve next passenger in queue
        if self.queue_sicurezza:
            next_passenger = self.queue_sicurezza.pop(0)
            server["state"] = "busy"
            server["last"] = self.time
            service_time = self._service_duration()

            next_passenger["start_service"] = self.time
            next_passenger["end_service"] = self.time + service_time
            next_passenger["served"] = True
            next_passenger["trip"] = service_time

            self._schedule(self.time + service_time, "end_security",
                           {"server": server, "passenger": next_passenger})

    def _handle_gate_arrival(self, data):
        passenger = data["passenger"]
        passenger["end_airside"] = self.time

    def _sample(self):
        idle = sum(1 for c in self.controllo if c["state"] == "idle")
        busy = self.n_controlli - idle
        queue_len = len(self.queue_sicurezza)

        availability_frac = idle / self.n_controlli
        utilization_frac = busy / self.n_controlli
        blocking_frac = 1.0 if busy == self.n_controlli else 0.0

        self.samples.append(availability_frac)
        self.util_samples.append(utilization_frac)
        self.block_samples.append(blocking_frac)
        self.queue_samples.append(queue_len)
        self.sample_times.append(self.time)

    # --- Simulation loop ---
    def run(self):
        self._schedule(self._next_arrival(0), "arrival")
        t = 0
        while t <= self.T_max:
            self._schedule(t, "sample", prio=10)
            t += self.sample_interval

        while not self.events.empty():
            self.time, _, etype, data = self.events.get()
            if self.time > self.T_max:
                break

            if etype == "arrival":
                self._handle_arrival()
            elif etype == "security_queue":
                self._handle_security_queue(data)
            elif etype == "end_security":
                self._handle_end_security(data)
            elif etype == "gate_arrival":
                self._handle_gate_arrival(data)
            elif etype == "sample":
                self._sample()

    # --- Final metrics ---
    def metrics(self):
        served_requests = [r for r in self.requests
                           if r["served"] and r["end_airside"]]

        requests_arrived_at_check = [
            r for r in self.requests if r['arrival_security'] is not None
        ]
        total_check_requests = len(requests_arrived_at_check)

        blocked_req_count = sum(1 for r in requests_arrived_at_check
                                if r.get('queued', False))

        blocking_rate_req_avg = (blocked_req_count / total_check_requests
                                 if total_check_requests > 0 else 0.0)

        service_rate_req_avg = 1.0 - blocking_rate_req_avg

        served_requests = [r for r in self.requests
                           if r["served"] and r["end_airside"]]

        W_q = [r["start_service"] - r["arrival_security"]
               for r in served_requests]

        T_system = [r["end_airside"] - r["arrival_security"]
                    for r in served_requests]

        return {
            "Utilization_Time_Avg": np.mean(self.util_samples)
            if self.util_samples else 0,
            "Availability_Time_Avg": np.mean(self.samples)
            if self.samples else 0,
            "Avg_Queue_Length": np.mean(self.queue_samples)
            if self.queue_samples else 0,
            "Waiting_Time_Avg (W_q)": statistics.mean(W_q)
            if W_q else 0,
            "Total_System_Time_Avg (T)": statistics.mean(T_system)
            if T_system else 0,
            "blocking_rate_req_avg": blocking_rate_req_avg,
            "service_rate_req_avg": service_rate_req_avg
        }

    # --- Plot 1: Time-Average Metrics (Security Checkpoints) ---
    def plot_time_average_metrics(self, t_trans=None):
        """Generates a plot of TIME-AVERAGE metrics (security checkpoint status)."""

        if not self.sample_times:
            print("No sampling data available for plotting.")
            return

        plt.figure(figsize=(12, 6))

        plt.step(self.sample_times, self.samples, where="post",
                 label="Availability (Fraction idle)", alpha=0.8, color='green')

        plt.step(self.sample_times, self.util_samples, where="post",
                 label="Utilization (Fraction busy)", alpha=0.8, color='blue')

        plt.step(self.sample_times, self.block_samples, where="post",
                 label="System Blocking (all busy)", alpha=0.8, color='red')

        if t_trans is not None and t_trans < self.T_max:
            plt.axvline(t_trans, color="black", ls="--",
                        label=f"End of Transient (t={t_trans:.0f} min)")

        plt.xlabel("Time (minutes)")
        plt.ylabel("Fraction (Time-Average)")
        plt.title(
            f"Time-Average Metrics (Security Checkpoints)\n"
            f"(Checkpoints={self.n_controlli}, Arrivals/h={self.numero_arrivi})"
        )

        plt.legend()
        plt.grid(True, ls="--", alpha=0.6)
        plt.ylim(-0.05, 1.05)
        plt.xlim(0, self.T_max)
        plt.show()

    # --- Plot 2: Request-Average Metrics (Passenger Blocking) ---
    def plot_cumulative_blocking_metrics(self, t_trans=None):
        """
        Generates a plot of cumulative Passenger Blocking and Service Level
        (Request-Average metrics) for the security checkpoints.
        """

        served_requests = [
            r for r in self.requests if r['arrival_security'] is not None
        ]
        if not served_requests:
            return

        plt.figure(figsize=(12, 6))

        times = []
        blocking_rates = []
        service_rates = []

        total_req = 0
        blocked_req = 0

        sorted_requests = sorted(served_requests,
                                 key=lambda x: x['arrival_security'])

        for r in sorted_requests:
            total_req += 1

            # A passenger is considered "blocked" if they were queued
            if r.get('queued', False):
                blocked_req += 1

            times.append(r['arrival_security'])

            current_block_rate = blocked_req / total_req
            blocking_rates.append(current_block_rate)
            service_rates.append(1 - current_block_rate)

        plt.step(times, blocking_rates, where="post",
                 label="Passenger Blocking Rate", color='r', linewidth=2)
        plt.step(times, service_rates, where="post",
                 label="Passenger Service Level", color='b',
                 linewidth=2, alpha=0.8)

        if t_trans is not None and t_trans < self.T_max:
            plt.axvline(t_trans, color="black", ls="--",
                        label=f"Start of Steady State (t={t_trans:.0f} min)")

        plt.xlabel("Time (minutes)")
        plt.ylabel("Fraction (Request-Average)")
        plt.title(
            f"Request-Average Metrics (Passenger Blocking / Service Level)\n"
            f"(Checkpoints={self.n_controlli}, Arrivals/h={self.numero_arrivi})"
        )

        plt.legend()
        plt.grid(True, ls="--", alpha=0.6)
        plt.ylim(-0.05, 1.05)
        plt.xlim(0, max(times) if times else 1)
        plt.show()

scenarios = [
    {
        "name": "Scenario 1: High Availability (Oversized Checkpoints)",
        "numero_arrivi_hour": 30,   # few arrivals
        "n_controlli": 5,           # many checkpoints
        "service_time_mean": 2.0
    },
    {
        "name": "Scenario 2: High Utilization (Capacity Blocking)",
        "numero_arrivi_hour": 120,  # many arrivals
        "n_controlli": 2,           # few checkpoints
        "service_time_mean": 1.5
    },
    {
        "name": "Scenario 3: Balanced Availability/Utilization",
        "numero_arrivi_hour": 80,   # moderate arrivals
        "n_controlli": 3,           # medium number of checkpoints
        "service_time_mean": 1.5
    }
]

print(f"Starting simulation for {len(scenarios)} targeted scenarios...")
results = []

for sc in scenarios:
    sim = AirportSimulation(
        numero_arrivi_hour=sc["numero_arrivi_hour"],
        n_controlli=sc["n_controlli"],
        service_time_mean=sc["service_time_mean"],
        Tempo_run=8,
        seed=42
    )
    sim.run()

    print(f"\n--- Plots for: {sc['name']} ---")
    # 1. Time-Average Plot (Checkpoint utilization over time)
    sim.plot_time_average_metrics()

    # 2. Request-Average Plot (Passenger blocking statistics)
    sim.plot_cumulative_blocking_metrics()

    # Collect metrics
    m = sim.metrics()

    results.append({
        "Scenario": sc["name"],
        "Passenger Blocking Rate": m["blocking_rate_req_avg"],
        "Passenger Service Level": m["service_rate_req_avg"],
        "Utilization (time_avg)": m["Utilization_Time_Avg"],
        "Availability (time_avg)": m["Availability_Time_Avg"],
        "Avg Queue Length": m["Avg_Queue_Length"],
        "Waiting Time Avg": m["Waiting_Time_Avg (W_q)"],
        "Total System Time Avg": m["Total_System_Time_Avg (T)"],
        "Checkpoints": sc["n_controlli"],
        "Arrivals per hour": sc["numero_arrivi_hour"]
    })

# Convert results to a DataFrame
df_results = pd.DataFrame(results).set_index("Scenario")

print("\n--- Results for the 3 Scenarios ---")
print(df_results.T.to_markdown(floatfmt=".3f"))

numero_arrivi_hour = np.arange(100, 210, 10)  # 8 values
service_time_mean = np.arange(1, 15, 1)
n_controlli = np.arange(2, 11, 1)  # 10 values

scenarios = []
for f in numero_arrivi_hour:
    for l in service_time_mean:
        for t in n_controlli:
            scenarios.append({
                "numero_arrivi_hour": f,
                "service_time_mean": l,
                "n_controlli": t,
                "name": f"arrivals{f}_service{l}_checkpoints{t}"
            })

print(f"Start simulation for {len(scenarios)} scenarios...")
results = []

# Simulations
for sc in tqdm(scenarios):
    sim = AirportSimulation(
        numero_arrivi_hour=sc["numero_arrivi_hour"],
        service_time_mean=sc["service_time_mean"],
        n_controlli=sc["n_controlli"],
        Tempo_run=8,  # WARNING: the init uses 8 hours by default, you override it?
        seed=42
    )
    sim.run()

    m = sim.metrics()

    results.append({
        "name": sc["name"],
        # Adaptation: airport simulation parameters
        "n_controlli": sc["n_controlli"],
        "numero_arrivi_hour": sc["numero_arrivi_hour"],
        "service_time_mean": sc["service_time_mean"],

        # Time-Average Metrics (Checkpoint Efficiency)
        "Availability": m["Availability_Time_Avg"],
        "Utilization": m["Utilization_Time_Avg"],

        # Request-Average Metrics (Passenger Service)
        "Customer_Blocking": m["blocking_rate_req_avg"],
        "Service_Rate": m["service_rate_req_avg"]
    })

# Convert to DataFrame
df_results = pd.DataFrame(results)

# 1. Passenger blocking (request-average) must be <= 15%
# 2. Checkpoint utilization (time-average) must be in [12%, 20%]
# These constraints approximate realistic operating bounds.

filtered_df = df_results[
    (df_results["Customer_Blocking"] <= 0.15) &
    (df_results["Utilization"].between(0.12, 0.20))
]

if filtered_df.empty:
    print("No scenario satisfies the required conditions.")
else:
    # Sort by Utilization descending to find the most efficient scenario
    filtered_df = filtered_df.sort_values(by="Utilization", ascending=False)
    best_scenario = filtered_df.iloc[0]

    print("Best scenario (maximum utilization) that meets all conditions:")
    print(f"    Name: {best_scenario['name']}")
    print(f"    Checkpoints: {best_scenario['n_controlli']}")
    print(f"    Arrivals per hour: {best_scenario['numero_arrivi_hour']}")
    print(f"    Mean Service Time: {best_scenario['service_time_mean']} min")
    print(f"    Checkpoint Utilization (time-avg): {best_scenario['Utilization']:.3f}")
    print(f"    Passenger Blocking (req-avg): {best_scenario['Customer_Blocking']:.3f}")

    # --- OPTIONAL: Run and plot the best scenario ---
    print(f"\nPlotting the best scenario: {best_scenario['name']}...")

    sim_best = AirportSimulation(
        numero_arrivi_hour=int(best_scenario["numero_arrivi_hour"]),
        service_time_mean=int(best_scenario["service_time_mean"]),
        n_controlli=int(best_scenario["n_controlli"]),
        Tempo_run=24,  # corresponds to 24 hours
        seed=42
    )
    sim_best.run()

    # Plot 1: Time-Average Metrics
    sim_best.plot_time_average_metrics(t_trans=None)

    # Plot 2: Request-Average Metrics
    sim_best.plot_cumulative_blocking_metrics(t_trans=None)

    # Show the top 5 valid scenarios
    print("\n--- Top 5 valid scenarios (sorted by max Utilization) ---")
    print(filtered_df.head(5)[[
        "name",
        "n_controlli",
        "numero_arrivi_hour",
        "service_time_mean",
        "Utilization",
        "Availability",
        "Customer_Blocking",
        "Service_Rate"
    ]].to_markdown(floatfmt=".3f", index=False))

def run_sequential_nonstationary_airport(
    numero_arrivi_hour=80,
    n_controlli=3,
    service_time_mean=1.5,
    analysis_duration_hours=8,
    warmup_min=30,
    sample_interval_min=1,
    metric_key="availability",
    initial_n=10,
    precision_P=0.05,
    alpha=0.05,
    max_batches=50,
    window=5,
    step=1
):
    """
    Sequential procedure for NON-STATIONARY airport simulation:
    - Simulates for (warmup_min + analysis_duration)
    - Discards the warmup data
    - Divides the analysis horizon into windows (window, step)
    - Computes mean and confidence interval per window
    """
    print(f"\n--- Sequential (non-stationary) ---")
    print(f"Metric: {metric_key} | Target rel precision: {precision_P*100:.1f}% | CI: {100*(1-alpha):.0f}%")
    print(f"Analysis duration={analysis_duration_hours}h | Warmup={warmup_min}min")
    print(f"Window={window}min step={step}min | Max reps={max_batches}\n")

    analysis_duration_min = int(analysis_duration_hours * 60)
    times = np.arange(0, analysis_duration_min - window + 1, step)
    W = len(times)
    if W == 0:
        raise ValueError("window/step too large for the analysis horizon.")

    per_rep_list = []

    # Function to run one simulation
    def run_one_sim(seed):
        sim = AirportSimulation(
            numero_arrivi_hour=numero_arrivi_hour,
            n_controlli=n_controlli,
            service_time_mean=service_time_mean,
            Tempo_run=(analysis_duration_hours + warmup_min/60),
            seed=seed
        )
        sim.run()

        # Select the metric and remove warmup
        if metric_key == "availability":
            metric_series = sim.samples
        elif metric_key == "utilization":
            metric_series = sim.util_samples
        elif metric_key == "blocking":
            metric_series = sim.block_samples
        elif metric_key == "queue":
            metric_series = sim.queue_samples
        else:
            raise ValueError("Unknown metric_key")

        df = pd.DataFrame({"time": sim.sample_times, "metric": metric_series})
        df = df[df["time"] >= warmup_min].copy()
        df["time"] = df["time"] - warmup_min

        # Average per window
        reps_vals = []
        for t0 in times:
            sel = df[(df["time"] >= t0) & (df["time"] < t0 + window)]["metric"].values
            if len(sel) > 0:
                reps_vals.append(np.mean(sel))
            else:
                reps_vals.append(np.nan)
        return np.array(reps_vals)

    # Initial replications
    for i in tqdm(range(initial_n), desc="Initial replications"):
        per_rep_list.append(run_one_sim(seed=i))

    per_rep_matrix = np.array(per_rep_list)

    # Compute mean/CI/relative error
    def compute_stats(matrix):
        n = matrix.shape[0]
        if n < 2:
            means = np.nanmean(matrix, axis=0) if n == 1 else np.full(W, np.nan)
            return means, np.full(W, np.nan), np.full(W, np.nan), np.full(W, float('inf'))

        means = np.nanmean(matrix, axis=0)
        stds = np.nanstd(matrix, axis=0, ddof=1)
        tval = st.t.ppf(1 - alpha/2, df=n-1)
        half_width = tval * stds / math.sqrt(n)
        ci_low = means - half_width
        ci_high = means + half_width
        rel_err = (2 * half_width) / (np.abs(means) + 1e-9)
        rel_err[np.isnan(means)] = float('inf')
        return means, ci_low, ci_high, rel_err

    means, ci_low, ci_high, rel_err = compute_stats(per_rep_matrix)
    max_rel_err = np.nanmax(rel_err)
    # Controllo iniziale: se max_rel_err troppo alto, salta la metrica
    if max_rel_err > 1:
       print(f"\nSkipping metric '{metric_key}': initial max relative error too high ({max_rel_err:.4f})")
       return None  # oppure {}, oppure np.nan per indicare metrica non valida
    print(f"After {per_rep_matrix.shape[0]} reps: max relative error over windows = {max_rel_err:.4f}")

    # Step 2: replicate until precision satisfied
    pbar = tqdm(total=max_batches, initial=per_rep_matrix.shape[0], desc="Replicating")
    while (per_rep_matrix.shape[0] < max_batches) and (not np.isfinite(max_rel_err) or max_rel_err > precision_P):
        next_seed = per_rep_matrix.shape[0]
        per_rep_list.append(run_one_sim(seed=next_seed))
        per_rep_matrix = np.array(per_rep_list)
        means, ci_low, ci_high, rel_err = compute_stats(per_rep_matrix)
        max_rel_err = np.nanmax(rel_err)
        n_reps = per_rep_matrix.shape[0]
        pbar.update(1)
        pbar.set_postfix({"max_rel_err": f"{max_rel_err:.4f}"})
    pbar.close()

    if max_rel_err <= precision_P :
        print(f"\n Precision reached: max relative error = {max_rel_err:.4f} with {n_reps} reps.")
    else:
        print(f"\n Precision NOT reached after {n_reps} reps; max_rel_error = {max_rel_err:.4f}")

    return {
        "times": times,
        "means": means,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "rel_err_per_window": rel_err,
        "n_reps": n_reps,
        "per_rep_matrix": per_rep_matrix
    }

metrics_keys = {
    "availability": "Availability (idle fraction)",
    "utilization": "Utilization (busy fraction)",
    "blocking": "Blocking Fraction (all busy)",
    "queue": "Queue Length"
}
for key, label in metrics_keys.items():
    out = run_sequential_nonstationary_airport(
        numero_arrivi_hour=120,
        n_controlli=9,
        service_time_mean=1,
        analysis_duration_hours=24*7,
        warmup_min=1440,
        initial_n=10,
        precision_P=0.05,
        alpha=0.05,
        window=60,
        step=30,
        max_batches=400,
        metric_key=key
    )

    if out is not None:
        times_min = out["times"]
        means = out["means"]
        ci_low = out["ci_low"]
        ci_high = out["ci_high"]
        rel_err = out["rel_err_per_window"]

        times_days = times_min / (60.0 * 24.0)

        # --- Plot Media + CI ---
        plt.figure(figsize=(14, 5))
        plt.plot(times_days, means, label=f"Mean {label}", color="blue")
        plt.fill_between(times_days, ci_low, ci_high, alpha=0.3, color="blue",
                         label=f"{100*(1-0.05):.0f}% CI")

        plt.xlabel("Time (days) [After Warm-up]")
        plt.ylabel(label)
        plt.title(f"{label} - Non-stationary Sequential Estimate (n_reps={out['n_reps']})")
        plt.legend()
        plt.grid(True, ls="--", alpha=0.6)
        if len(times_days) > 0:
            plt.xlim(times_days[0], times_days[-1])
        plt.show()

        # --- Plot Relative Error ---
        plt.figure(figsize=(14, 3))
        plt.plot(times_days, rel_err, 'r.-', label="Relative Error per Window")
        plt.axhline(0.05, color='k', ls='--', label="Target Precision (0.05)")

        plt.xlabel("Time (days) [After Warm-up]")
        plt.ylabel("Relative Error")
        plt.title(f"Relative Error per Window - {label}")
        plt.legend()
        plt.grid(True, ls="--", alpha=0.6)
        if len(times_days) > 0:
            plt.xlim(times_days[0], times_days[-1])
        plt.show()
    else:
        print(f"Metric '{key}' skipped due to high initial relative error.")