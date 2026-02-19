import numpy as np
import matplotlib.pyplot as plt
from queue import PriorityQueue
from dataclasses import dataclass, field
import random
import statistics
import math, scipy.stats as st
from tqdm.notebook import tqdm
import pandas as pd

# Commented out IPython magic to ensure Python compatibility.
# %matplotlib inline

"""### Transient phase"""

def batch_means_detector(arr, times, batch_size=2, tol=0.001, stability_steps=2):
    """
    Universal function to detect the end of the transient phase (t_trans)
    using the Batch Means method on a time series (arr) and its corresponding times (times).

    Args:
        arr (np.array): Array of state measurements (e.g., Availability, System Length).
        times (np.array): Array of times corresponding to the measurements.
        batch_size (int): Size of each batch of samples.
        tol (float): Relative tolerance for the difference between batch means.
        stability_steps (int): Number of consecutive stable differences required.

    Returns:
        float: The time (t_trans) when the transient phase is considered to have ended.
    """
    n = len(arr)

    # 1. Handle empty data
    if n == 0:
        return 0

    L_0 = arr[0]

    # 2. Check for immediate stability
    if np.allclose(arr, L_0, rtol=tol, atol=tol):
        return 0

    # 3. Handle insufficient data
    if n < batch_size * (stability_steps + 1):
        return times[-1]

    # 4. Compute batch means
    num_batches = n // batch_size
    batch_means = np.mean(arr[:num_batches * batch_size].reshape(num_batches, batch_size), axis=1)

    if len(batch_means) < stability_steps + 1:
        return times[-1]

    # 5. Compute relative differences between consecutive batch means
    diffs = np.abs(np.diff(batch_means)) / (batch_means[:-1] + 1e-8)

    if len(diffs) < stability_steps:
        return times[-1]

    # 6. Find the first stable index
    for i in range(len(diffs) - stability_steps + 1):
        if np.all(diffs[i:i+stability_steps] < tol):
            # The transient phase ends at the start of the batch where stability begins
            idx_in_times = i * batch_size
            return times[min(idx_in_times, len(times) - 1)]

    # 7. If no stable point is found
    return times[-1]

"""### M/M/1 with capacity = 1000"""

class MM1FiniteQueue:
    def __init__(self, lmbd, mu, N, initial=1000, T_max=14 * 24 * 60, seed=42):
        self.lmbd = lmbd  # "Offered" arrival rate
        self.mu = mu
        self.N = N
        self.initial = initial
        self.T_max = T_max
        self.seed = seed  # For reproducibility

        self.times = []
        self.states = []
        self.t_transient = None

        # For metrics
        self.arrival_times = []      # Arrivals of *accepted* customers
        self.departure_times = []    # Departures of customers
        self.blocked_arrival_times = [] # Arrivals that were blocked

        # Accumulators for time-weighted averages
        self.L_sum = 0
        self.last_event_time = 0

        # Raw data for plotting
        self.plot_times = []
        self.plot_system_lengths = []

        # NEW: For cumulative rate plots
        self.rate_plot_times = []
        self.blocking_rates = []
        self.service_levels = []


    def simulate(self):
        """Event-driven simulation using PriorityQueue"""
        np.random.seed(self.seed)  # Set the seed to ensure reproducible results

        t = 0
        n = self.initial

        # Data for transient analysis (states and events only)
        self.times = [t]
        self.states = [n]

        # Data for plotting (records every state change)
        self.plot_times = [t]
        self.plot_system_lengths = [n]

        # Reset accumulators
        self.L_sum = 0
        self.last_event_time = 0

        # Counters for rate plot
        total_offered_arrivals = 0
        total_accepted_arrivals = 0
        total_blocked_arrivals = 0

        events = PriorityQueue()
        customer_arrival_times = []

        # Insert initial customers
        for _ in range(self.initial):
            customer_arrival_times.append(0)
            self.arrival_times.append(0)

        # Schedule first arrival
        events.put((np.random.exponential(1/self.lmbd), 'arrival'))
        # Schedule first departure if the system is not empty
        if n > 0:
            events.put((np.random.exponential(1/self.mu), 'departure'))

        while not events.empty():
            t_event, event_type = events.get()

            if t_event > self.T_max:
                break

            # Calculate time-weighted metrics
            time_in_state = t_event - self.last_event_time
            if time_in_state > 0:
                self.L_sum += n * time_in_state

            t = t_event
            self.last_event_time = t

            if event_type == 'arrival':
                total_offered_arrivals += 1 # Track every *attempted* arrival

                events.put((t + np.random.exponential(1/self.lmbd), 'arrival'))
                if n < self.N:
                    total_accepted_arrivals += 1 # Track accepted
                    n += 1
                    customer_arrival_times.append(t)
                    self.arrival_times.append(t)
                    if n == 1:
                        events.put((t + np.random.exponential(1/self.mu), 'departure'))
                else:
                    total_blocked_arrivals += 1 # Track blocked
                    self.blocked_arrival_times.append(t)

                # NEW: Store rates at the time of this arrival
                if total_offered_arrivals > 0:
                    self.rate_plot_times.append(t)
                    self.blocking_rates.append(total_blocked_arrivals / total_offered_arrivals)
                    self.service_levels.append(total_accepted_arrivals / total_offered_arrivals)

            else:  # event_type == 'departure'
                if n > 0:
                    n -= 1
                    arrival_time = customer_arrival_times.pop(0)
                    self.departure_times.append(t)
                if n > 0:
                    events.put((t + np.random.exponential(1/self.mu), 'departure'))

            self.times.append(t)
            self.states.append(n)
            self.plot_times.append(t)
            self.plot_system_lengths.append(n)

        # Convert to numpy arrays for convenience
        self.times = np.array(self.times)
        self.states = np.array(self.states)
        self.plot_times = np.array(self.plot_times)
        self.plot_system_lengths = np.array(self.plot_system_lengths)

        # Also convert new/updated metric lists
        self.arrival_times = np.array(self.arrival_times)
        self.departure_times = np.array(self.departure_times)
        self.blocked_arrival_times = np.array(self.blocked_arrival_times)
        self.rate_plot_times = np.array(self.rate_plot_times)
        self.blocking_rates = np.array(self.blocking_rates)
        self.service_levels = np.array(self.service_levels)

    def detect_transient(self, batch_size=50, tol=0.01, stability_steps=3):

        # Call the function transient
        t_transient = batch_means_detector(
            arr=self.states,  # np.array
            times=self.times, # np.array
            batch_size=batch_size,
            tol=tol,
            stability_steps=stability_steps
        )
        self.t_transient = t_transient
        return t_transient

    def compute_performance_metrics(self, t_trans=0):
        """Calculates steady-state performance metrics (L, W, rho) discarding data before t_trans."""
        if t_trans >= self.T_max or t_trans >= self.last_event_time:
            print(f"Warning: t_transient ({t_trans}) is beyond the end of the simulation.")
            return {"L": 0, "W": 0, "rho": 0, "lambda_eff": 0, "mu": self.mu}

        idx_start = np.searchsorted(self.plot_times, t_trans, side='left')

        if idx_start >= len(self.plot_times) - 1:
            return {"L": 0, "W": 0, "rho": 0, "lambda_eff": 0, "mu": self.mu}

        L_sum_stationary = 0
        T_end_stationary = self.last_event_time
        T_stationary = T_end_stationary - t_trans

        t_prev = t_trans
        n_prev = self.plot_system_lengths[idx_start - 1] if idx_start > 0 else self.initial
        t_first_event = self.plot_times[idx_start]
        time_in_state = t_first_event - t_prev
        L_sum_stationary += n_prev * time_in_state

        for i in range(idx_start, len(self.plot_times)):
            t_event = self.plot_times[i]
            if i > idx_start:
                t_prev = self.plot_times[i-1]
                n_prev = self.plot_system_lengths[i-1]
                time_in_state = t_event - t_prev
                L_sum_stationary += n_prev * time_in_state

        t_prev = self.plot_times[-1]
        n_prev = self.plot_system_lengths[-1]
        time_in_state = T_end_stationary - t_prev
        L_sum_stationary += n_prev * time_in_state

        L = L_sum_stationary / T_stationary if T_stationary > 0 else 0
        departures_stationary = [d for d in self.departure_times if d >= t_trans]
        num_customers_served = len(departures_stationary)
        lambda_eff = num_customers_served / T_stationary if T_stationary > 0 else 0
        W = L / lambda_eff if lambda_eff > 0 else 0
        rho = lambda_eff / self.mu

        return {"L": L, "W": W, "rho": rho, "lambda_eff": lambda_eff, "mu": self.mu}


    def plot(self):
        # Convert time to days (assuming T_max is in minutes)
        plot_times_in_days = self.plot_times / 1440.0
        plt.figure(figsize=(10, 4))

        # ---Number of clients on the system ---
        plt.step(plot_times_in_days, self.plot_system_lengths, where='post',
                label="Number in system", color='blue')

        # --- Cumulative mean ---
        cumulative_sum = np.cumsum(self.plot_system_lengths)
        cumulative_mean = cumulative_sum / np.arange(1, len(self.plot_system_lengths) + 1)
        plt.plot(plot_times_in_days, cumulative_mean,
                label="Cumulative mean of system length", color='orange', linewidth=2)

        # --- Transient line ---
        if self.t_transient is not None:
            t_transient_days = self.t_transient / 1440.0
            plt.axvline(t_transient_days, color='r', linestyle='--', label='End of Transient')

        # --- Labels & style ---
        plt.xlabel("Time (days)")
        plt.ylabel("Number of Customers")
        plt.title(f"M/M/1 Finite Queue (N={self.N}) - System Length and Cumulative Mean")
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.show()

cases = [
    {"lambda": 0.8, "initial": 1000, "label": "Case 1: λ=0.8μ, full"},
    {"lambda": 1.2, "initial": 0, "label": "Case 2: λ=1.2μ, empty"},
    {"lambda": 1.0, "initial": 0, "label": "Case 3: λ=μ, empty"}
]

mu = 1.0
N = 1000  # Max system capacity
T_MAX_MINUTES = 14 * 24 * 60  # Simulation time (43200 min)

for case in cases:
    queue = MM1FiniteQueue(case["lambda"], mu, N, case["initial"], T_max=T_MAX_MINUTES)

    print(f"Running {case['label']}...")
    queue.simulate()

    # Detect transient phase
    t_transient = queue.detect_transient(batch_size=2, tol=0.001, stability_steps=7)

    # Calculate metrics AFTER the transient phase
    metrics = queue.compute_performance_metrics(t_trans=t_transient)

    print(f"{case['label']}:")
    print(f"  Transient ends at t ≈ {t_transient:.2f} minutes")
    print(f"  --- Stationary Metrics (t > {t_transient:.0f}) ---")
    print(f"  λ_offered = {queue.lmbd}, μ = {metrics['mu']}, λ_eff = {metrics['lambda_eff']:.3f}, ρ_eff = {metrics['rho']:.3f}")
    print(f"  L  = {metrics['L']:.3f}")
    print(f"  W  = {metrics['W']:.3f}\n")

    # Call all plot methods
    queue.plot()

"""### Car-Sharing System in Stationary Conditions"""

class CarSharingSimulator:
    def __init__(self, fleet_size=50, area_size=(10,10), lambda_per_hour=30,
                 trip_time_mean_min=20, trip_time_sigma_min=8,
                 reservation_radius=1.5, T_max_hours=8, sample_interval_min=1, seed=42):

        # Main parameters
        self.fleet_size = fleet_size
        self.area_size = area_size
        self.lmbd = lambda_per_hour / 60   # Arrival rate in requests/minute
        self.trip_mean = trip_time_mean_min
        self.trip_sigma = trip_time_sigma_min
        self.radius = reservation_radius #  We will use this now
        self.T_max = T_max_hours * 60      # Simulation time in minutes
        self.sample_interval = sample_interval_min
        random.seed(seed)
        np.random.seed(seed)

        # State
        self.vehicles = [{"state": "idle", "loc": (random.random()*area_size[0], random.random()*area_size[1]), "use_time": 0, "last": 0}
                         for _ in range(fleet_size)]
        self.events = PriorityQueue()
        self.time = 0
        self.requests = []

        # Lists for TIME-AVERAGE metrics
        self.samples, self.sample_times = [], [] # For 'idle' (Availability)
        self.util_samples = []                   # For 'busy' (Utilization)
        self.block_samples = []                  # For 'all busy' (Fleet Blocking)

    def _next_arrival(self, t):
        return t + np.random.exponential(1/self.lmbd)

    def _trip_duration(self):
        m, s = self.trip_mean, self.trip_sigma
        var = s**2
        phi = math.sqrt(var/m**2 + 1)
        mu_ln = math.log(m/phi)
        sigma_ln = math.sqrt(math.log(phi**2))
        return np.random.lognormal(mu_ln, sigma_ln)

    def _dist(self, a, b):
        return math.hypot(a[0]-b[0], a[1]-b[1])

    def _nearest_vehicle(self, origin):
        best, dmin = None, float('inf')
        for v in self.vehicles:
            if v["state"] == "idle":
                d = self._dist(v["loc"], origin)
                # The radius IS important now
                if d <= self.radius and d < dmin:
                    best, dmin = v, d
        return best

    def _schedule(self, time, etype, data=None, prio=0):
        self.events.put((time, prio, etype, data))

    def run(self):
        self._schedule(self._next_arrival(0), "arrival")
        t = 0
        while t <= self.T_max:
            self._schedule(t, "sample", prio=1)
            t += self.sample_interval

        while not self.events.empty():
            self.time, _, etype, data = self.events.get()
            if self.time > self.T_max:
                break
            if etype == "arrival":
                self._handle_arrival()
            elif etype == "end":
                self._handle_end(data)
            elif etype == "sample":
                self._sample()

    def _handle_arrival(self):
        origin = (random.random()*self.area_size[0], random.random()*self.area_size[1])
        dest = (random.random()*self.area_size[0], random.random()*self.area_size[1])
        v = self._nearest_vehicle(origin)

        req_data = {"served": False, "time": self.time}
        self.requests.append(req_data)

        if v is not None:
            v["state"] = "busy"
            v["last"] = self.time
            dur = self._trip_duration()
            event_data = {"v": v, "dest": dest}
            self._schedule(self.time + dur, "end", event_data)
            req_data["served"] = True
            req_data["trip"] = dur

        self._schedule(self._next_arrival(self.time), "arrival")

    def _handle_end(self, data):
        v = data["v"]
        dest = data["dest"]
        dur = self.time - v["last"]
        v["use_time"] += dur
        v["state"] = "idle"
        v["loc"] = dest

    def _sample(self):
        idle = sum(1 for v in self.vehicles if v["state"] == "idle")
        busy = self.fleet_size - idle
        self.samples.append(idle / self.fleet_size)
        self.util_samples.append(busy / self.fleet_size)
        self.block_samples.append(1.0 if idle == 0 else 0.0)
        self.sample_times.append(self.time)

    def detect_transient(self, batch_size=50, tol=0.01, stability_steps=3):

        # Call the function transient
        t_transient = batch_means_detector(
            arr=np.array(self.samples),
            times=np.array(self.sample_times),
            batch_size=batch_size,
            tol=tol,
            stability_steps=stability_steps
        )
        return t_transient
    def metrics(self, t_trans=0):
        # --- 1. TIME-AVERAGE CALCULATION (Fleet Efficiency) ---
        if not self.sample_times:
            return {"availability_time_avg": np.nan, "utilization_time_avg": np.nan,
                    "blocking_time_avg": np.nan, "service_rate_req_avg": np.nan,
                    "blocking_rate_req_avg": np.nan, "W_mean": 0}

        idx_start = np.searchsorted(self.sample_times, t_trans, side='left')

        if idx_start >= len(self.sample_times):
            return {"availability_time_avg": np.nan, "utilization_time_avg": np.nan,
                    "blocking_time_avg": np.nan, "service_rate_req_avg": np.nan,
                    "blocking_rate_req_avg": np.nan, "W_mean": 0}

        # Calculate the averages AFTER the transient phase
        stationary_samples_avail = self.samples[idx_start:]
        stationary_samples_util = self.util_samples[idx_start:]
        stationary_samples_block = self.block_samples[idx_start:]

        mean_avail_time = np.mean(stationary_samples_avail) if len(stationary_samples_avail) > 0 else 0
        mean_util_time = np.mean(stationary_samples_util) if len(stationary_samples_util) > 0 else 0
        mean_block_time = np.mean(stationary_samples_block) if len(stationary_samples_block) > 0 else 0


        # --- 2. REQUEST-AVERAGE CALCULATION (Service Level) ---
        stationary_requests = [r for r in self.requests if r.get("time", -1) >= t_trans]
        tot_req = len(stationary_requests)
        served_req = sum(1 for r in stationary_requests if r["served"])
        blocked_req = tot_req - served_req
        service_rate_req = served_req / tot_req if tot_req > 0 else 0
        blocking_rate_req = blocked_req / tot_req if tot_req > 0 else 0

        trips = [r["trip"] for r in stationary_requests if r.get("trip")]
        W = statistics.mean(trips) if trips else 0

        # --- 3. RETURN EVERYTHING ---
        return {
            "availability_time_avg": mean_avail_time,
            "utilization_time_avg": mean_util_time,
            "blocking_time_avg": mean_block_time,
            "service_rate_req_avg": service_rate_req,
            "blocking_rate_req_avg": blocking_rate_req,
            "W_mean": W
        }

    def plot(self, t_trans=None):
        """Generates a plot of the TIME-AVERAGE metrics (Fleet Status)."""
        plt.figure(figsize=(12, 6))
        plt.step(self.sample_times, self.samples, where="post", label="Availability (Fraction 'idle')", alpha=0.8)
        plt.step(self.sample_times, self.util_samples, where="post", label="Utilization (Fraction 'busy')", alpha=0.8)
        plt.step(self.sample_times, self.block_samples, where="post", label="Fleet Blocking (Fraction 'all busy')", alpha=0.7, color='red')
        if t_trans is not None and t_trans < self.T_max:
            plt.axvline(t_trans, color="black", ls="--", label=f"End of Transient (t={t_trans:.0f} min)")
        plt.xlabel("Time (minutes)")
        plt.ylabel("Fraction (Time-Average)")
        plt.title(f"Time-Average Metrics (Fleet Status)\n(Fleet={self.fleet_size}, Lambda={self.lmbd*60:.0f}/h, Radius={self.radius})")
        plt.legend()
        plt.grid(True, ls="--", alpha=0.6)
        plt.ylim(-0.05, 1.05)
        plt.xlim(0, self.T_max)
        plt.show()

    def plot_cumulative_blocking(self, t_trans=None):
        """
        Generates a plot of the cumulative 'Customer Blocking'
        and 'Service Level' (Request-Average).
        """
        if not self.requests: return
        plt.figure(figsize=(12, 6))

        times = []
        blocking_rates = [] # Blocking rate
        service_rates = []  # Service level (1 - blocking)

        total_req = 0
        blocked_req = 0

        sorted_requests = sorted(self.requests, key=lambda x: x['time'])

        for r in sorted_requests:
            total_req += 1
            if not r['served']:
                blocked_req += 1

            times.append(r['time'])

            # Calculate both metrics
            current_block_rate = blocked_req / total_req
            blocking_rates.append(current_block_rate)
            service_rates.append(1.0 - current_block_rate)

        # Plot both curves
        plt.step(times, blocking_rates, where="post", label="Customer Blocking Rate (Cumulative)", color='purple')
        plt.step(times, service_rates, where="post", label="Customer Service Level (Cumulative)", color='red', alpha=0.8)

        if t_trans is not None and t_trans < self.T_max:
            plt.axvline(t_trans, color="black", ls="--", label=f"Start of Steady State (t={t_trans:.0f} min)")

        plt.xlabel("Time (minutes)")
        plt.ylabel("Fraction (Request-Average)")

        # Updated title
        plt.title(f"Request-Average Metrics (Customer Blocking and Service)\n(Fleet={self.fleet_size}, Lambda={self.lmbd*60:.0f}/h, Radius={self.radius})")

        plt.legend()
        plt.grid(True, ls="--", alpha=0.6)
        plt.ylim(-0.05, 1.05)
        plt.xlim(0, self.T_max)
        plt.show()

scenarios = [
    {
        "name": "Case 1: High Availability (Oversized)",
        "fleet_size": 100,
        "lambda_per_hour": 20,
        "trip_time_mean_min": 15,
        "reservation_radius": 1.5
    },
    {
        "name": "Case 2: High Utilization (Capacity Blocking)",
        "fleet_size": 30,
        "lambda_per_hour": 100,
        "trip_time_mean_min": 30,
        "reservation_radius": 5.0
    },
    {
        "name": "Case 3: High Blocking (Location Blocking)",
        "fleet_size": 80,
        "lambda_per_hour": 80,
        "trip_time_mean_min": 20,
        "reservation_radius": 0.02 # VERY SMALL radius
    }
]

print(f"Starting simulation for {len(scenarios)} targeted scenarios...")
results = []

for sc in tqdm(scenarios):
    sim = CarSharingSimulator(
        fleet_size=sc["fleet_size"],
        lambda_per_hour=sc["lambda_per_hour"],
        trip_time_mean_min=sc["trip_time_mean_min"],
        reservation_radius=sc["reservation_radius"],
        T_max_hours=12,
        sample_interval_min=1,
        seed=42
    )
    sim.run()

    t_trans = sim.detect_transient(batch_size=2, tol=0.001, stability_steps=2)

    print(f"\n--- Plots for: {sc['name']} ---")

    # 1. Time-Average Plot (Fleet Status)
    sim.plot()

    # 2. Request-Average Plot (Customer Blocking)
    sim.plot_cumulative_blocking()


    m = sim.metrics(t_trans=t_trans)

    results.append({
        "Scenario": sc["name"],
        # Request-Average (Service Level)
        "Customer Blocking (req_avg)": m["blocking_rate_req_avg"],
        "Customer Service (req_avg)": m["service_rate_req_avg"],
        # Time-Average (Fleet Efficiency)
        "Utilization (time_avg)": m["utilization_time_avg"],
        "Availability (time_avg)": m["availability_time_avg"],
        "Fleet Blocking (time_avg)": m["blocking_time_avg"],
        # Parameters
        "fleet": sc["fleet_size"],
        "lambda": sc["lambda_per_hour"],
        "radius": sc["reservation_radius"]
    })

# Convert to DataFrame
df_results = pd.DataFrame(results).set_index("Scenario")

# Show results
print("\n--- Results for the 3 Scenarios ---")
# We use .T to transpose the table for better readability
print(df_results.T.to_markdown(floatfmt=".3f"))

scenarios = [
    {
        "name": "Case 1: High Availability (Oversized)",
        "fleet_size": 100,
        "lambda_per_hour": 20,
        "trip_time_mean_min": 15,
        "reservation_radius": 1.5
    },
    {
        "name": "Case 2: High Utilization (Capacity Blocking)",
        "fleet_size": 30,
        "lambda_per_hour": 100,
        "trip_time_mean_min": 30,
        "reservation_radius": 5.0
    },
    {
        "name": "Case 3: High Blocking (Location Blocking)",
        "fleet_size": 80,
        "lambda_per_hour": 80,
        "trip_time_mean_min": 20,
        "reservation_radius": 0.02 # VERY SMALL radius
    }
]

print(f"Starting simulation for {len(scenarios)} targeted scenarios...")
results = []

for sc in tqdm(scenarios):
    sim = CarSharingSimulator(
        fleet_size=sc["fleet_size"],
        lambda_per_hour=sc["lambda_per_hour"],
        trip_time_mean_min=sc["trip_time_mean_min"],
        reservation_radius=sc["reservation_radius"],
        T_max_hours=12,
        sample_interval_min=1,
        seed=42
    )
    sim.run()

    t_trans = sim.detect_transient(batch_size=2, tol=0.001, stability_steps=2)

    print(f"\n--- Plots for: {sc['name']} ---")

    # 1. Time-Average Plot (Fleet Status)
    sim.plot(t_trans=t_trans)

    # 2. Request-Average Plot (Customer Blocking)
    sim.plot_cumulative_blocking(t_trans=t_trans)


    m = sim.metrics(t_trans=t_trans)

    results.append({
        "Scenario": sc["name"],
        # Request-Average (Service Level)
        "Customer Blocking (req_avg)": m["blocking_rate_req_avg"],
        "Customer Service (req_avg)": m["service_rate_req_avg"],
        # Time-Average (Fleet Efficiency)
        "Utilization (time_avg)": m["utilization_time_avg"],
        "Availability (time_avg)": m["availability_time_avg"],
        "Fleet Blocking (time_avg)": m["blocking_time_avg"],
        # Parameters
        "fleet": sc["fleet_size"],
        "lambda": sc["lambda_per_hour"],
        "radius": sc["reservation_radius"]
    })

# Convert to DataFrame
df_results = pd.DataFrame(results).set_index("Scenario")

# Show results
print("\n--- Results for the 3 Scenarios ---")
# We use .T to transpose the table for better readability
print(df_results.T.to_markdown(floatfmt=".3f"))

fleet_sizes = np.arange(30, 101, 10) 
lambdas = np.arange(10, 101, 10)     
trip_times = np.arange(10, 101, 10)  

scenarios = []
for f in fleet_sizes:
    for l in lambdas:
        for t in trip_times:
            scenarios.append({
                "fleet_size": f,
                "lambda_per_hour": l,
                "trip_time_mean_min": t,
                "name": f"Fleet{f}_Lambda{l}_Trip{t}"
            })

print(f"Start simulation for {len(scenarios)} scenes...")
results = []
# Simulations
for sc in tqdm(scenarios):
    sim = CarSharingSimulator(
        fleet_size=sc["fleet_size"],
        lambda_per_hour=sc["lambda_per_hour"],
        trip_time_mean_min=sc["trip_time_mean_min"],
        T_max_hours=8,
        sample_interval_min=1,
        seed=42
    )
    sim.run()

    t_trans = sim.detect_transient()
    m = sim.metrics()

    results.append({
        "name": sc["name"],
        "fleet_size": sc["fleet_size"],
        "lambda_per_hour": sc["lambda_per_hour"],
        "trip_time_mean_min": sc["trip_time_mean_min"],
        # Time-Average Metrics (Fleet Efficiency)
        "Availability": m["availability_time_avg"],
        "Utilization": m["utilization_time_avg"],
        "Fleet_Blocking": m["blocking_time_avg"],
        # Request-Average Metrics (Customer Service)
        "Customer_Blocking": m["blocking_rate_req_avg"], # <-- THIS IS THE ONE TO USE
        "Service_Rate": m["service_rate_req_avg"]
    })

# Convert to DataFrame
df_results = pd.DataFrame(results)

# 1. Customer Blocking (request-average) <= 15%
# 2. 12% <= Fleet Utilization (time-average) <= 20%
# To simulate a possible real case of utilization of the carsharing service  with real bound value of the parameters
filtered_df = df_results[
    (df_results["Customer_Blocking"] <= 0.15) &
    (df_results["Utilization"].between(0.12,0.20))
]


if filtered_df.empty:
    print("No scenario satisfies the required conditions.")
else:
    # Sort by Utilization descending (to find the most efficient one)
    filtered_df = filtered_df.sort_values(by="Utilization", ascending=False)
    best_scenario = filtered_df.iloc[0]

    print("Best scenario (for Max Utilization) that meets the conditions:")
    print(f"   Name: {best_scenario['name']}")
    print(f"   Fleet Utilization (time-avg): {best_scenario['Utilization']:.3f}")
    print(f"   Customer Blocking (req-avg): {best_scenario['Customer_Blocking']:.3f}")

    # Simulate and plot the best one
    print(f"Plotting the best scenario: {best_scenario['name']}...")
    sim_best = CarSharingSimulator(
        fleet_size=int(best_scenario["fleet_size"]),
        lambda_per_hour=int(best_scenario["lambda_per_hour"]),
        trip_time_mean_min=int(best_scenario["trip_time_mean_min"]),
        T_max_hours=12,
        sample_interval_min=1,
        seed=42
    )
    sim_best.run()
    t_trans_best = sim_best.detect_transient()

    # Plot 1: Time-Average Metrics (Fleet)
    sim_best.plot(t_trans=t_trans_best)

    # Plot 2: Request-Average Metrics (Customer)
    sim_best.plot_cumulative_blocking(t_trans=t_trans_best)


    # Show the top 5 valid scenarios
    print("\n--- Top 5 valid scenarios (sorted by Max Utilization) ---")
    print(filtered_df.head(5)[[
        "name",
        "Utilization",
        "Availability",
        "Customer_Blocking",
        "Service_Rate"
    ]].to_markdown(floatfmt=".3f"))

idx_max_util = filtered_df["Customer_Blocking"].idxmax()
row_max_util = filtered_df.loc[idx_max_util]
print(row_max_util)

scenarios = [
    {
        "name": "Optimal Case",
        "fleet_size": 60,
        "lambda_per_hour": 30,
        "trip_time_mean_min": 20,
        "reservation_radius": 1.5
    }]

results = []

for sc in tqdm(scenarios):
    sim = CarSharingSimulator(
        fleet_size=sc["fleet_size"],
        lambda_per_hour=sc["lambda_per_hour"],
        trip_time_mean_min=sc["trip_time_mean_min"],
        reservation_radius=sc["reservation_radius"],
        T_max_hours=12,
        sample_interval_min=1,
        seed=42
    )
    sim.run()

    t_trans = sim.detect_transient(batch_size=2, tol=0.001, stability_steps=2)

    print(f"\n--- Plots for: {sc['name']} ---")

    # 1. Time-Average Plot (Fleet Status)
    sim.plot(t_trans=t_trans)

    # 2. Request-Average Plot (Customer Blocking)
    sim.plot_cumulative_blocking(t_trans=t_trans)


    m = sim.metrics(t_trans=t_trans)

    results.append({
        "Scenario": sc["name"],
        # Request-Average (Service Level)
        "Customer Blocking (req_avg)": m["blocking_rate_req_avg"],
        "Customer Service (req_avg)": m["service_rate_req_avg"],
        # Time-Average (Fleet Efficiency)
        "Utilization (time_avg)": m["utilization_time_avg"],
        "Availability (time_avg)": m["availability_time_avg"],
        "Fleet Blocking (time_avg)": m["blocking_time_avg"],
        # Parameters
        "fleet": sc["fleet_size"],
        "lambda": sc["lambda_per_hour"],
        "radius": sc["reservation_radius"]
    })

# Convert to DataFrame
df_results = pd.DataFrame(results).set_index("Scenario")

# Show results
print("\n--- Results for the 1 Scenarios ---")
# We use .T to transpose the table for better readability
print(df_results.T.to_markdown(floatfmt=".3f"))

"""### Car-Sharing System in Non-Stationary Condition"""

class CarSharingSimulator_non_stationary:
    def __init__(self, fleet_size=50, area_size=(10,10), lambda_per_hour=30,
                 trip_time_mean_min=20, trip_time_sigma_min=8,
                 reservation_radius=1.5, T_max_hours=8, sample_interval_min=1,
                 seed=42, amplitude_lambda=10, period_min=1440):
        # Main parameters
        self.fleet_size = fleet_size
        self.area_size = area_size
        self.lmbd = lambda_per_hour / 60           # base lambda / min
        self.trip_mean = trip_time_mean_min
        self.trip_sigma = trip_time_sigma_min
        self.radius = reservation_radius
        self.T_max = T_max_hours * 60
        self.sample_interval = sample_interval_min
        random.seed(seed); np.random.seed(seed)

        # Non-stationarity
        self.amplitude_lambda = amplitude_lambda   # oscillation of the arrival rate
        self.period_min = period_min               # period of the sinusoid

        # State
        self.vehicles = [{"state": "idle", "loc": (random.random()*area_size[0], random.random()*area_size[1]),
                          "use_time": 0, "last": 0} for _ in range(fleet_size)]
        self.events = PriorityQueue()
        self.time = 0
        self.requests = []
        self.samples, self.sample_times = [], []

    # Time-varying lambda (sinusoidal)
    def _lambda_time(self, t):
        return max(self.lmbd*60 + self.amplitude_lambda * np.sin(2*np.pi*t/self.period_min), 1e-6)

    # Arrivals with variable rate
    def _next_arrival(self, t):
        lmbd_inst = self._lambda_time(t)/60
        return t + np.random.exponential(1/lmbd_inst)

    def _trip_duration(self):
        m, s = self.trip_mean, self.trip_sigma
        var = s**2; phi = math.sqrt(var/m**2 + 1)
        mu_ln, sigma_ln = math.log(m/phi), math.sqrt(math.log(phi**2))
        return np.random.lognormal(mu_ln, sigma_ln)

    def _dist(self, a,b): return math.hypot(a[0]-b[0], a[1]-b[1])

    def _nearest_vehicle(self, origin):
        best, dmin = None, float('inf')
        for v in self.vehicles:
            if v["state"] == "idle":
                d = self._dist(v["loc"], origin)
                if d <= self.radius and d < dmin:
                    best, dmin = v, d
        return best

    def _schedule(self, time, etype, data=None, prio=0):
        self.events.put((time, prio, etype, data))

    def run(self):
        self._schedule(self._next_arrival(0), "arrival")
        t = 0
        while t <= self.T_max:
            self._schedule(t, "sample")
            t += self.sample_interval

        while not self.events.empty():
            self.time, _, etype, data = self.events.get()
            if self.time > self.T_max: break
            if etype == "arrival": self._handle_arrival()
            elif etype == "end": self._handle_end(data)
            elif etype == "sample": self._sample()

    def _handle_arrival(self):
        origin = (random.random()*self.area_size[0], random.random()*self.area_size[1])
        dest = (random.random()*self.area_size[0], random.random()*self.area_size[1])
        v = self._nearest_vehicle(origin)
        if v is None:
            self.requests.append({"served": False})
        else:
            v["state"] = "busy"
            v["last"] = self.time
            dur = self._trip_duration()
            self._schedule(self.time + dur, "end", v)
            self.requests.append({"served": True, "trip": dur})
        self._schedule(self._next_arrival(self.time), "arrival")

    def _handle_end(self, v):
        dur = self.time - v["last"]
        v["use_time"] += dur
        v["state"] = "idle"
        v["loc"] = (random.random()*self.area_size[0], random.random()*self.area_size[1])

    def _sample(self):
        idle = sum(1 for v in self.vehicles if v["state"] == "idle")
        self.samples.append(idle / self.fleet_size)
        self.sample_times.append(self.time)

    def metrics(self):
        tot = len(self.requests)
        served = sum(1 for r in self.requests if r["served"])
        block = tot - served
        avail = served/tot if tot>0 else 0
        blockr = block/tot if tot>0 else 0
        trips = [r["trip"] for r in self.requests if r.get("trip")]
        W = statistics.mean(trips) if trips else 0
        total_use = sum(v["use_time"] for v in self.vehicles)
        util = total_use / (self.fleet_size*self.T_max)
        return {"availability": avail, "blocking": blockr, "W": W, "util": util}

    def plot(self, t_trans=None):
        plt.figure(figsize=(10,4))
        plt.step(self.sample_times, self.samples, where="post", label="Availability")
        if t_trans:
            plt.axvline(t_trans, color="r", ls="--", label="End of transient")
        plt.xlabel("Time (min)")
        plt.ylabel("Availability fraction")
        plt.title("Car Sharing System - Non-Stationary Condition") # <-- Title updated
        plt.legend()
        plt.grid(True, ls="--", alpha=0.5)
        plt.show()

def run_sequential_nonstationary(
    fleet_size=50,
    area_size=(10,10),
    lambda_per_hour=30,
    trip_time_mean_min=20,
    trip_time_sigma_min=8,
    reservation_radius=1.5,
    # CORRECTION: Renamed T_max_hours -> analysis_duration_hours
    analysis_duration_hours=24*7,
    # CORRECTION: Added warmup_min
    warmup_min=1440, # Default to 1 period (24h)
    sample_interval_min=1,
    metric_key="availability",
    initial_n=10,
    precision_P=0.05,
    alpha=0.05,
    max_batches=300,
    window=60,
    step=10
):
    """
    Sequential procedure for NON-STATIONARY system:
    - Simulates for (warmup_min + analysis_duration)
    - Discards the warmup data
    - Divides the analysis horizon into windows (window, step)
    - ... (logic unchanged)
    """
    print(f"\n--- Sequential (non-stationary) ---")
    print(f"Metric: {metric_key} | Target rel precision: {precision_P*100:.1f}% | CI: {100*(1-alpha):.0f}%")
    print(f"Analysis duration={analysis_duration_hours}h | Warmup={warmup_min}min")
    print(f"Window={window}min step={step}min | Max reps={max_batches}\n")

    # CORRECTION: ANALYSIS time horizon
    analysis_duration_min = int(analysis_duration_hours * 60)
    # CORRECTION: Total simulation time (in hours)
    total_sim_time_hours = (analysis_duration_min + warmup_min) / 60.0

    # timeline of windows (relative to the start of the analysis, t=0)
    times = np.arange(0, analysis_duration_min - window + 1, step)
    W = len(times)
    if W == 0:
        raise ValueError("window/step too large for the T_max horizon.")

    # CORRECTION: We use a list for efficiency
    per_rep_list = []  # List of arrays (one per replication)

    # Internal function to run a single simulation
    def run_one_sim(seed):
        sim = CarSharingSimulator_non_stationary(
            fleet_size=fleet_size,
            area_size=area_size,
            lambda_per_hour=lambda_per_hour,
            trip_time_mean_min=trip_time_mean_min,
            trip_time_sigma_min=trip_time_sigma_min,
            reservation_radius=reservation_radius,
            # CORRECTION: Use the total simulation time
            T_max_hours=total_sim_time_hours,
            sample_interval_min=sample_interval_min,
            seed=seed,
            # Non-stationary parameters passed
            amplitude_lambda=(lambda_per_hour * 0.5), # Example: 50% amplitude
            period_min=1440
        )
        sim.run()

        df = pd.DataFrame({"time": sim.sample_times, "availability": sim.samples})

        # CORRECTION: Filter the warm-up and re-normalize time
        df = df[df["time"] >= warmup_min].copy()
        df["time"] = df["time"] - warmup_min

        reps_vals = []
        for t0 in times:
            sel = df[(df["time"] >= t0) & (df["time"] < t0 + window)]["availability"].values
            if len(sel) > 0:
                reps_vals.append(np.mean(sel))
            else:
                reps_vals.append(np.nan)
        return np.array(reps_vals)

    # Step 1: initial replications
    for i in tqdm(range(initial_n), desc="Initial replications"):
        per_rep_list.append(run_one_sim(seed=i))

    per_rep_matrix = np.array(per_rep_list)  # shape (n_reps, W)

    # function that calculates the mean/CI/rel_error arrays (unchanged)
    def compute_stats(matrix):
        n = matrix.shape[0]
        if n < 2: # We cannot calculate CI with < 2 samples
            means = np.nanmean(matrix, axis=0) if n == 1 else np.full(W, np.nan)
            return means, np.full(W, np.nan), np.full(W, np.nan), np.full(W, float('inf'))

        means = np.nanmean(matrix, axis=0)
        stds = np.nanstd(matrix, axis=0, ddof=1)

        # Calculate t-value (same for all windows)
        tval = st.t.ppf(1 - alpha/2, df=n-1)

        # Vectorized calculations
        half_width = tval * stds / math.sqrt(n)
        ci_low = means - half_width
        ci_high = means + half_width

        # Relative error (avoid division by zero)
        rel_err = (2 * half_width) / (np.abs(means) + 1e-9)

        # Handle windows with only NaNs
        rel_err[np.isnan(means)] = float('inf')

        return means, ci_low, ci_high, rel_err

    # evaluate initial condition
    means, ci_low, ci_high, rel_err = compute_stats(per_rep_matrix)
    max_rel_err = np.nanmax(rel_err)

    print(f"After {per_rep_matrix.shape[0]} reps: max relative error over windows = {max_rel_err:.4f}")

    # Step 2: replicate until precision is satisfied
    pbar = tqdm(total=max_batches, initial=per_rep_matrix.shape[0], desc="Replicating")
    while (per_rep_matrix.shape[0] < max_batches) and (not np.isfinite(max_rel_err) or max_rel_err > precision_P):
        next_seed = per_rep_matrix.shape[0]

        # CORRECTION: Add to the list
        per_rep_list.append(run_one_sim(seed=next_seed))
        # CORRECTION: Recreate the array (efficient)
        per_rep_matrix = np.array(per_rep_list)

        means, ci_low, ci_high, rel_err = compute_stats(per_rep_matrix)
        max_rel_err = np.nanmax(rel_err)
        n_reps = per_rep_matrix.shape[0]

        pbar.update(1)
        pbar.set_postfix({"max_rel_err": f"{max_rel_err:.4f}"})

    pbar.close()
    n_reps = per_rep_matrix.shape[0]

    if max_rel_err <= precision_P:
        print(f"\n Precision reached: max relative error = {max_rel_err:.4f} with {n_reps} reps.")
    else:
        print(f"\n Precision NOT reached after {n_reps} reps; max_rel_error = {max_rel_err:.4f}")

    return {
        # 'times' now refers to the start of the window (relative to after the warmup)
        "times": times,
        "means": means,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "rel_err_per_window": rel_err,
        "n_reps": n_reps,
        "per_rep_matrix": per_rep_matrix
    }

out = run_sequential_nonstationary(
    fleet_size=60,
    lambda_per_hour=30,
    trip_time_mean_min=20,
    analysis_duration_hours=24*7, # 7 days of ANALYSIS ( 24*7 is 168h)
    warmup_min=1440,              # 24 hours of WARMUP (discarded)
    initial_n=10,                 # Increased for initial stability
    precision_P=0.05,
    alpha=0.05,
    window=60,
    step=30,                      # Increased step to reduce no. of windows
    max_batches=400
)

# Extract data
times_min = out["times"]
means = out["means"]
ci_low = out["ci_low"]
ci_high = out["ci_high"]


# Convert X-axis from minutes to days
times_days = times_min / (60.0 * 24.0)


plt.figure(figsize=(14, 5))

# Use 'times_days' for the X-axis
plt.plot(times_days, means, label="Mean Availability (ensemble avg)", color="blue")
plt.fill_between(times_days, ci_low, ci_high, alpha=0.3, color="blue", label=f"{100*(1-0.05):.0f}% CI")

# Update X-axis label
plt.xlabel("Time (days) [After Warm-up]")
plt.ylabel("Availability")
plt.title(f"Non-stationary Sequential Estimate (n_reps={out['n_reps']})")
plt.legend()
plt.grid(True, ls="--", alpha=0.6)

# Use 'times_days' for limits
if len(times_days) > 0:
    plt.xlim(times_days[0], times_days[-1])
plt.show()


# --- Relative Error Plot (IN DAYS) ---
plt.figure(figsize=(14, 3))

# Use 'times_days' for the X-axis
plt.plot(times_days, out["rel_err_per_window"], 'r.-', label="Relative Error per Window")
plt.axhline(0.05, color='k', ls='--', label="Target Precision (0.05)")
plt.title("Final Relative Error per Window")

# Update X-axis label
plt.xlabel("Time (days) [After Warm-up]")
plt.ylabel("Relative Error")
plt.legend()
plt.grid(True, ls="--", alpha=0.6)

# Use 'times_days' for limits
if len(times_days) > 0:
    plt.xlim(times_days[0], times_days[-1])
plt.show()