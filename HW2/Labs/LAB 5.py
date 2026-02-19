import numpy as np
import matplotlib.pyplot as plt
from queue import PriorityQueue
from dataclasses import dataclass, field
import random
import statistics
import math, scipy.stats as st
from tqdm.notebook import tqdm
import pandas as pd
from scipy.stats import kstest, pareto, gamma, expon
from sklearn.preprocessing import MinMaxScaler
from queue import PriorityQueue


"""### Design and implement functions to generate the following types of random variables"""

def generate_hyper_exponential_vectorized(probs, rates, n):
    """
    Generate n samples from a Hyper-Exponential distribution.

    A hyper-exponential distribution is a mixture of exponential
    components with different rates. One component is chosen with
    probability probs[i], then an exponential sample with rate rates[i]
    is generated.

    Parameters:
    - probs: list of mixing probabilities (sum to 1)
    - rates: list of exponential rates (lambda_i > 0)
    - n:     number of samples to generate

    Returns:
    - a NumPy array of n hyper-exponential samples
    """

    # Choose which exponential component to sample from, for each of the n samples
    choices = np.random.choice(len(rates), size=n, p=probs)

    # Generate samples from the selected exponential components
    samples = [np.random.exponential(1.0 / rates[i]) for i in choices]

    return np.array(samples)

def generate_erlang_vectorized(k, rate, n):
    """
    Generate n samples from an Erlang(k, rate) distribution.

    The Erlang distribution is the sum of k independent exponential
    random variables with the same rate parameter (lambda = rate).
    It is therefore a special case of the Gamma distribution with:

        shape = k
        scale = 1 / rate

    Parameters:
    - k:    integer shape parameter (number of exponential stages)
    - rate: exponential rate λ > 0
    - n:    number of samples to generate

    Returns:
    - a NumPy array of n Erlang-distributed samples
    """

    return np.random.gamma(shape=k, scale=1.0 / rate, size=n)

def generate_pareto_vectorized(alpha, xm, n):
    """
    Generate n samples from a Pareto(alpha, xm) distribution (vectorized).

    Args:
        alpha (float): shape parameter
        xm (float): scale/minimum value
        n (int): number of samples

    Returns:
        np.array: n samples from Pareto(alpha, xm)
    """
    if alpha <= 0 or xm <= 0:
        raise ValueError("alpha and xm must be positive")

    u = np.random.uniform(size=n)
    samples = xm / (u ** (1.0 / alpha))
    return samples

"""### testing and validation"""

def test_rv_vectorized(samples, dist_name, params, n_bins=50, max_lag=10):
    """
    Test generated samples for distribution accuracy and independence,
    supporting vectorized generators: Pareto, Erlang, Hyper-exponential.

    Args:
        samples (np.array): generated samples
        dist_name (str): 'pareto', 'erlang', 'hyper'
        params (dict): distribution parameters
        n_bins (int): bins for histogram
        max_lag (int): max lag for autocorrelation
    """
    samples = np.array(samples)

    # ---------------------
    # Test 1: Empirical vs Theoretical
    # ---------------------
    plt.figure(figsize=(8,4))
    plt.hist(samples, bins=n_bins, density=True, alpha=0.5, label="Empirical")

    x = np.linspace(np.min(samples), np.max(samples), 200)

    if dist_name.lower() == 'pareto':
        alpha = params.get('alpha')
        xm = params.get('xm')
        plt.plot(x, pareto.pdf(x, b=alpha, scale=xm), 'r', lw=2, label="Theoretical PDF")
        D, p_value = kstest(samples, 'pareto', args=(alpha, 0, xm))

    elif dist_name.lower() == 'erlang':
        k = params.get('k')
        rate = params.get('rate')
        theta = 1.0 / rate
        plt.plot(x, gamma.pdf(x, a=k, scale=theta), 'r', lw=2, label="Theoretical PDF")
        D, p_value = kstest(samples, 'gamma', args=(k, 0, theta))

    elif dist_name.lower() == 'hyper':
        probs = params.get('probs')
        rates = params.get('rates')

        # Compute theoretical PDF
        pdf = np.zeros_like(x, dtype=float)
        for p, l in zip(probs, rates):
            pdf += p * l * np.exp(-l*x)

        plt.plot(x, pdf, 'r', lw=2, label="Theoretical PDF")
        plt.title("Hyper-exponential: Empirical vs Theoretical")
        plt.legend()

        # Inline KS test using the CDF
        def hyper_cdf_inline(x):
            x = np.array(x)
            cdf = np.zeros_like(x, dtype=float)
            for p, l in zip(probs, rates):
                cdf += p * (1 - np.exp(-l*x))
            return cdf

        D, p_value = kstest(samples, hyper_cdf_inline)

    plt.xlabel("Value")
    plt.ylabel("Density")
    plt.title(f"{dist_name.capitalize()}: Empirical vs Theoretical")
    plt.legend()
    plt.show()

    print(f"KS test: D={D}, p-value={p_value}")

    # Test 2: Independence (autocorrelation)
    def autocorrelation(x, lag=1):
        return np.corrcoef(x[:-lag], x[lag:])[0,1]

    lags = range(1, max_lag+1)
    autocorrs = [autocorrelation(samples, lag=l) for l in lags]

    plt.figure(figsize=(8,4))
    plt.bar(lags, autocorrs)
    plt.xlabel("Lag")
    plt.ylabel("Autocorrelation")
    plt.title(f"{dist_name.capitalize()}: Autocorrelation of generated samples")
    plt.show()

    print("Autocorrelations:", autocorrs)

samples = generate_pareto_vectorized(alpha=2.5, xm=1.0, n=10000)
test_rv_vectorized(samples, 'pareto', {'alpha':2.5, 'xm':1.0})

samples = generate_erlang_vectorized(k=3, rate=0.5, n=10000)
test_rv_vectorized(samples, 'erlang', {'k':3, 'rate':0.5})

samples = generate_hyper_exponential_vectorized(probs=[0.7,0.3], rates=[0.5,2.0], n=10000)
test_rv_vectorized(samples, 'hyper', {'probs':[0.7,0.3], 'rates':[0.5,2.0]})

"""### Performance Evaluation"""

class FiniteQueue:
    def __init__(self, arrival_func, service_func, N, initial=0, T_max=0):
        """
        Finite-capacity single-server queue (generalized).

        Args:
            arrival_func: function generating inter-arrival times
            service_func: function generating service times
            N: maximum system capacity (including the customer in service)
            initial: initial number of customers
            T_max: maximum simulation time
        """
        self.arrival_func = arrival_func
        self.service_func = service_func
        self.N = N
        self.initial = initial
        self.T_max = T_max

        self.times = []
        self.states = []

        # For performance metrics
        self.arrival_times = []
        self.departure_times = []

        # Accumulators for time-weighted averages
        self.L_sum = 0
        self.Lq_sum = 0
        self.last_event_time = 0

        # Data for plotting
        self.plot_times = []
        self.plot_system_lengths = []
        self.plot_queue_lengths = []

    def simulate(self):
        t = 0
        n = self.initial

        self.times = [t]
        self.states = [n]

        self.plot_times = [t]
        self.plot_system_lengths = [n]
        self.plot_queue_lengths = [max(0, n-1)]

        self.L_sum = 0
        self.Lq_sum = 0
        self.last_event_time = 0

        events = PriorityQueue()
        customer_arrival_times = []

        # Initialize pre-existing customers
        for _ in range(self.initial):
            customer_arrival_times.append(0)
            self.arrival_times.append(0)

        # Schedule first arrival
        events.put((self.arrival_func(), 'arrival'))
        if n > 0:
            events.put((self.service_func(), 'departure'))

        while not events.empty():
            t_event, event_type = events.get()

            if t_event > self.T_max:
                break

            # Update time-weighted metrics
            dt = t_event - self.last_event_time
            if dt > 0:
                self.L_sum += n * dt
                self.Lq_sum += max(0, n-1) * dt

            t = t_event
            self.last_event_time = t

            if event_type == 'arrival':
                events.put((t + self.arrival_func(), 'arrival'))

                if n < self.N:
                    n += 1
                    customer_arrival_times.append(t)
                    self.arrival_times.append(t)

                    if n == 1:
                        events.put((t + self.service_func(), 'departure'))
                # else: customer is rejected (queue full)

            else:  # departure
                if n > 0:
                    n -= 1
                    customer_arrival_times.pop(0)
                    self.departure_times.append(t)

                    if n > 0:
                        events.put((t + self.service_func(), 'departure'))

            # Record state for plotting
            self.times.append(t)
            self.states.append(n)
            self.plot_times.append(t)
            self.plot_system_lengths.append(n)
            self.plot_queue_lengths.append(max(0, n-1))

        # Account for the final interval until T_max
        if self.T_max > self.last_event_time:
            dt_final = self.T_max - self.last_event_time
            self.L_sum += n * dt_final
            self.Lq_sum += max(0, n-1) * dt_final

            # Add a final point for plotting
            self.plot_times.append(self.T_max)
            self.plot_system_lengths.append(n)
            self.plot_queue_lengths.append(max(0, n-1))

        # Convert lists to arrays
        self.times = np.array(self.times)
        self.states = np.array(self.states)
        self.plot_times = np.array(self.plot_times)
        self.plot_system_lengths = np.array(self.plot_system_lengths)
        self.plot_queue_lengths = np.array(self.plot_queue_lengths)

    def compute_performance_metrics(self):
        """
        Compute queue performance metrics:
        - L  : average number of customers in the system
        - Lq : average number of customers in the queue
        - W  : average time spent in the system
        - Wq : average time spent in the queue
        - rho: server utilization (fraction of time busy)
        - lambda_eff: effective throughput
        """

        T_total = self.T_max
        if T_total == 0:
            return {"L":0, "Lq":0, "W":0, "Wq":0, "rho":0, "lambda_eff":0}

        num_served = len(self.departure_times)

        # Time-weighted averages
        L = self.L_sum / T_total
        Lq = self.Lq_sum / T_total

        # Average time in system for served customers
        if num_served > 0:
            times_in_system = np.array(self.departure_times) - np.array(self.arrival_times[:num_served])
            W = np.mean(times_in_system)
        else:
            W = 0

        # Effective throughput
        lambda_eff = num_served / T_total

        # Average waiting time in queue
        Wq = Lq / lambda_eff if lambda_eff > 0 else 0

        # Server utilization calculated as fraction of time system is busy
        busy_time = 0.0
        for i in range(len(self.plot_times)-1):
            dt = self.plot_times[i+1] - self.plot_times[i]
            if self.plot_system_lengths[i] > 0:
                busy_time += dt
        rho = busy_time / T_total

        return {"L":L, "Lq":Lq, "W":W, "Wq":Wq, "rho":rho, "lambda_eff":lambda_eff}

    def plot(self):
        plt.figure(figsize=(10,4))
        plt.step(self.plot_times, self.plot_system_lengths, where='post', label="Number in system")
        plt.step(self.plot_times, self.plot_queue_lengths, where='post', label="Number in queue")
        plt.xlabel("Time")
        plt.ylabel("Number of customers")
        plt.title(f"Finite Queue (N={self.N})")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)  # Added grid for readability
        plt.show()

n_runs = 10  # number of independent simulations
T_max = 1000
N = 10

# Keep the mean constant
mean_interarrival = 1.0
mean_service = 0.8

# --- Correct Hyper-Exponential Parameterization ---
base_probs = [0.7, 0.3]
base_rates = [1.2, 0.3]
mean_base = np.sum(np.array(base_probs) / np.array(base_rates))  # 1.5833...

# 1. Scaling factor for arrivals (Target Mean = 1.0)
scaling_factor_arr = mean_interarrival / mean_base  # 1.0 / 1.5833
rates_arr = [r / scaling_factor_arr for r in base_rates]

# 2. Scaling factor for services (Target Mean = 0.8)
scaling_factor_srv = mean_service / mean_base  # 0.8 / 1.5833
rates_srv = [r / scaling_factor_srv for r in base_rates]


# Define distributions for testing
arrival_distributions = {
    "Exponential": lambda: np.random.exponential(mean_interarrival),
    "Erlang": lambda: generate_erlang_vectorized(k=3, rate=3/mean_interarrival, n=1)[0],
    "Hyper-Exponential": lambda: generate_hyper_exponential_vectorized(
        probs=base_probs,
        rates=rates_arr,  # <-- Correct scaled rates
        n=1)[0]
}

service_distributions = {
    "Exponential": lambda: np.random.exponential(mean_service),
    "Erlang": lambda: generate_erlang_vectorized(k=3, rate=3/mean_service, n=1)[0],
    "Hyper-Exponential": lambda: generate_hyper_exponential_vectorized(
        probs=base_probs,
        rates=rates_srv,  # <-- Correct scaled rates
        n=1)[0]
}

# Store results
results = []
print("Starting simulations (9 combinations, 10 runs each)...")

# Loop over combinations of arrival and service distributions
for arrival_name, arrival_func in arrival_distributions.items():
    for service_name, service_func in service_distributions.items():
        print(f"  Simulating: {arrival_name} -> {service_name}")
        metrics_list = []
        for run in range(n_runs):
            sim = FiniteQueue(arrival_func, service_func, N=N, T_max=T_max)
            sim.simulate()
            metrics = sim.compute_performance_metrics()
            metrics_list.append(metrics)

        # Average the results across runs
        mean_metrics = {k: np.mean([m[k] for m in metrics_list]) for k in metrics_list[0].keys()}
        results.append({
            "Arrival": arrival_name,
            "Service": service_name,
            **mean_metrics
        })

print("Simulations completed.")

# Display results as a table
df_results_fq = pd.DataFrame(results)
print(df_results_fq)

metrics = ["W", "L", "rho"]

# Combine arrival and service names for x-axis labels
x_labels = [f"{a}-{s}" for a, s in zip(df_results_fq["Arrival"], df_results_fq["Service"])]
x = np.arange(len(x_labels))
width = 0.25

# --- Normalization (as before) ---
df_normalized = df_results_fq[metrics].copy()
scaler = MinMaxScaler(feature_range=(0.1, 1.0))

for col in metrics:
    col_values = df_results_fq[col].values
    if np.all(col_values == col_values[0]):
        # If all values are identical, set a default mid-level value
        df_normalized[col] = 0.55
    else:
        # Scale values to the range 0.1-1.0
        df_normalized[col] = scaler.fit_transform(col_values.reshape(-1, 1)).flatten()
# --- End of normalization ---


plt.figure(figsize=(12,5))

# Plot each metric with a lateral shift for readability
for i, metric in enumerate(metrics):
    plt.bar(x + i*width, df_normalized[metric], width=width, label=metric)

# Center ticks under the grouped bars (for 3 bars, center at the second bar)
plt.xticks(x + width, x_labels, rotation=45, ha="right")

plt.ylabel("Normalized Value (0.1 to 1.0)")
plt.title("Comparison of Normalized Queue Metrics (W, L, rho)")
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

def add_scores(df, rho_col="rho", L_col="L", W_col="W",
               rho_low=0.6, rho_high=0.9,
               quantile_threshold=0.30):
    """
    Add scores based on rho, L, and W metrics.
    Returns the dataframe with new columns: score_rho, score_L, score_W, score_total.
    """

    # --- 1. Check required columns ---
    required_cols = [rho_col, L_col, W_col]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"The following columns are missing in the dataframe: {missing}")

    # --- 2. Score based on rho (1 if within [rho_low, rho_high], else 0) ---
    df["score_rho"] = df[rho_col].apply(lambda x: rho_low <= x <= rho_high)

    # --- 3. Dynamic thresholds for L and W using quantiles ---
    L_thr = df[L_col].quantile(quantile_threshold)
    W_thr = df[W_col].quantile(quantile_threshold)

    # --- 4. Score based on L and W (lower values are better) ---
    df["score_L"] = df[L_col] <= L_thr
    df["score_W"] = df[W_col] <= W_thr

    # --- 5. Total score (sum of booleans = quality of configuration) ---
    df["score_total"] = df[["score_rho", "score_L", "score_W"]].sum(axis=1)

    return df

df_results_fq1 = add_scores(df_results_fq)
df_results_fq1.head(10)

#Best is erlang-erlang