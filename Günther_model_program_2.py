
import numpy as np
import pandas as pd
import rainflow
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# Load & prepare the data
Total_Energy_Capacity = 13500     # Energy in Wh

def load_and_prepare(csv_path):
    df1 = pd.read_csv(csv_path)

    # Parse timestamp (change format if yours is different)
    if not pd.api.types.is_datetime64_any_dtype(df1['timestamp_15m']):
        df1['timestamp_15m'] = pd.to_datetime(df1['timestamp_15m'],
                                              format='%Y-%m-%d %H:%M:%S',
                                              errors='coerce')
    df1 = df1.dropna(subset=['timestamp_15m']).sort_values('timestamp_15m').reset_index(drop=True)

    # Normalize SoC to fraction [0..1]
    soc = pd.to_numeric(df1['SoC_battery'], errors='coerce')
    if soc.max(skipna=True) >= 2.0:      # if any value >= 2, treat as percent
        soc = soc / 100.0
    df1['SOC_frac'] = soc.clip(0, 1)

    Battery_Capacity = Total_Energy_Capacity/ df1['cellVoltageMax_V'].mean()
    print('the Battery Capacity is : ', Battery_Capacity)       #This will be used later in the cyclic aging function

    # Temperature column check
    if 'TemperatureMax_C' not in df1.columns:
        raise ValueError("Missing 'TemperatureMax_C' column.")

    return df1, Battery_Capacity

def daily_calendar_and_cycling_times(df, expected_minutes=15):
    df1 = df.sort_values('timestamp_15m').reset_index(drop=True)
    df1['date'] = df1['timestamp_15m'].dt.date

    # Times
    expected = pd.Timedelta(minutes=expected_minutes)
    t_calendar = df1['timestamp_15m'].iloc[-1] - df1['timestamp_15m'].iloc[0]
    deltas = df1['timestamp_15m'].diff()

    # Subtract only the *excess* over expected interval to get active (cycling) time
    excess_gaps = (deltas[deltas > expected] - expected).sum(min_count=1)
    excess_gaps = excess_gaps if pd.notna(excess_gaps) else pd.Timedelta(0)

    t_cycling = max(pd.Timedelta(0), t_calendar - excess_gaps)

    # Convert to days (floats)
    tot_calendar_days = t_calendar.total_seconds() / 86400.0      # It's a single input, not an array
    cycling_days  = t_cycling.total_seconds() / 86400.0

    return tot_calendar_days, cycling_days

# Calendar inputs: daily avg SOC & Temp

def daily_calendar_inputs(df_values):

    df_values['date'] = df_values['timestamp_15m'].dt.date
    cal = (df_values.groupby('date')
             .agg(SOE_mean=('SOC_frac', 'mean'),
                  T_mean=('TemperatureMax_C', 'mean'),
                  SOH_mean=('SoH_battery','mean'),
                  SoC_rows_by_date=('SOC_frac', 'size')
                  )
             .reset_index())
    SOH = df_values['SoH_battery'].to_numpy()
    date = np.sort(df_values['date'].unique())
    # days covered (for √t in Günther)
    total_days = (df_values['timestamp_15m'].iloc[-1] - df_values['timestamp_15m'].iloc[0]).days
    total_days = max(total_days, 1)  # avoid zero
    print('Data ready for Calendar paramters fitting ')
    print('Total_days : ', total_days)
    return cal, date, SOH, total_days


# Cyclic inputs via rainflow: DoD (ΔSOE) & cycle counts

def rainflow_cycles(df, dod_threshold = None):
    # Pull arrays (already sorted & datetime handled upstream)
    soc = pd.to_numeric(df['SOC_frac'], errors='coerce').to_numpy(dtype=float)
    soh = pd.to_numeric(df['SoH_battery'], errors='coerce').to_numpy(dtype=float)

    df = df.copy()
    df['timestamp_15m'] = pd.to_datetime(df['timestamp_15m'], errors='coerce')
    df['date'] = df['timestamp_15m'].dt.date
    # Rainflow on SOC to get cycles: (range, mean, count, i_start, i_end)
    extracted = rainflow.extract_cycles(soc)

    records = []
    for rng, mean, count, i_start, i_end in extracted:
        # rng is amplitude in fraction units ==> DoD = rng
        dod = float(rng)       # range of SoC between max and min cycle
        weight = float(count)  # 1.0 for full, 0.5 for half
        end_idx = int(i_end)
        start_idx = int(i_start)

        i_start = max(0, min(start_idx, len(df) - 1))
        i_end = max(0, min(end_idx, len(df) - 1))

        start_date = df['date'].iloc[i_start]
        end_date = df['date'].iloc[i_end]

        soh_cyc = soh[i_start : i_end+1]
        mean_soh = float(np.mean(soh_cyc)) if soh_cyc.size else np.nan

        records.append({'DoD': dod, 'weight': weight, 'mean_SOH': mean_soh, 'start_date': start_date, 'end_date': end_date})

    cycles_df = pd.DataFrame(records)

    before = len(cycles_df)
    cycles_df = cycles_df[cycles_df['DoD'] >= float(dod_threshold)].copy()
    cycles_df = cycles_df.sort_values(['end_date']).reset_index(drop=True)
    print(f"Applied DoD threshold {dod_threshold}: kept {len(cycles_df)}/{before}")

    w = cycles_df['weight'].astype(float)
    n_full = int((w >= 0.9999).sum())
    n_half = int(((w > 0) & (w < 1.0)).sum())
    print(f"full cycles: {n_full}, half cycles: {n_half}")

    cum_weight = w.round(6).cumsum()
    cycles_df['cum_completed_cycles'] = np.floor(cum_weight + 1e-9).astype(int)

    # DoD per cycle
    DoD = cycles_df['DoD'].to_numpy()
    weight_cyc = cycles_df['weight'].to_numpy()
    SOH_cycle = cycles_df['mean_SOH'].to_numpy()
    cycles_count = cycles_df['cum_completed_cycles'].to_numpy()
    Total_cycles = cycles_df['weight'].sum()

    print('Data ready for Cyclic parameters fitting')
    print('Cyclic_data :\n')
    print('Total_cycles : \n', Total_cycles)

    return cycles_df, DoD, weight_cyc, SOH_cycle, Total_cycles, cycles_count

# Load
path= r"C:\Users\nar14830\My_Programs\Battery_test_SOH\resampled_data.csv"
df, Battery_Capacity = load_and_prepare(path)

# Compute daily means + times (calendar vs cycling)
calendar_days, cycling_days = daily_calendar_and_cycling_times(df, expected_minutes=15)

print(f'Calendar days: {calendar_days:.2f}, Cycling days: {cycling_days:.2f}')


# Calendar: daily mean SOC & T, plus total days
cal_daily, daily_cal_date, SOH, total_days = daily_calendar_inputs(df)
dates = daily_cal_date.astype(dtype='datetime64[D]')
time_days = (dates - dates[0]).astype('timedelta64[D]').astype(float) + 1.0

# For a *scenario-level* calendar evaluation (Günther wants constant T & SOE over the period),
# choose representative SOE and T as the mean across all days:
SOE = (cal_daily['SOE_mean'])
T_C = (cal_daily['T_mean'])
SOH_date = (cal_daily['SOH_mean'])

# Cyclic: rainflow DoD list & per-day counts
cycles_df, DoD, weight_cyc, SOH_cycle, Total_cycles, cycles_count = rainflow_cycles(df, dod_threshold=0.02)

# 2. Günther Model Functions

def calendar_aging(time_days, T_C, SOE, A0, b, c, t0):
    SOE0 = 0.5
    T0 = 298.15

    # Convert to elapsed days (float)
    time_days = np.asarray(time_days, float)
    T_C = np.asarray(T_C, dtype=float)
    SOE = np.asarray(SOE, dtype=float)

    # Δsqrt(t): vector of day increments in the sqrt domain
    t_eff = np.maximum(time_days - t0, 0.0)
    sqrt_t = np.sqrt(t_eff)
    delta_sqrt = np.diff(np.r_[0.0, sqrt_t])

    # Day-specific K_k
    T_K = T_C + 273.15
    K = A0 * np.exp((SOE - SOE0) / b) * np.exp((T_K - T0) / c)

    # Incremental loss and cumulative loss (fractions of capacity)
    per_day_loss = K * delta_sqrt

    cum_loss = np.cumsum(per_day_loss)

    # SOH (%) after each day
    soh = (1.0 - cum_loss) * 100.0
    # keep within [0, 100]
    # soh = np.clip(soh, 0.0, 100.0)

    return soh

# Combined fitting function for both SOE and T

def calendar_wrapper(inputs, A0, b, c, t0):
    time_days = inputs[:, 0]
    T_C = inputs[:, 1]
    SOE = inputs[:, 2]
    return calendar_aging(time_days, T_C, SOE, A0, b, c, t0)

# Plot the results to compare the fits
def plot_fitted_results(time_days, T_C, SOE, SOH_date, p_opt_cal):
    A0_fit_cal, b_fit_cal, c_fit_cal, t0_fit = p_opt_cal

    # Plot for SOE (fitting SOE, fixing T)
    plt.figure(figsize=(12, 6))

    # SOE Plot
    plt.subplot(1, 2, 1)
    plt.scatter(daily_cal_date, SOH_date, label="calendar measured SOH Data", color='g')
    plt.plot(daily_cal_date, calendar_aging(time_days, T_C=T_C, SOE=SOE, A0=A0_fit_cal, b=b_fit_cal, c=c_fit_cal,
                                            t0 = t0_fit),
              label="SOH with fitted Parameters for calendar function", color='orange')
    plt.xlabel("Time (days)")
    plt.ylabel("SOH of Battery")
    plt.legend()
    plt.title("Calendar aging Paramter(Fitted)")

    plt.tight_layout()
    plt.savefig('Günther model cal params fit.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

p0_cal = [1e-4, 0.05, 500, 90]    # initial guess: A0, b, c, t0

bounds_cal = (
    [1e-8, 0.03, 200, 70],      # lower bounds  (A0, b, c)
    [1e-2, 0.3, 3000, 200]       # upper bounds
)

xdata = np.column_stack((time_days, T_C, SOE))
ydata = np.asarray(SOH_date, float)

time_days = xdata[:, 0].astype(float)
sqrt_t = np.sqrt(time_days)
delta_sqrt = np.diff(np.r_[0.0, sqrt_t])
sigma = 1.0 / np.clip(delta_sqrt, 1e-6, None)

# Fit the model
p_opt_cal, _ = curve_fit(
                        calendar_wrapper,
                        xdata,            # array of calendar inputs
                        ydata,            # array of the SOH
                        p0=p0_cal,
                        bounds=bounds_cal,
                        sigma = sigma,
                        absolute_sigma = False,
                        maxfev=50000
)

A0_fit_cal, b_fit_cal, c_fit_cal, t0_fit = p_opt_cal

# Detect if c is at/near upper bound
upper_c = bounds_cal[1][2]
hit = np.isclose(c_fit_cal, upper_c, rtol=0, atol=1e-6) or (c_fit_cal >= 0.999*upper_c)
print(f"c_fit = {c_fit_cal:.2f}  (hit upper bound? {hit})")

if hit:
    bounds1 = ([1e-8, 0.03, 200.0,   0.0],
               [1e-2, 0.30, 1500.0, 300.0])    # tighter c upper bound

    # Use previous solution as new initial guess, clipped into the new bounds
    p0b = np.clip(p_opt_cal, bounds1[0], bounds1[1])

    p_opt2, pcov2 = curve_fit(calendar_wrapper, xdata, ydata,
                              p0=p0b, bounds=bounds1, sigma=sigma,
                              absolute_sigma=False, maxfev=50000)
    A0_fit, b_fit, c_fit, t0_fit = p_opt2
    print(f"[Refit] c_fit = {c_fit:.2f}")

print("\n📌 Stage 1 — The best fitted Calendar Parameters:")
print(f"  A0    = {A0_fit_cal:.6e}")
print(f"  b     = {b_fit_cal:.6f}")
print(f"  c     = {c_fit_cal:.2f}")

# Plot fitted results for SOE and Temperature
plot_fitted_results(time_days, T_C, SOE, SOH_date, p_opt_cal)

#------- Cyclic aging --------
def cyclic_aging(DoD_cyc, weight_cyc, cycles_count, a, b, g, t0):
    cycles_count = np.asarray(cycles_count, float)
    # Per-cycle loss using Günther's cubic approximation (vectorized)
    per_cycle_loss = (a * (DoD_cyc ** 3) + b * (DoD_cyc ** 2) + g * DoD_cyc) * weight_cyc

    active = np.ones_like(per_cycle_loss, dtype=float)
    if t0 is not None:
        active = (cycles_count > float(t0)).astype(float)

    per_cycle_loss_eff = per_cycle_loss * active
    # Convert to fractional loss of total capacity each cycle
    frac_loss_each = per_cycle_loss_eff

    # Cumulative loss fraction over cycles
    cum_frac_loss = np.cumsum(frac_loss_each)

    # SOH as percentage, clipped to [0, 100]
    soh_values = (1.0 - cum_frac_loss) * 100.0

    return soh_values


def cyclic_wrapper(inputs, a, b, g, t0_cyc):
    inputs = np.asarray(inputs, float)  # shape (N,3)
    DoD_cyc = inputs[:, 0]
    weight_cyc = inputs[:, 1]
    cycles_count = inputs[:, 2]
    return cyclic_aging(DoD_cyc, weight_cyc, cycles_count, a, b, g, t0_cyc)

# Plot the results to compare the fits
def plot_fitted_results(cycles_count, DoD, SOH_cycle, p_opt_cyc):
    a_fit_cyc, b_fit_cyc, g_fit_cyc, t0_cyc = p_opt_cyc

    # Plot for paramaters fitted(Actual SOE, T)
    plt.figure(figsize=(12, 6))

    # SOE Plot
    plt.subplot(1, 2, 1)
    plt.scatter(cycles_count, SOH_cycle, label="Cyclic measured SOH data", color='g')
    plt.plot(cycles_count, cyclic_aging(DoD_cyc =DoD, weight_cyc=weight_cyc, cycles_count= cycles_count,
                                        a=a_fit_cyc, b=b_fit_cyc, g=g_fit_cyc, t0=t0_cyc),
             label="SOH with fitted parameters for cycling function", color='orange')
    plt.xlabel("Total cycles by DoD")
    plt.ylabel("SOH of Battery")
    plt.legend()
    plt.title("Cycling aging Paramter(Fitted)")

    plt.tight_layout()
    plt.savefig('Günther model cyc params fit.png', dpi = 300, bbox_inches = 'tight')
    plt.show()
    plt.close()

# SO we have the SOH, DoD, per_cycle_count for sorting the values in correct order.
xdata = np.column_stack((DoD, weight_cyc, cycles_count))
ydata = np.asarray(SOH_cycle)

sigma = 1.0 / np.clip(DoD * weight_cyc, 1e-6, None)

p0_cyc = [1e-5, 1e-5, 1e-4, 200.0]   # a, b, g initial

bounds_cyc = (
    [1e-8, 1e-8, 1e-8, 0.0],        # no negative values
    [1e-2, 1e-2, 1e-1, 500.0]         # avoid explosion
)

p_opt_cyc, _ = curve_fit(
                        cyclic_wrapper,
                        xdata,
                        ydata,
                        p0=p0_cyc,
                        bounds=bounds_cyc,
                        sigma= sigma,
                        absolute_sigma= False,
                        maxfev=50000
                        )

#Cyclic parameters for fitting
a_fit_cyc, b_fit_cyc, g_fit_cyc, t0_cyc = p_opt_cyc

# Plot fitted results for SOE and Temperature
plot_fitted_results(cycles_count, DoD, SOH_cycle, p_opt_cyc)

print("\n📌 Stage 2 — The best fitted Cyclic Parameters :")
print(f"  a = {a_fit_cyc:.6e}")
print(f"  b = {b_fit_cyc:.6e}")
print(f"  g = {g_fit_cyc:.6e}")


def plot_calendar_sweep(time_days, vary="SOC", vary_values=(0.2,0.5,0.8),
                        SOE_const=0.5, T_const=25.0, p_opt_cal_plot = p_opt_cal):
    """
    time_days: array of time points (start at 1 to avoid sqrt(0) issues, e.g., np.linspace(1, 365, 200))
    vary: "SOE" or "T"
    vary_values: iterable of SOE or T values to sweep
    SOE_const, T_const: constants for the non-swept variable
    theta_cal: (a0, a1, Ea, kT, s1) -> plug YOUR fitted calendar params
    """
    A0_fit_cal, b_fit_cal, c_fit_cal, t0_fit = p_opt_cal_plot
    t = np.asarray(time_days, float).ravel()

    plt.figure()
    for val in vary_values:
        if vary.upper() == "SOC":
            loss = calendar_aging(t, T_C=T_const, SOE=val,  A0=A0_fit_cal, b=b_fit_cal, c=c_fit_cal, t0 = t0_fit)
            label = f"SOC={val:.3f}, T={T_const:.1f}°C"
        elif vary.upper() == "T":
            loss = calendar_aging(t, T_C=val, SOE=SOE_const, A0=A0_fit_cal, b=b_fit_cal, c=c_fit_cal, t0 = t0_fit)
            label = f"T={val:.1f}°C, SOC={SOE_const:.3f}"
        else:
            raise ValueError("vary must be 'SOC' or 'T'")

        soh = (1.0 - loss)   # convert fractional loss to %SOH if your model returns loss
        plt.plot(t, soh, label=label)

    plt.xlabel("Time (days)")
    plt.ylabel("SOH (%)")
    plt.title(f"Calendar aging sweep by {vary.upper()}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'Günther model varying_{vary}.png', dpi = 300, bbox_inches = 'tight')
    plt.show()
    plt.close()

def plot_cyclic_for_DoDs(DoD_set, n_cycles, p_opt_cyc, t0_cyc=None,):
    """
    DoD_set: iterable of DoD values (fractions 0..1), each produces one curve
    n_cycles: number of cycles to simulate (e.g., 1000)
    theta_cyc: (a, b, g) -> plug YOUR fitted cyclic params
    t0: activation cycle threshold (None = always on)
    Battery_Capacity: consistent with your per-cycle polynomial units
    """
    a_fit_cyc, b_fit_cyc, g_fit_cyc, to_cyc = p_opt_cyc
    cycles = np.arange(1, n_cycles + 1, dtype=float)
    w = np.ones_like(cycles, float)

    plt.figure()
    for dod in DoD_set:
        soh = cyclic_aging(DoD_cyc=dod, weight_cyc=w, cycles_count=cycles,
                           a=a_fit_cyc, b=b_fit_cyc, g=g_fit_cyc, t0=t0_cyc, )
        plt.plot(cycles, soh, label=f"DoD={dod:.2f}")

    plt.xlabel("Full Equivalent Cycles")
    plt.ylabel("SOH (%)")
    plt.title("Cyclic aging for DoD set")
    plt.legend()
    plt.tight_layout()
    plt.savefig('Günther model varying DoD.png', dpi = 300, bbox_inches = 'tight')
    plt.show()



time_days_plot = np.linspace(1, 365*2, 300)  # 2 years

# Sweep SOE at fixed 25°C
plot_calendar_sweep(time_days_plot, vary="SOC", vary_values=[0.2, 0.5, 0.6, 0.7, 0.8],
                    SOE_const=0.5, T_const=30.0, p_opt_cal_plot=p_opt_cal)

# Or sweep T at fixed SOE=0.5
plot_calendar_sweep(time_days_plot, vary="T", vary_values=[25, 30, 40, 60],
                    SOE_const=0.7, T_const=25.0, p_opt_cal_plot=p_opt_cal)


plot_cyclic_for_DoDs(DoD_set=[0.05, 0.1, 0.2, 0.4, 0.6, 0.8], n_cycles=500,
                     p_opt_cyc= p_opt_cyc, t0_cyc=None,
                     )
