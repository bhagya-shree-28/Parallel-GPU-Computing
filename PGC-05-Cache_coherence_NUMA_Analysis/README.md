# Cache Coherence (MSI, MESI, MOESI) and NUMA Memory Access Performance

## Executive Summary

This experiment studies how cache coherence protocols (MSI, MESI, and MOESI) maintain data consistency between processor cores and how cache-line sharing and NUMA memory placement affect parallel program performance. A two-counter workload is used to demonstrate false sharing by comparing adjacent and padded memory layouts. A protocol simulator evaluates coherence traffic, while OpenMP benchmarks measure execution time and scalability. NUMA experiments compare local and remote memory access using `numactl`.

## Table of Contents

1. [Objectives](#1-objectives)
2. [Software and Tools Used](#2-software-and-tools-used)
3. [Theoretical Background](#3-theoretical-background)
4. [Execution Steps](#4-execution-steps)
5. [Experimental Results](#5-experimental-results)
6. [Performance Comparison](#6-performance-comparison)
7. [Conclusion](#7-conclusion)
8. [Repository Structure](#8-repository-structure)

---

## 1. Objectives

- To understand cache coherence protocols: MSI, MESI, and MOESI.
- To study how multiple processor cores maintain consistent copies of shared data.
- To demonstrate false sharing using adjacent and padded counters.
- To compare execution time for different numbers of OpenMP threads.
- To study NUMA architecture and compare local and remote memory access.
- To analyze performance differences using execution time, bus transactions, invalidations, and cache-to-cache transfers.

## 2. Software and Tools Used

| Software / Tool | Purpose |
|---|---|
| VMware Workstation Pro | Provides the virtual machine environment. |
| Ubuntu | Operating system used for compiling and executing programs. |
| GCC 15.2.0 | C compiler used to compile benchmark programs. |
| OpenMP | Enables parallel execution using multiple threads. |
| Python 3 | Executes the cache coherence protocol simulator. |
| numactl 2.0.19 | Controls CPU and memory placement across NUMA nodes. |
| hwloc 2.13.0 | Provides hardware topology information. |
| Ubuntu Terminal | Used to execute commands and record experimental results. |

### Observed Hardware Configuration

| Parameter | Observed Configuration |
|---|---|
| Processor | 13th Gen Intel Core i5-13400 |
| Sockets | 2 |
| Cores per socket (reported) | 2 |
| NUMA nodes | 2 |
| NUMA Node 0 CPUs | 0, 1 |
| NUMA Node 1 CPUs | 2, 3 |
| Node 0 memory size | 2014 MB |
| Node 1 memory size | 1389 MB |



## 3. Theoretical Background

### 3.1 Cache Coherence

In a multicore processor, every core has its own private cache. When multiple cores access the same memory location, they may maintain separate copies of the data.

If one core modifies its copy, other copies may become stale. Cache coherence protocols ensure that all cores maintain a consistent view of shared memory.

### 3.2 False Sharing

Cache coherence operates at the cache-line level rather than the individual variable level.

When two threads modify different variables located in the same cache line, the entire cache line may repeatedly move between processor cores.

This is called **false sharing**.

Two memory layouts are considered:

- **Adjacent layout:** Both counters are stored in the same cache line.
- **Padded layout:** Each counter is separated by padding so that it occupies a different cache line.

Padding reduces unnecessary cache-line invalidations and improves parallel performance.

### 3.3 MSI Protocol

MSI uses three cache states:

- **Modified (M):** Cache line is modified and exclusively held.
- **Shared (S):** Cache line is clean and may be present in multiple caches.
- **Invalid (I):** Cache line is not valid.

A write to a shared line requires an upgrade transaction to invalidate other copies.

### 3.4 MESI Protocol

MESI extends MSI by introducing the Exclusive (E) state.

- **Modified (M)**
- **Exclusive (E)**
- **Shared (S)**
- **Invalid (I)**

When a core loads a cache line that is not present in other caches, it can enter the Exclusive state.

A subsequent write changes the state from E to M without requiring a bus transaction.

### 3.5 MOESI Protocol

MOESI adds the Owned (O) state to MESI.

- **Modified (M)**
- **Owned (O)**
- **Exclusive (E)**
- **Shared (S)**
- **Invalid (I)**

The Owned state allows a cache to supply modified data directly to another cache without immediately writing the data back to main memory.

This reduces memory write-back traffic.

### 3.6 NUMA (Non-Uniform Memory Access)

NUMA is a memory architecture in which memory is divided between different nodes.

- **Local memory:** Memory attached to the same NUMA node as the executing processor.
- **Remote memory:** Memory attached to another NUMA node.

Local memory access is generally faster than remote memory access because remote access requires communication across the interconnect.

Linux supports NUMA memory placement through `numactl`.

Important options:

- `--cpunodebind`: Binds execution to a specified CPU node.
- `--membind`: Allocates memory on a specified NUMA node.

### 3.7 Performance and Scalability

Performance is evaluated using execution time.

Scalability describes how execution time changes as the number of threads increases.

The experiment compares:

- Adjacent versus padded counters.
- 1, 2 and 4 OpenMP threads.
- Local versus remote NUMA memory placement.
- Bus transactions generated by MSI, MESI and MOESI.

---

## 4. Execution Steps

### Step 1: Update the Package Index

```bash
# Update the Ubuntu package repository information
sudo apt update
```

### Step 2: Install Required Packages

```bash
# Install GCC, OpenMP development support, NUMA utilities,
# hardware topology tools and Python 3
sudo apt install build-essential numactl hwloc python3 -y
```

### Step 3: Verify the Compiler and OpenMP

```bash
# Display the installed GCC version
gcc --version

# Check whether GCC supports OpenMP
echo '#include <omp.h>' | gcc -E -fopenmp -xc - > /dev/null && echo OpenMP OK
```

### Step 4: Check Hardware and NUMA Topology

```bash
# Display the available NUMA nodes and their CPU assignments
numactl --hardware

# Display CPU, socket, core and NUMA node information
lscpu -e
```

### Step 5: Create the Experiment Directory

```bash
# Create a directory for the experiment
mkdir -p ~/cache_numa

# Move into the experiment directory
cd ~/cache_numa
```

### Step 6: Create the Cache Coherence Simulator

```bash
# Create the Python source file
nano coherence_sim.py

# Execute the MSI, MESI and MOESI simulation for 1000 iterations
python3 coherence_sim.py 1000
```

The simulator models two processor cores accessing counters using adjacent and padded layouts.

It records cache states, bus transactions, invalidations, write-backs and cache-to-cache transfers.

### Step 7: Create and Compile the False Sharing Program

```bash
# Create the false sharing C program
nano false_sharing.c

# Compile the program with OpenMP support and optimization
gcc -O2 false_sharing.c -fopenmp -o false_sharing
```

Execute the adjacent and padded configurations:

```bash
# Run the adjacent counter configuration using 2 threads
OMP_NUM_THREADS=2 ./false_sharing adjacent

# Run the padded counter configuration using 2 threads
OMP_NUM_THREADS=2 ./false_sharing padded
```

### Step 8: Create and Compile the NUMA Memory Sweep Program

```bash
# Create the NUMA memory sweep source file
nano numa_sweep.c

# Compile the program with OpenMP support
gcc -O2 numa_sweep.c -fopenmp -o numa_sweep
```

Execute local and remote memory configurations:

```bash
# Bind execution and memory allocation to NUMA node 0 (local)
OMP_NUM_THREADS=2 numactl --cpunodebind=0 --membind=0 ./numa_sweep 512

# Bind execution to node 0 and memory allocation to node 1 (remote)
OMP_NUM_THREADS=2 numactl --cpunodebind=0 --membind=1 ./numa_sweep 512
```

### Step 9: Create and Compile the Comparison Program

```bash
# Create the combined comparison benchmark
nano compare_numa.c

# Compile the benchmark
gcc -O2 compare_numa.c -fopenmp -o compare_numa
```

Run the comparison:

```bash
# Execute the benchmark using default memory placement
./compare_numa
```

### Step 10: Execute Local and Remote NUMA Comparisons

```bash
# Run the comparison with CPU and memory on NUMA node 0
numactl --cpunodebind=0 --membind=0 ./compare_numa

# Run the comparison with CPU on node 0 and memory on node 1
numactl --cpunodebind=0 --membind=1 ./compare_numa
```

### Step 11: Repeat the Experiments

```bash
# Repeat the adjacent configuration three times using 2 threads
for i in 1 2 3; do OMP_NUM_THREADS=2 ./false_sharing adjacent; done

# Repeat the padded configuration three times using 2 threads
for i in 1 2 3; do OMP_NUM_THREADS=2 ./false_sharing padded; done
```

For NUMA comparisons, execute each local and remote configuration three times and calculate the median execution time.

---

## 5. Experimental Results

### 5.1 Cache Coherence Protocol Simulation

The simulator was executed for **1000 iterations**, producing 4000 memory operations.

The following table contains the observed results.

| Layout | Protocol | Bus Transactions | BusRd | BusUpgr | Invalidations | Write-backs | C2C |
|---|---|---:|---:|---:|---:|---:|---:|
| Adjacent | MSI | 4000 | 2000 | 2000 | 1999 | 1999 | 0 |
| Adjacent | MESI | 3999 | 2000 | 1999 | 1999 | 1999 | 0 |
| Adjacent | MOESI | 3999 | 2000 | 1999 | 1999 | 0 | 3998 |
| Padded | MSI | 4 | 2 | 2 | 0 | 0 | 0 |
| Padded | MESI | 2 | 2 | 0 | 0 | 0 | 0 |
| Padded | MOESI | 2 | 2 | 0 | 0 | 0 | 0 |

<img width="1120" height="775" alt="coherence_protocols" src="https://github.com/user-attachments/assets/dd84f6df-046a-440c-89f5-b20f2bbfa713" />


**Observation:**

- Adjacent counters generate significantly more coherence traffic.
- MSI requires an upgrade transaction for private data.
- MESI reduces transactions through the Exclusive state.
- MOESI avoids forced write-backs by allowing cache-to-cache transfers.
- Padding reduces bus transactions from thousands to just 2–4.

### 5.2 False Sharing Experiment

The experiment used 100,000,000 total increments.

The following values were obtained from the comparison program.

| Layout | Threads | Final Count | Correctness | Time (s) |
|---|---:|---:|---|---:|
| Adjacent | 1 | 100000000 | Correct | 0.0236 |
| Padded | 1 | 100000000 | Correct | 0.0224 |
| Adjacent | 2 | 100000000 | Correct | 0.0148 |
| Padded | 2 | 100000000 | Correct | 0.0112 |
| Adjacent | 4 | 100000000 | Correct | 0.0095 |
| Padded | 4 | 100000000 | Correct | 0.0075 |

**Observation:**

- Both layouts produce the correct final count.
- The padded layout consistently records lower execution time.
- Increasing the number of threads reduces execution time in both configurations.
- Padding improves performance by reducing false sharing.

### 5.3 Repeated False Sharing Measurements

The two-thread false-sharing experiment was repeated three times.

| Run | Adjacent (s) | Padded (s) |
|---|---:|---:|
| 1 | 0.0182 | 0.0128 |
| 2 | 0.0148 | 0.0112 |
| 3 | 0.0134 | 0.0113 |
| **Median** | **0.0148** | **0.0113** |
<img width="1401" height="562" alt="fasle_sharing_and_sweep" src="https://github.com/user-attachments/assets/707776d2-6fd1-4a6b-a9ef-a171222595c5" />

The adjacent configuration takes approximately 1.31 times the padded execution time based on the median measurements.

### 5.4 NUMA Memory Sweep

The memory sweep was performed using:

- Buffer size: 512 MB
- Number of passes: 4
- Data access: One read per 64-byte cache line
- Number of threads: 1 and 2

#### Repeated Local and Remote Memory Measurements

The following results were obtained from the three repeated executions in the NUMA screenshot.

| Configuration | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median (s) |
|---|---:|---:|---:|---:|
| Local, 1 thread | 0.1322 | 0.1272 | 0.0999 | 0.1272 |
| Local, 2 threads | 0.1354 | 0.1175 | 0.0961 | 0.1175 |
| Remote, 1 thread | 0.1450 | 0.1278 | 0.1082 | 0.1278 |
| Remote, 2 threads | 0.1375 | 0.1204 | 0.0964 | 0.1204 |

All executions reported the same sum:

```text
sum = 33554432
```

**Observation:**

- Remote memory access records slightly higher median execution time than local memory access.
- The difference is relatively small in this virtualized environment.
- The experiment demonstrates how CPU and memory placement can influence memory access performance.

---

## 6. Performance Comparison

### 6.1 Adjacent vs Padded Counters

The performance ratio is calculated as:

> **False Sharing Ratio = Adjacent Execution Time ÷ Padded Execution Time**

Using the median values from the repeated two-thread experiment:

> **False Sharing Ratio = 0.0148 ÷ 0.0113 ≈ 1.31**

This indicates that the adjacent layout takes approximately 31% more execution time than the padded layout.

<img width="1436" height="797" alt="compare_numa" src="https://github.com/user-attachments/assets/93a99b51-3c5d-44a0-b9c7-4b20db281258" />

### 6.2 Local vs Remote NUMA Memory

The performance ratio is calculated as:

> **NUMA Ratio = Remote Execution Time ÷ Local Execution Time**

Using the median values:

| Threads | Local (s) | Remote (s) | Remote / Local |
|---|---:|---:|---:|
| 1 | 0.1272 | 0.1278 | 1.005 |
| 2 | 0.1175 | 0.1204 | 1.025 |

<img width="1409" height="619" alt="local_and_remote" src="https://github.com/user-attachments/assets/0c67a489-0a24-45b0-a21e-e9140fdbd79c" />

The remote-memory configuration shows approximately 0.5% higher execution time with one thread and 2.5% higher execution time with two threads.

### 6.3 Overall Comparison

| Experiment | Main Observation |
|---|---|
| MSI vs MESI | MESI reduces unnecessary upgrade transactions for private data. |
| MESI vs MOESI | MOESI avoids forced write-backs and uses cache-to-cache transfers. |
| Adjacent vs Padded | Padded counters reduce false-sharing overhead. |
| 1 vs 2 vs 4 threads | Execution time decreases as thread count increases in the measured counter benchmark. |
| Local vs Remote NUMA | Remote memory has slightly higher median execution time. |

---

## 7. Conclusion

This experiment demonstrates the importance of cache coherence and memory placement in multicore systems.

The protocol simulation shows that MSI, MESI and MOESI maintain cache consistency but differ in the number and type of coherence transactions. MESI reduces unnecessary upgrade transactions using the Exclusive state, while MOESI reduces memory write-back traffic through the Owned state.

The false-sharing experiment demonstrates that two independent counters stored in the same cache line generate unnecessary coherence traffic. Separating the counters using padding improves performance, with the two-thread repeated measurements showing a median execution time of 0.0148 seconds for adjacent counters and 0.0113 seconds for padded counters.

The NUMA experiment shows a small difference between local and remote memory access times in the virtual machine environment.

Overall, the experiment highlights that cache-line alignment, coherence protocol behavior, thread count and NUMA memory placement all influence parallel application performance and scalability.

## 8. Repository Structure


```text
Cache-Coherence-NUMA/
│
├── README.md
│
├── src/
│   ├── coherence_sim.py
│   ├── false_sharing.c
│   ├── numa_sweep.c
│   └── compare_numa.c
│
├── screenshots/
│   ├── installation_and_verify.jpeg
│   ├── check_hardware.jpeg
│   ├── coherence_protocols.jpeg
│   ├── fasle_sharing_and_sweep.jpeg
│   ├── compare_numa.jpeg
│   └── local_and_remote.jpeg
│
└── .gitignore
```

