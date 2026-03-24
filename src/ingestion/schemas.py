"""
PySpark schemas for Alibaba PAI GPU Trace v2020 tables.

Each schema matches the corresponding .header file in data/.
All schemas use nullable=True since the raw data contains missing values.

Column types:
  - Identifiers (job_name, inst_id, user, machine, etc.) → StringType
  - Timestamps (start_time, end_time) → DoubleType (unix seconds, anonymized)
  - Counts (inst_num) → FloatType (stored as float in the CSV)
  - Resource requests (plan_cpu, plan_mem, plan_gpu) → FloatType
  - Resource usage (cpu_usage, gpu_wrk_util, avg_mem, etc.) → FloatType
  - Capacities (cap_cpu, cap_mem, cap_gpu) → FloatType
"""

from pyspark.sql.types import StructType, StructField, StringType, FloatType, DoubleType

# ─────────────────────────────────────────────
# pai_job_table.csv
# Header: job_name, inst_id, user, status, start_time, end_time
# ─────────────────────────────────────────────
JOB_SCHEMA = StructType([
    StructField("job_name", StringType(), True),
    StructField("inst_id", StringType(), True),       # treat as job_id
    StructField("user", StringType(), True),
    StructField("status", StringType(), True),         # Running, Terminated, Failed, Waiting
    StructField("start_time", DoubleType(), True),     # anonymized unix seconds
    StructField("end_time", DoubleType(), True),       # null for Running/some Failed jobs
])

# ─────────────────────────────────────────────
# pai_task_table.csv
# Header: job_name, task_name, inst_num, status, start_time, end_time,
#         plan_cpu, plan_mem, plan_gpu, gpu_type
# ─────────────────────────────────────────────
TASK_SCHEMA = StructType([
    StructField("job_name", StringType(), True),
    StructField("task_name", StringType(), True),      # role: ps, worker, evaluator, etc.
    StructField("inst_num", FloatType(), True),        # number of instances for this task
    StructField("status", StringType(), True),
    StructField("start_time", DoubleType(), True),
    StructField("end_time", DoubleType(), True),
    StructField("plan_cpu", FloatType(), True),        # CPU cores in % (600.0 = 6 vCPUs)
    StructField("plan_mem", FloatType(), True),        # memory in GB
    StructField("plan_gpu", FloatType(), True),        # GPU in % (100.0 = 1 full GPU)
    StructField("gpu_type", StringType(), True),       # V100, P100, T4, MISC, etc.
])

# ─────────────────────────────────────────────
# pai_instance_table.csv
# Header: job_name, task_name, inst_name, worker_name, inst_id,
#         status, start_time, end_time, machine
# ─────────────────────────────────────────────
INSTANCE_SCHEMA = StructType([
    StructField("job_name", StringType(), True),
    StructField("task_name", StringType(), True),
    StructField("inst_name", StringType(), True),
    StructField("worker_name", StringType(), True),    # unique instance identifier
    StructField("inst_id", StringType(), True),        # same as job_id in pai_job_table
    StructField("status", StringType(), True),
    StructField("start_time", DoubleType(), True),
    StructField("end_time", DoubleType(), True),
    StructField("machine", StringType(), True),        # physical machine ID
])

# ─────────────────────────────────────────────
# pai_sensor_table.csv
# Header: job_name, task_name, worker_name, inst_id, machine, gpu_name,
#         cpu_usage, gpu_wrk_util, avg_mem, max_mem, avg_gpu_wrk_mem,
#         max_gpu_wrk_mem, read, write, read_count, write_count
# ─────────────────────────────────────────────
SENSOR_SCHEMA = StructType([
    StructField("job_name", StringType(), True),
    StructField("task_name", StringType(), True),
    StructField("worker_name", StringType(), True),
    StructField("inst_id", StringType(), True),
    StructField("machine", StringType(), True),
    StructField("gpu_name", StringType(), True),
    StructField("cpu_usage", FloatType(), True),       # CPU cores used in %
    StructField("gpu_wrk_util", FloatType(), True),    # GPU utilization %
    StructField("avg_mem", FloatType(), True),         # avg main memory used (GB)
    StructField("max_mem", FloatType(), True),         # max main memory used (GB)
    StructField("avg_gpu_wrk_mem", FloatType(), True), # avg GPU memory used (GB)
    StructField("max_gpu_wrk_mem", FloatType(), True), # max GPU memory used (GB)
    StructField("read", FloatType(), True),            # disk read
    StructField("write", FloatType(), True),           # disk write
    StructField("read_count", FloatType(), True),      # read operation count
    StructField("write_count", FloatType(), True),     # write operation count
])

# ─────────────────────────────────────────────
# pai_machine_spec.csv
# Header: machine, gpu_type, cap_cpu, cap_mem, cap_gpu
# ─────────────────────────────────────────────
MACHINE_SCHEMA = StructType([
    StructField("machine", StringType(), True),
    StructField("gpu_type", StringType(), True),
    StructField("cap_cpu", FloatType(), True),         # total CPU capacity
    StructField("cap_mem", FloatType(), True),         # total memory capacity (GB)
    StructField("cap_gpu", FloatType(), True),         # total GPU capacity
])

# ─────────────────────────────────────────────
# Lookup: table name → schema
# Used by loader.py to map config table names to schemas
# ─────────────────────────────────────────────
TABLE_SCHEMAS = {
    "job": JOB_SCHEMA,
    "task": TASK_SCHEMA,
    "instance": INSTANCE_SCHEMA,
    "sensor": SENSOR_SCHEMA,
    "machine": MACHINE_SCHEMA,
}