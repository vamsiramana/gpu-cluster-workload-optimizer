"""Feature engineering for GPU cluster traces — all PySpark operations.

Produces one row per job with submission features, runtime features,
derived features, and the is_failed target variable.
"""

import os
from pyspark.sql import DataFrame
import pyspark.sql.functions as F


def _safe_div(numerator, denominator):
    """Safe division returning 0.0 when denominator is 0 or null."""
    return F.when(
        (F.col(denominator) != 0) & F.col(denominator).isNotNull(),
        F.col(numerator) / F.col(denominator),
    ).otherwise(0.0)


def _build_job_base(job_df: DataFrame) -> DataFrame:
    """Filter completed jobs and compute base features.

    Keeps only Terminated (success) and Failed jobs.
    Computes: is_failed, job_duration_sec, submit_hour, submit_day_of_week.
    """
    df = job_df.filter(F.col("status").isin("Terminated", "Failed"))

    # Filter out jobs with null end_time (shouldn't exist after status filter, but safety)
    df = df.filter(F.col("end_time").isNotNull() & F.col("start_time").isNotNull())

    df = df.withColumn(
        "is_failed", F.when(F.col("status") == "Failed", 1).otherwise(0)
    ).withColumn("job_duration_sec", F.col("end_time") - F.col("start_time"))

    # Temporal features from start_time (seconds with privacy offset, UTC+8)
    ts_col = F.from_unixtime(F.col("start_time"), "yyyy-MM-dd HH:mm:ss")
    df = df.withColumn(
        "submit_hour",
        F.hour(ts_col).cast("int"),
    ).withColumn(
        "submit_day_of_week", F.dayofweek(ts_col).cast("int")
    )  # Decision Trees can handle numeric hour directly as they split on frequency. If using distance based models, consider sine/cosine encoding for cyclicity.

    return df.select(
        "job_name", "is_failed", "job_duration_sec", "submit_hour", "submit_day_of_week"
    )


def _build_task_aggregates(task_df: DataFrame, gpu_types: list[str]) -> DataFrame:
    """Aggregate task-level features per job.

    Produces: resource sums/maxes, task counts, has_ps, gpu_type flags,
    is_distributed, is_high_gpu.
    """
    agg_exprs = [
        F.sum("plan_cpu").alias("total_plan_cpu"),
        F.sum("plan_mem").alias("total_plan_mem"),
        F.sum(F.coalesce(F.col("plan_gpu"), F.lit(0.0))).alias("total_plan_gpu"),
        F.max("plan_cpu").alias("max_task_cpu"),
        F.max(F.coalesce(F.col("plan_gpu"), F.lit(0.0))).alias("max_task_gpu"),
        F.max("plan_mem").alias("max_task_mem"),
        F.sum("inst_num").alias("total_instances_requested"),
        F.count("task_name").alias("num_tasks"),
        F.countDistinct("task_name").alias("num_task_roles"),
        F.max(F.when(F.col("task_name") == "ps", 1).otherwise(0)).alias("has_ps"),
    ]

    # GPU type one-hot flags — exact match per type
    for gpu_t in gpu_types:
        agg_exprs.append(
            F.max(F.when(F.col("gpu_type") == gpu_t, 1).otherwise(0)).alias(
                f"gpu_type_{gpu_t}"
            )
        )

    df = task_df.groupBy("job_name").agg(*agg_exprs)

    # Derived submission features
    df = df.withColumn(
        "is_distributed", F.when(F.col("num_tasks") > 1, 1).otherwise(0)
    ).withColumn(
        "is_high_gpu",
        F.when(F.col("total_plan_gpu") >= 100.0, 1).otherwise(
            0
        ),  # TODO: Tune threshold based on GPU counts in data EDA
    )

    return df


def _build_sensor_aggregates(sensor_df: DataFrame) -> DataFrame:
    """Aggregate sensor metrics per job.

    Each sensor row is already an instance-lifetime average.
    Grouping by job_name computes cross-instance statistics.
    """
    return sensor_df.groupBy("job_name").agg(
        F.avg("cpu_usage").alias("avg_cpu_usage"),
        F.max("cpu_usage").alias("max_cpu_usage"),
        F.stddev("cpu_usage").alias("std_cpu_usage"),
        F.avg("gpu_wrk_util").alias("avg_gpu_util"),
        F.max("gpu_wrk_util").alias("max_gpu_util"),
        F.stddev("gpu_wrk_util").alias("std_gpu_util"),
        F.avg("avg_mem").alias("avg_mem_usage"),
        F.max("max_mem").alias("max_mem_usage"),
        F.avg("avg_gpu_wrk_mem").alias("avg_gpu_mem_usage"),
        F.max("max_gpu_wrk_mem").alias("max_gpu_mem_usage"),
        F.avg("read").alias("avg_read_io"),
        F.avg("write").alias("avg_write_io"),
        F.countDistinct("worker_name").alias(
            "num_workers_observed"
        ),  # observed number of unique workers with sensor data (should be <= num_instances_actual from instance table)
    )


def _build_instance_aggregates(instance_df: DataFrame) -> DataFrame:
    """Aggregate instance-level counts per job."""
    return instance_df.groupBy("job_name").agg(
        F.countDistinct("worker_name").alias(
            "num_instances_actual"
        ),  # =num_workers_requested. From task table may differ from num_instances_actual due to early failures or stragglers, so we use the instance table count as the actual number of instances that ran.
        F.countDistinct("machine").alias(
            "num_machines_used"
        ),  # Two instances on same machine count as 1, which captures potential contention better than num_instances_actual alone.
    )


def _add_derived_features(df: DataFrame) -> DataFrame:
    """Compute derived ratio and gap features after joining all tables."""
    df = (
        df.withColumn(
            "cpu_utilization_ratio", _safe_div("avg_cpu_usage", "total_plan_cpu")
        )
        .withColumn(
            "gpu_utilization_ratio", _safe_div("avg_gpu_util", "total_plan_gpu")
        )
        .withColumn(
            "mem_utilization_ratio", _safe_div("avg_mem_usage", "total_plan_mem")
        )
        .withColumn(
            "gpu_mem_usage_ratio", _safe_div("avg_gpu_mem_usage", "max_gpu_mem_usage")
        )
        .withColumn(
            "instance_fulfillment_ratio",
            _safe_div("num_instances_actual", "total_instances_requested"),
        )
        .withColumn(
            "cpu_gap",
            F.col("total_plan_cpu") - F.col("avg_cpu_usage"), # Propogate if either is null to indicate missing data rather than zero gap.
        )
        .withColumn(
            "gpu_gap",
            F.col("total_plan_gpu") - F.col("avg_gpu_util"),
        )
        .withColumn("log_duration", F.log1p(F.col("job_duration_sec")))
    )
    return df


def build_job_features(tables: dict[str, DataFrame], config: dict) -> DataFrame:
    """Build the complete feature matrix — one row per completed job.

    Args:
        tables: dict of PySpark DataFrames keyed by table name.
        config: parsed config.yaml dict.

    Returns:
        PySpark DataFrame with all features and is_failed target.
    """
    gpu_types = config["features"]["gpu_types"]

    job_base = _build_job_base(tables["job"])

    task_agg = _build_task_aggregates(tables["task"], gpu_types)

    sensor_agg = _build_sensor_aggregates(tables["sensor"])

    instance_agg = _build_instance_aggregates(tables["instance"])

    # left join all onto job base. Jobs with missing task/sensor/instance data will have nulls in those features. Missing left join -> missing status.
    df = (
        job_base.join(task_agg, on="job_name", how="left")
        .join(sensor_agg, on="job_name", how="left")
        .join(instance_agg, on="job_name", how="left")
    )

    df = _add_derived_features(df)

    return df


def save_features(df: DataFrame, config: dict) -> None:
    """Save the feature DataFrame to parquet and a sample CSV."""
    parquet_path = config["data"]["parquet"]
    sample_path = config["data"]["sample_csv"]

    # Ensure output directories exist
    os.makedirs(os.path.dirname(parquet_path), exist_ok=True)

    df.write.mode("overwrite").parquet(parquet_path)
    print(f"Saved features to {parquet_path}")

    # Save a small sample as CSV for quick inspection
    sample = df.limit(1000).toPandas()
    sample.to_csv(sample_path, index=False)
    print(f"Saved sample CSV ({len(sample)} rows) to {sample_path}")
