This project implements a reproducible and idempotent ETL (Extract, Transform, Load) pipeline for SpaceX launch data, using JSON files from its v4 API. The goal is to build a star schema data model, ensuring data quality and integrity for future analyses.

+------------------+
| JSON Files |
| (Raw Data) |
| launches, rockets|
| launchpads, cores|
| payloads |
+------------------+
|
v
+--------------------------+
| Extraction Stage |
| (Load Raw Data) |
+--------------------------+
|
v
+--------------------------+
| Flatteners & Transform |
| - Normalize JSON |
| - Flatten nested fields |
| - Prepare for validation |
+--------------------------+
|
v
+--------------------------+
| Schema & Type Validators |
| - Ensure correct types |
| - Enforce nullability |
+--------------------------+
|
v
+--------------------------+
| Quality Gates |
| - Business rules checks |
| - Plausibility & integrity|
+--------------------------+
|
v
+--------------------------+
| Clean Data (CSV) |
| - fact_launches |
| - dim_rocket |
| - dim_launchpad |
| - dim_payload |
| - dim_core |
| - bridge_launch_payload |
| - bridge_launch_core |
+--------------------------+
|
v
+--------------------------+
| Rejected Records (CSV) |
| - Stored separately |
+--------------------------+
|
v
+--------------------------+
| Quality Report |
| - Summary & anomalies |
| - data/out/quality_report|
+--------------------------+

![Pipeline Diagram](./nne.png)
