### Design Decision Notes

This document records the significant design decisions made during the development of the SpaceX ETL pipeline, including alternatives that were considered and rejected.

## 1- Choice of Data Model

Decision: Use a star schema data model with a central fact table (fact_launches) and dimension tables (dim_rocket, dim_launchpad, etc.) for descriptive attributes. Bridge tables (bridge_launch_payload, bridge_launch_core) are used to resolve many-to-many relationships.

Rejected Alternatives:

Snowflake Model: Considered but rejected due to its complexity. The star schema is simpler and optimized for the nature of launch analysis, where most queries involve the central fact table.

Single (Denormalized) Table: Rejected as it would introduce data redundancy and complicate maintenance. For example, rocket information would be repeated in every launch row, wasting space and risking inconsistencies.

Graph Model: Rejected as overly complex for the project scope, which focuses on BI analysis rather than complex network relationships.

## 2- Idempotency and Caching Approach

Decision: Implement a simple cache based on the hash of the input file contents. For example, if the hash of spacex_launches.json has not changed since the last run, the pipeline can skip extraction and transformation of launch data.

Rejected Alternatives:

File Modification Timestamp: Considered but rejected as less reliable. A timestamp can change even if the file content does not, or content may change without updating the timestamp in certain circumstances. Content hashing is a stronger guarantee that the file has not changed.

Full Encryption: Considered but rejected as over-engineering. A cryptographic hash (e.g., SHA-256) is more than sufficient for detecting content changes and is computationally lighter than full encryption.

## 3- Handling of Missing and Null Data

Decision: The missing data policy is strictly defined in DATA_CONTRACT.md. Critical data (e.g., rocket_id) will be rejected if missing, while non-critical data (e.g., details) will be accepted as null. The distinction between Unknown and Failure is crucial for data quality.

Rejected Alternatives:

Data Imputation: Rejected. Filling missing values with mean, median, etc., could introduce bias into the analysis and is inappropriate for launch event data, where the absence of a value is itself meaningful.

Discarding Records with Any Null Value: Rejected. This approach would be too aggressive and lead to the loss of valuable data. Many fields in the SpaceX API are optional and do not indicate poor quality when null.
