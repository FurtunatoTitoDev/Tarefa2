Data Contract

This document defines the data contract for the SpaceX ETL pipeline.
It establishes expectations for schema, data types, nullability, and semantic rules, ensuring consistency and quality.

Global Rules and Definitions

Timezone: All date/time columns (e.g., \_utc) must be converted to the Europe/Lisbon timezone.

Unknown vs. Failure:

Unknown: Used for missing data that is not critical to the record (e.g., details missing for a successful launch). Can be filled with null or a default value depending on the field.

Failure: Indicates a negative or problematic state affecting the outcome (e.g., success=False for a launch).

SLAs (Service Level Agreements):

Completeness: Record completeness must exceed 99% after transformation. Records failing business rules are rejected and not counted toward this threshold.

Referential Integrity: Referential integrity between Fact, Dimension, and Bridge tables must be 100%. Any record without a valid corresponding primary key will be rejected.

### fact_launches

- **launch_id**

  - Type: string
  - Nullability: NOT NULL
  - Notes: Primary Key (UUID).

- **launch_date_utc**

  - Type: datetime
  - Nullability: NOT NULL
  - Notes: Must be in the past or present. Timezone: Europe/Lisbon.

- **flight_number**

  - Type: integer
  - Nullability: NOT NULL
  - Notes: Mission number. Must be positive.

- **success**

  - Type: boolean
  - Nullability: NULL
  - Notes: True=success, False=failure.

  ### dim_core

| Column        | Data Type | Nullability |
| ------------- | --------- | ----------- |
| core_id       | string    | NOT NULL    |
| serial        | string    | NOT NULL    |
| status        | string    | NULL        |
| block         | integer   | NULL        |
| reused        | boolean   | NOT NULL    |
| rtls_attempts | integer   | NULL        |
| asds_attempts | integer   | NULL        |

**Notes:**

- **status**: must be one of [active, inactive, retired, lost]
- **reused**: True if the core was reused
