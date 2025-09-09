"""
Módulo que define os contratos de dados como um dicionário Python.

Isso permite que os contratos sejam usados para validação de esquema
e tipos de forma programática dentro do pipeline.
"""

from typing import Dict, Any, List

# Assinatura de atribuição necessária para o relatório de qualidade
ASSIGNMENT_SIGNATURE = "SPX-ETL-2025-IdrA"

CONTRACTS: Dict[str, Dict[str, Any]] = {
    "fact_launches": {
        "schema": {
            "launch_id": {"type": "string", "nullable": False},
            "launch_date_utc": {"type": "datetime", "nullable": False},
            "flight_number": {"type": "integer", "nullable": False},
            "success": {"type": "boolean", "nullable": True},
            "static_fire_date_utc": {"type": "datetime", "nullable": True},
            "rocket_id": {"type": "string", "nullable": False},
            "launchpad_id": {"type": "string", "nullable": False},
            "details": {"type": "string", "nullable": True},
            "failure_reason": {"type": "string", "nullable": True},
            "upcoming": {"type": "boolean", "nullable": False},
        },
        "semantic_rules": [
            "launch_date_utc não deve estar no futuro",
            "se `success` for False, `failure_reason` deve ser não nulo",
            "flight_number deve ser positivo",
            "rocket_id deve existir em dim_rocket",
            "launchpad_id deve existir em dim_launchpad"
        ],
        "completeness_threshold": 0.95  # 95% dos registros devem ter campos obrigatórios
    },
    "dim_rocket": {
        "schema": {
            "rocket_id": {"type": "string", "nullable": False},
            "name": {"type": "string", "nullable": False},
            "type": {"type": "string", "nullable": True},
            "engine_count": {"type": "integer", "nullable": False, "min": 1, "max": 50},
            "mass_kg": {"type": "number", "nullable": True, "min": 0},
            "cost_per_launch_usd": {"type": "integer", "nullable": True, "min": 0},
        },
        "completeness_threshold": 0.90
    },
    "dim_launchpad": {
        "schema": {
            "launchpad_id": {"type": "string", "nullable": False},
            "name": {"type": "string", "nullable": True},
            "full_name": {"type": "string", "nullable": True},
            "latitude": {"type": "number", "nullable": True, "min": -90, "max": 90},
            "longitude": {"type": "number", "nullable": True, "min": -180, "max": 180},
            "locality": {"type": "string", "nullable": True},
            "region": {"type": "string", "nullable": True},
            "timezone": {"type": "string", "nullable": True},
            "status": {"type": "string", "nullable": True, 
                      "enum": ["active", "inactive", "retired", "under construction"]},
        },
        "completeness_threshold": 0.85
    },
    "dim_payload": {
        "schema": {
            "payload_id": {"type": "string", "nullable": False},
            "name": {"type": "string", "nullable": True},
            "type": {"type": "string", "nullable": True},
            "mass_kg": {"type": "number", "nullable": True, "min": 0, "max": 100000},
            "nationality": {"type": "string", "nullable": True},
            "manufacturer": {"type": "string", "nullable": True},
            "regime": {"type": "string", "nullable": True},
        },
        "semantic_rules": [
            "mass_kg deve ser não-negativa quando presente",
            "mass_kg não deve exceder 100000 kg (limite físico plausível)"
        ],
        "completeness_threshold": 0.80
    },
    "dim_core": {
        "schema": {
            "core_id": {"type": "string", "nullable": False},
            "serial": {"type": "string", "nullable": False},
            "status": {"type": "string", "nullable": True, 
                      "enum": ["active", "inactive", "unknown", "expended", "lost"]},
            "block": {"type": "integer", "nullable": True, "min": 1, "max": 10},
            "reused": {"type": "boolean", "nullable": False},
            "rtls_attempts": {"type": "integer", "nullable": True, "min": 0},
            "asds_attempts": {"type": "integer", "nullable": True, "min": 0},
        },
        "completeness_threshold": 0.90
    },
    "bridge_launch_payload": {
        "schema": {
            "launch_id": {"type": "string", "nullable": False},
            "payload_id": {"type": "string", "nullable": False},
        },
        "semantic_rules": [
            "launch_id deve existir em fact_launches",
            "payload_id deve existir em dim_payload"
        ],
        "completeness_threshold": 1.0  # Bridge tables devem ter 100% completude
    },
    "bridge_launch_core": {
        "schema": {
            "launch_id": {"type": "string", "nullable": False},
            "core_id": {"type": "string", "nullable": False},
            "landing_attempt": {"type": "boolean", "nullable": True},
            "landing_success": {"type": "boolean", "nullable": True},
            "landing_type": {"type": "string", "nullable": True,
                           "enum": ["RTLS", "ASDS", "Ocean", "Unknown"]},
            "landpad_id": {"type": "string", "nullable": True},
        },
        "semantic_rules": [
            "launch_id deve existir em fact_launches",
            "core_id deve existir em dim_core",
            "se landing_attempt=True, landing_success deve ser não nulo",
            "se landing_success=True, landing_type deve ser não nulo"
        ],
        "completeness_threshold": 1.0
    }
}

# Definições para valores especiais
SPECIAL_VALUES = {
    "Unknown": "Valor desconhecido ou não informado",
    "Failure": "Falha confirmada na operação",
    "NULL_MEANINGS": {
        "payload_mass_kg": "Payload sem massa conhecida ou missão de teste",
        "static_fire_date_utc": "Teste estático não realizado ou não divulgado",
        "failure_reason": "Lançamento bem-sucedido ou razão não divulgada"
    }
}

# Política de Timezone
TIMEZONE_POLICY = {
    "standard": "Europe/Lisbon",
    "description": "Todos os timestamps devem ser convertidos para Europe/Lisbon",
    "format": "ISO 8601 com timezone offset"
}

# SLAs de Qualidade
QUALITY_SLAS = {
    "overall_completeness": 0.90,  # 90% dos dados devem passar nas validações
    "referential_integrity": 1.0,  # 100% das FKs devem ser válidas
    "anomaly_threshold": 0.05,     # Máximo 5% de anomalias detectadas
    "processing_time_max": 300     # Máximo 5 minutos de processamento
}