"""
Módulo de orquestração do pipeline ETL.

Este arquivo gerencia o fluxo de trabalho completo, incluindo:
1. Leitura de arquivos JSON brutos.
2. Aplicação de flatteners e transformações.
3. Execução de portões de qualidade.
4. Geração de CSVs limpos e arquivos de rejeição.
5. Produção do relatório de qualidade final.
"""

import os
import json
from datetime import datetime
from typing import Dict, Any, List

from data_contracts import CONTRACTS, ASSIGNMENT_SIGNATURE
from flatteners import flatten_launch, flatten_rocket, flatten_launchpad, flatten_payload, flatten_core
from quality_gates import validate_schema, check_future_date, check_plausible_payload_mass, check_success_contradiction, detect_anomaly
from utils import load_json, write_csv, get_content_hash, read_content_hash_cache, write_content_hash_cache

# Constantes para caminhos de diretórios
DATA_PATH = "data"
CLEAN_PATH = os.path.join(DATA_PATH, "clean")
OUT_PATH = os.path.join(DATA_PATH, "out")
REJECTS_PATH = os.path.join(OUT_PATH, "rejects")
QUALITY_REPORT_PATH = os.path.join(OUT_PATH, "quality_report.json")
CACHE_FILE = os.path.join(OUT_PATH, "hash_cache.json")


def run_etl_pipeline(json_files: Dict[str, str]):
    """
    Executa o pipeline ETL completo.

    Args:
        json_files (Dict[str, str]): Dicionário com nomes das tabelas e
                                     caminhos para os arquivos JSON.
    """
    # Cache de hashes para idempotência
    previous_hashes = read_content_hash_cache(CACHE_FILE)
    current_hashes = {
        name: get_content_hash(path) for name, path in json_files.items()
    }
    
    # Verificar se algum arquivo foi modificado
    files_changed = any(
        previous_hashes.get(name) != current_hashes.get(name) 
        for name in current_hashes
    )
    
    if not files_changed and previous_hashes:
        print("Nenhum arquivo foi modificado. Pipeline não executado.")
        return
        
    write_content_hash_cache(CACHE_FILE, current_hashes)

    # Dicionários para armazenar dados processados e rejeitados
    clean_data: Dict[str, List[Dict[str, Any]]] = {}
    reject_data: Dict[str, List[Dict[str, Any]]] = {}
    quality_report = {
        "timestamp": datetime.now().isoformat(),
        "assignment_signature": ASSIGNMENT_SIGNATURE,
        "summary": {},
        "anomalies": {},
    }

    # ----- ETAPA DE EXTRAÇÃO (Carregamento) -----
    print("Extraindo e processando dados brutos...")
    raw_data: Dict[str, Any] = {}
    for name, path in json_files.items():
        raw_data[name] = load_json(path)

    # ----- ETAPA DE TRANSFORMAÇÃO E QUALIDADE -----
    
    # Processa 'cores'
    cores = [flatten_core(c) for c in raw_data.get("cores", [])]
    clean_data["dim_core"] = []
    reject_data["dim_core"] = []
    core_ids = {c['core_id'] for c in cores if validate_schema(c, CONTRACTS["dim_core"], reject_data["dim_core"], 'dim_core')}
    clean_data["dim_core"] = [c for c in cores if c['core_id'] in core_ids]
    
    # Processa 'rockets'
    rockets = [flatten_rocket(r) for r in raw_data.get("rockets", [])]
    clean_data["dim_rocket"] = []
    reject_data["dim_rocket"] = []
    rocket_ids = {r['rocket_id'] for r in rockets if validate_schema(r, CONTRACTS["dim_rocket"], reject_data["dim_rocket"], 'dim_rocket')}
    clean_data["dim_rocket"] = [r for r in rockets if r['rocket_id'] in rocket_ids]
    
    # Processa 'launchpads'
    launchpads = [flatten_launchpad(lp) for lp in raw_data.get("launchpads", [])]
    clean_data["dim_launchpad"] = []
    reject_data["dim_launchpad"] = []
    launchpad_ids = {lp['launchpad_id'] for lp in launchpads if validate_schema(lp, CONTRACTS["dim_launchpad"], reject_data["dim_launchpad"], 'dim_launchpad')}
    clean_data["dim_launchpad"] = [lp for lp in launchpads if lp['launchpad_id'] in launchpad_ids]
    
    # Extrai payloads a partir de launches - CORREÇÃO CRÍTICA
    all_payloads = []
    for launch in raw_data.get("launches", []):
        for payload in launch.get("payloads", []):
            # Busca dados completos do payload no arquivo de payloads
            payload_data = next((p for p in raw_data.get("payloads", []) if p.get("id") == payload), None)
            if payload_data:
                all_payloads.append(payload_data)
    
    payloads = [flatten_payload(p) for p in all_payloads]
    clean_data["dim_payload"] = []
    reject_data["dim_payload"] = []
    payload_ids = set()
    for p in payloads:
        if validate_schema(p, CONTRACTS["dim_payload"], reject_data["dim_payload"], 'dim_payload') and \
           check_plausible_payload_mass(p, reject_data["dim_payload"], 'dim_payload'):
            payload_ids.add(p['payload_id'])
            
    clean_data["dim_payload"] = [p for p in payloads if p['payload_id'] in payload_ids]
    
    # Coletar landpad_ids válidos para integridade referencial
    # Assumindo que landpads são um subset de launchpads ou vêm de outro endpoint
    landpad_ids = launchpad_ids  # Simplificação - em produção seria um endpoint separado
    
    # Processa 'launches' e tabelas de ponte
    clean_data["fact_launches"] = []
    reject_data["fact_launches"] = []
    clean_data["bridge_launch_payload"] = []
    clean_data["bridge_launch_core"] = []
    
    for launch in raw_data.get("launches", []):
        flat_launch = flatten_launch(launch)
        
        # Validação de schema primeiro
        if not validate_schema(flat_launch, CONTRACTS["fact_launches"], reject_data["fact_launches"], 'fact_launches'):
            continue
        
        # Validação de regras de negócio
        rejection_reason = None
        if not check_future_date(flat_launch, reject_data["fact_launches"], 'fact_launches'):
            continue
        elif not check_success_contradiction(launch, reject_data["fact_launches"], 'fact_launches'):
            continue
        
        # Validação de integridade referencial
        if (flat_launch["rocket_id"] not in rocket_ids or 
            flat_launch["launchpad_id"] not in launchpad_ids):
            reject_data["fact_launches"].append({**flat_launch, 'rejection_reason': 'chaves estrangeiras inválidas'})
            continue
            
        clean_data["fact_launches"].append(flat_launch)
        
        # Popula tabelas de ponte
        for payload_id in launch.get("payloads", []):
            if payload_id in payload_ids:
                clean_data["bridge_launch_payload"].append({
                    "launch_id": flat_launch["launch_id"],
                    "payload_id": payload_id
                })
        
        for core_link in launch.get("cores", []):
            core_id = core_link.get("core")
            if core_id in core_ids:
                landpad_id = core_link.get("landpad")
                # Validação de integridade referencial para landpad_id
                if landpad_id and landpad_id not in landpad_ids:
                    continue  # Pula core com landpad inválido
                    
                clean_data["bridge_launch_core"].append({
                    "launch_id": flat_launch["launch_id"],
                    "core_id": core_id,
                    "landing_attempt": core_link.get("landing_attempt"),
                    "landing_success": core_link.get("landing_success"),
                    "landing_type": core_link.get("landing_type"),
                    "landpad_id": landpad_id
                })
    
    # Detecção de anomalias
    anomalies = detect_anomaly(clean_data["fact_launches"])
    quality_report["anomalies"] = anomalies

    # ----- ETAPA DE CARREGAMENTO (Load) -----
    print("Carregando dados limpos e rejeitados...")
    for table_name, data in clean_data.items():
        if data:
            write_csv(data, os.path.join(CLEAN_PATH, f"{table_name}.csv"))
            
    for table_name, data in reject_data.items():
        if data:
            write_csv(data, os.path.join(REJECTS_PATH, f"{table_name}_rejects.csv"))
            
    # Geração do relatório de qualidade
    quality_report["summary"] = {
        name: {
            "total_records": len(clean_data.get(name, [])) + len(reject_data.get(name, [])),
            "clean_records": len(clean_data.get(name, [])),
            "rejected_records": len(reject_data.get(name, [])),
            "rejection_rate": (
                len(reject_data.get(name, [])) / (len(clean_data.get(name, [])) + len(reject_data.get(name, [])))
                if (len(clean_data.get(name, [])) + len(reject_data.get(name, []))) > 0
                else 0
            )
        }
        for name in clean_data.keys()
    }
    
    with open(QUALITY_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=4)
    
    print("Pipeline ETL executado com sucesso!")