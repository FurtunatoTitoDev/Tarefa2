"""
Módulo de utilidades para o pipeline.

Contém funções auxiliares para:
- Gerenciamento de diretórios.
- Leitura e escrita de arquivos JSON/CSV.
- Criação de hashes de conteúdo para idempotência.
- Funções auxiliares para análises estatísticas.
"""

import os
import json
import csv
import hashlib
import re
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from math import sqrt

def setup_directories():
    """Cria a estrutura de diretórios necessária para o projeto."""
    paths = [
        os.path.join("data", "raw"),
        os.path.join("data", "clean"),
        os.path.join("data", "out", "rejects"),
        os.path.join("analysis"),  # Para notebooks
        os.path.join("docs"),      # Para documentação
    ]
    for path in paths:
        os.makedirs(path, exist_ok=True)
        print(f"Diretório criado/verificado: {path}")

def load_json(file_path: str) -> List[Dict[str, Any]]:
    """
    Carrega dados de um arquivo JSON com tratamento robusto de erros.
    
    Args:
        file_path (str): Caminho para o arquivo JSON
        
    Returns:
        List[Dict[str, Any]]: Lista de dicionários ou lista vazia em caso de erro
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            print(f"Arquivo carregado: {file_path} ({len(data) if isinstance(data, list) else 'objeto'} registros)")
            return data
    except FileNotFoundError:
        print(f"ERRO: Arquivo não encontrado em {file_path}")
        return []
    except json.JSONDecodeError as e:
        print(f"ERRO: Arquivo JSON inválido em {file_path}: {e}")
        return []
    except Exception as e:
        print(f"ERRO: Falha ao carregar {file_path}: {e}")
        return []

def write_csv(data: List[Dict[str, Any]], file_path: str, delimiter: str = ","):
    """
    Escreve uma lista de dicionários em um arquivo CSV.
    
    Args:
        data: Lista de dicionários para escrever
        file_path: Caminho do arquivo de saída
        delimiter: Delimitador CSV (padrão: vírgula)
    """
    if not data:
        print(f"Aviso: Nenhum dado para escrever em {file_path}")
        return

    try:
        # Garantir que o diretório existe
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            fieldnames = data[0].keys()
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
            writer.writeheader()
            writer.writerows(data)
        print(f"Dados salvos: {file_path} ({len(data)} registros)")
    except IOError as e:
        print(f"ERRO ao escrever CSV em {file_path}: {e}")
    except Exception as e:
        print(f"ERRO inesperado ao escrever CSV em {file_path}: {e}")

def get_content_hash(file_path: str) -> str:
    """
    Calcula o hash SHA-256 do conteúdo de um arquivo.
    
    Args:
        file_path: Caminho do arquivo
        
    Returns:
        str: Hash SHA-256 em hexadecimal ou string vazia se arquivo não existe
    """
    if not os.path.exists(file_path):
        return ""
    
    hasher = hashlib.sha256()
    try:
        with open(file_path, "rb") as f:
            while chunk := f.read(8192):
                hasher.update(chunk)
        return hasher.hexdigest()
    except Exception as e:
        print(f"ERRO ao calcular hash de {file_path}: {e}")
        return ""

def read_content_hash_cache(cache_file: str) -> Dict[str, str]:
    """
    Lê o cache de hashes de um arquivo JSON.
    
    Args:
        cache_file: Caminho do arquivo de cache
        
    Returns:
        Dict[str, str]: Dicionário com hashes ou vazio se não existe/erro
    """
    if not os.path.exists(cache_file):
        return {}
    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"Aviso: Cache de hash corrompido, será recriado: {e}")
        return {}

def write_content_hash_cache(cache_file: str, hashes: Dict[str, str]):
    """
    Escreve o cache de hashes em um arquivo JSON.
    
    Args:
        cache_file: Caminho do arquivo de cache
        hashes: Dicionário com hashes para salvar
    """
    try:
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(hashes, f, indent=4)
    except Exception as e:
        print(f"ERRO ao escrever cache de hash: {e}")

def derive_rocket_family(rocket_name: str) -> str:
    """
    Deriva a família do foguete usando regex patterns.
    
    Args:
        rocket_name: Nome do foguete
        
    Returns:
        str: Família do foguete identificada
    """
    if not rocket_name:
        return "Unknown"
    
    # Patterns para identificar famílias
    patterns = {
        "Falcon 1": r"^Falcon\s*1",
        "Falcon 9": r"^Falcon\s*9",
        "Falcon Heavy": r"^Falcon\s*Heavy",
        "Starship": r"^(Starship|SN\d+)",
        "Dragon": r"^Dragon",
        "Atlas": r"^Atlas",
        "Delta": r"^Delta",
        "Antares": r"^Antares"
    }
    
    rocket_name_upper = rocket_name.upper()
    
    for family, pattern in patterns.items():
        if re.search(pattern, rocket_name_upper, re.IGNORECASE):
            return family
    
    # Se não encontrou padrão específico, tenta extrair primeira palavra
    first_word = rocket_name.split()[0] if rocket_name.split() else "Unknown"
    return first_word

def wilson_confidence_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """
    Calcula intervalo de confiança Wilson para proporções.
    
    Args:
        successes: Número de sucessos
        total: Total de tentativas
        confidence: Nível de confiança (padrão: 0.95 para 95%)
        
    Returns:
        Tuple[float, float]: (limite_inferior, limite_superior)
    """
    if total == 0:
        return (0.0, 0.0)
    
    # Z-score para o nível de confiança
    z_scores = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
    z = z_scores.get(confidence, 1.96)  # Default para 95%
    
    p = successes / total
    n = total
    
    # Fórmula de Wilson
    denominator = 1 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denominator
    margin = (z * sqrt(p * (1 - p) / n + (z**2) / (4 * n**2))) / denominator
    
    lower = max(0, center - margin)
    upper = min(1, center + margin)
    
    return (lower, upper)

def normal_approximation_confidence_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """
    Calcula intervalo de confiança usando aproximação normal.
    
    Args:
        successes: Número de sucessos
        total: Total de tentativas
        confidence: Nível de confiança
        
    Returns:
        Tuple[float, float]: (limite_inferior, limite_superior)
    """
    if total == 0:
        return (0.0, 0.0)
    
    z_scores = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
    z = z_scores.get(confidence, 1.96)
    
    p = successes / total
    se = sqrt(p * (1 - p) / total)
    margin = z * se
    
    lower = max(0, p - margin)
    upper = min(1, p + margin)
    
    return (lower, upper)

def calculate_completeness_rate(data: List[Dict[str, Any]], required_fields: List[str]) -> float:
    """
    Calcula taxa de completude para campos obrigatórios.
    
    Args:
        data: Lista de registros
        required_fields: Lista de campos obrigatórios
        
    Returns:
        float: Taxa de completude (0.0 a 1.0)
    """
    if not data or not required_fields:
        return 0.0
    
    total_fields = len(data) * len(required_fields)
    complete_fields = 0
    
    for record in data:
        for field in required_fields:
            if field in record and record[field] is not None and record[field] != "":
                complete_fields += 1
    
    return complete_fields / total_fields if total_fields > 0 else 0.0

def validate_referential_integrity(child_table: List[Dict[str, Any]], 
                                 parent_table: List[Dict[str, Any]], 
                                 child_fk: str, 
                                 parent_pk: str) -> List[Dict[str, Any]]:
    """
    Valida integridade referencial entre tabelas.
    
    Args:
        child_table: Tabela filha
        parent_table: Tabela pai
        child_fk: Campo chave estrangeira na tabela filha
        parent_pk: Campo chave primária na tabela pai
        
    Returns:
        List[Dict[str, Any]]: Lista de registros órfãos (violações)
    """
    parent_keys = {record.get(parent_pk) for record in parent_table if record.get(parent_pk)}
    orphans = []
    
    for record in child_table:
        fk_value = record.get(child_fk)
        if fk_value and fk_value not in parent_keys:
            orphans.append({**record, 'violation_type': f'FK violation: {child_fk}={fk_value}'})
    
    return orphans

def log_pipeline_metrics(stage: str, start_time: datetime, record_count: int, 
                        reject_count: int = 0, **kwargs):
    """
    Registra métricas do pipeline para monitoramento.
    
    Args:
        stage: Nome do estágio do pipeline
        start_time: Timestamp de início
        record_count: Número de registros processados
        reject_count: Número de registros rejeitados
        **kwargs: Métricas adicionais
    """
    duration = (datetime.now() - start_time).total_seconds()
    
    metrics = {
        "stage": stage,
        "timestamp": datetime.now().isoformat(),
        "duration_seconds": duration,
        "records_processed": record_count,
        "records_rejected": reject_count,
        "success_rate": (record_count - reject_count) / record_count if record_count > 0 else 0,
        **kwargs
    }
    
    print(f"[METRICS] {stage}: {record_count} registros, {reject_count} rejeições, {duration:.2f}s")
    
    # Poderia salvar em arquivo de log se necessário
    # with open("pipeline_metrics.json", "a") as f:
    #     f.write(json.dumps(metrics) + "\n")