"""
Módulo para os "portões de qualidade" e validações de dados.

Contém funções para:
- Validação de esquema e tipo.
- Verificação de regras de negócio específicas (ex: datas no futuro).
- Detecção de anomalias estatísticas.
- Verificação de inconsistências.
"""

from typing import Dict, Any, List
from datetime import datetime
from math import sqrt
from collections import defaultdict
from pytz import timezone

# Usar timezone de Lisboa conforme requisitos
LISBON_TZ = timezone('Europe/Lisbon')

from data_contracts import CONTRACTS

def validate_schema(
    record: Dict[str, Any],
    contract: Dict[str, Any],
    rejects: List[Dict[str, Any]],
    table_name: str
) -> bool:
    """
    Verifica se um registro está em conformidade com o esquema definido.
    """
    for field, rules in contract["schema"].items():
        if field not in record or record[field] is None:
            if not rules["nullable"]:
                rejects.append({**record, 'rejection_reason': f"campo nulo inesperado: {field}"})
                return False
        
        # Checagem de tipo melhorada incluindo datetime
        if record.get(field) is not None:
            if rules["type"] == "string" and not isinstance(record[field], str):
                rejects.append({**record, 'rejection_reason': f"tipo de dado inválido para {field}: esperado string"})
                return False
            if rules["type"] == "integer" and not isinstance(record[field], int):
                rejects.append({**record, 'rejection_reason': f"tipo de dado inválido para {field}: esperado inteiro"})
                return False
            if rules["type"] == "number" and not isinstance(record[field], (int, float)):
                rejects.append({**record, 'rejection_reason': f"tipo de dado inválido para {field}: esperado número"})
                return False
            if rules["type"] == "boolean" and not isinstance(record[field], bool):
                rejects.append({**record, 'rejection_reason': f"tipo de dado inválido para {field}: esperado booleano"})
                return False
            if rules["type"] == "datetime":
                try:
                    datetime.fromisoformat(record[field])
                except ValueError:
                    rejects.append({**record, 'rejection_reason': f"formato datetime inválido para {field}"})
                    return False
            
            # Validação de enums
            if "enum" in rules:
                if record[field] not in rules["enum"]:
                    rejects.append({**record, 'rejection_reason': f"valor inválido para {field}: {record[field]} não está em {rules['enum']}"})
                    return False
                
    return True

def check_future_date(
    record: Dict[str, Any],
    rejects: List[Dict[str, Any]],
    table_name: str
) -> bool:
    """
    Verifica se a data de lançamento não está no futuro.
    Usa timezone de Lisboa conforme especificado.
    """
    date_str = record.get("launch_date_utc")
    if date_str:
        try:
            launch_date = datetime.fromisoformat(date_str)
            # Usar Lisboa timezone para comparação
            current_time = datetime.now(LISBON_TZ)
            if launch_date > current_time:
                rejects.append({**record, 'rejection_reason': "data de lançamento no futuro"})
                return False
        except ValueError:
            rejects.append({**record, 'rejection_reason': "formato de data inválido"})
            return False
    return True

def check_plausible_payload_mass(
    record: Dict[str, Any],
    rejects: List[Dict[str, Any]],
    table_name: str
) -> bool:
    """
    Verifica se a massa do payload é plausível (não-negativa e dentro de um limite).
    """
    mass = record.get("mass_kg")
    if mass is not None and (mass < 0 or mass > 100000): # Limite plausível
        rejects.append({**record, 'rejection_reason': f"massa do payload fora da faixa plausível ({mass} kg)"})
        return False
    return True

def check_success_contradiction(
    launch_record: Dict[str, Any],
    rejects: List[Dict[str, Any]],
    table_name: str
) -> bool:
    """
    Sinaliza contradição se um lançamento falhou, mas todos os cores pousaram com sucesso.
    """
    if launch_record.get("success") == False:
        cores_data = launch_record.get("cores", [])
        if cores_data:
            # Verifica apenas cores que tentaram pousar
            landing_cores = [c for c in cores_data if c.get("landing_attempt") == True]
            if landing_cores:
                all_landed_successfully = all(c.get("landing_success") == True for c in landing_cores)
                if all_landed_successfully and len(landing_cores) > 0:
                    rejects.append({**launch_record, 'rejection_reason': "contradição: falha de lançamento mas pouso de core bem-sucedido"})
                    return False
    return True
    
def detect_anomaly(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Detecta anomalias na taxa de sucesso mensal usando a regra 3σ.
    Versão robusta com tratamento de edge cases.
    """
    monthly_success = defaultdict(lambda: {"total": 0, "success": 0})
    for record in records:
        date_str = record.get("launch_date_utc")
        if not date_str:
            continue
        try:
            month = datetime.fromisoformat(date_str).strftime("%Y-%m")
            monthly_success[month]["total"] += 1
            if record.get("success"):
                monthly_success[month]["success"] += 1
        except ValueError:
            continue

    months = sorted(monthly_success.keys())
    success_rates = []
    
    for m in months:
        total = monthly_success[m]["total"]
        success = monthly_success[m]["success"]
        if total > 0:
            success_rates.append(success / total)
        else:
            success_rates.append(0)  # Tratamento para total = 0

    anomalies = {}
    if len(success_rates) > 24:
        for i in range(24, len(success_rates)):
            window = success_rates[i-24:i]
            # Filtrar apenas valores válidos na janela
            valid_window = [x for x in window if x is not None]
            if len(valid_window) < 12:  # Janela muito pequena
                continue
                
            mean = sum(valid_window) / len(valid_window)
            variance = sum((x - mean) ** 2 for x in valid_window) / len(valid_window)
            std_dev = sqrt(variance) if variance > 0 else 0
            
            current_rate = success_rates[i]
            if std_dev > 0 and abs(current_rate - mean) > 3 * std_dev:
                anomalies[months[i]] = {
                    "monthly_rate": current_rate,
                    "rolling_mean": mean,
                    "rolling_std_dev": std_dev,
                    "reason": "taxa de sucesso mensal > 3σ da média móvel de 24 meses"
                }
    
    return anomalies