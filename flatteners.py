"""
Módulo contendo funções de "flatteners" customizados para transformar
JSONs aninhados em estruturas planas.

Cada função de 'flattener' aceita um objeto JSON bruto e retorna
um dicionário simples, aderindo ao esquema do contrato de dados.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime
from pytz import timezone

LISBON_TZ = timezone('Europe/Lisbon')

def flatten_launch(launch_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Achata os dados de um lançamento.

    Args:
        launch_data (Dict[str, Any]): Objeto JSON bruto de um lançamento.

    Returns:
        Dict[str, Any]: Um dicionário achatado com os campos relevantes.
    """
    failure_reason = None
    if launch_data.get("failures"):
        failure_reason = " | ".join([f["reason"] for f in launch_data["failures"]])

    # Converte datas para o fuso horário de Lisboa
    date_utc = launch_data.get("date_utc")
    if date_utc:
        try:
            # Parse da string ISO com timezone UTC
            dt = datetime.fromisoformat(date_utc.replace("Z", "+00:00"))
            # Converte para Lisboa timezone
            dt_lisbon = dt.astimezone(LISBON_TZ)
            date_utc = dt_lisbon.isoformat()
        except ValueError:
            date_utc = None
        
    static_fire_date_utc = launch_data.get("static_fire_date_utc")
    if static_fire_date_utc:
        try:
            dt = datetime.fromisoformat(static_fire_date_utc.replace("Z", "+00:00"))
            dt_lisbon = dt.astimezone(LISBON_TZ)
            static_fire_date_utc = dt_lisbon.isoformat()
        except ValueError:
            static_fire_date_utc = None

    return {
        "launch_id": launch_data.get("id"),
        "launch_date_utc": date_utc,
        "flight_number": launch_data.get("flight_number"),
        "success": launch_data.get("success"),
        "static_fire_date_utc": static_fire_date_utc,
        "rocket_id": launch_data.get("rocket"),
        "launchpad_id": launch_data.get("launchpad"),
        "details": launch_data.get("details"),
        "failure_reason": failure_reason,
        "upcoming": launch_data.get("upcoming", False),
    }

def flatten_rocket(rocket_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Achata os dados de um foguete.

    Args:
        rocket_data (Dict[str, Any]): Objeto JSON bruto de um foguete.

    Returns:
        Dict[str, Any]: Um dicionário achatado com os campos relevantes.
    """
    # Extrai dados aninhados de engines e mass de forma segura
    engines_data = rocket_data.get("engines", {})
    mass_data = rocket_data.get("mass", {})
    
    return {
        "rocket_id": rocket_data.get("id"),
        "name": rocket_data.get("name"),
        "type": rocket_data.get("type"),
        "engine_count": engines_data.get("number") if engines_data else None,
        "mass_kg": mass_data.get("kg") if mass_data else None,
        "cost_per_launch_usd": rocket_data.get("cost_per_launch"),
    }

def flatten_launchpad(launchpad_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Achata os dados de um local de lançamento.

    Args:
        launchpad_data (Dict[str, Any]): Objeto JSON bruto de um local de lançamento.

    Returns:
        Dict[str, Any]: Um dicionário achatado com os campos relevantes.
    """
    return {
        "launchpad_id": launchpad_data.get("id"),
        "name": launchpad_data.get("name"),
        "full_name": launchpad_data.get("full_name"),
        "latitude": launchpad_data.get("latitude"),
        "longitude": launchpad_data.get("longitude"),
        "locality": launchpad_data.get("locality"),
        "region": launchpad_data.get("region"),
        "timezone": launchpad_data.get("timezone"),
        "status": launchpad_data.get("status"),
    }

def flatten_payload(payload_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Achata os dados de uma carga.
    
    Extrai informações de payloads do endpoint /payloads ou dos dados aninhados
    nos lançamentos, dependendo da estrutura dos dados.

    Args:
        payload_data (Dict[str, Any]): Objeto JSON bruto de uma carga.

    Returns:
        Dict[str, Any]: Um dicionário achatado com os campos relevantes.
    """
    # Tenta extrair dados tanto da estrutura padrão quanto da aninhada
    payload_id = payload_data.get("id")
    name = payload_data.get("name")
    payload_type = payload_data.get("type")
    
    # Para massa, verifica diferentes possíveis estruturas
    mass_kg = None
    if "mass_kg" in payload_data:
        mass_kg = payload_data.get("mass_kg")
    elif "mass" in payload_data:
        mass_data = payload_data.get("mass")
        if isinstance(mass_data, dict):
            mass_kg = mass_data.get("kg")
        else:
            mass_kg = mass_data

    # Extrai nacionalidades se estiver em formato de lista
    nationality = payload_data.get("nationality")
    if isinstance(nationality, list) and nationality:
        nationality = ", ".join(nationality)

    # Extrai fabricantes se estiver em formato de lista
    manufacturer = payload_data.get("manufacturer")
    if isinstance(manufacturer, list) and manufacturer:
        manufacturer = ", ".join(manufacturer)

    return {
        "payload_id": payload_id,
        "name": name,
        "type": payload_type,
        "mass_kg": mass_kg,
        "nationality": nationality,
        "manufacturer": manufacturer,
        "regime": payload_data.get("regime"),
    }

def flatten_core(core_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Achata os dados de um core.

    Args:
        core_data (Dict[str, Any]): Objeto JSON bruto de um core.

    Returns:
        Dict[str, Any]: Um dicionário achatado com os campos relevantes.
    """
    # Lógica melhorada para determinar se o core foi reutilizado
    reuse_count = core_data.get("reuse_count", 0)
    reused = reuse_count is not None and reuse_count > 0
    
    return {
        "core_id": core_data.get("id"),
        "serial": core_data.get("serial"),
        "status": core_data.get("status"),
        "block": core_data.get("block"),
        "reused": reused,
        "rtls_attempts": core_data.get("rtls_attempts"),
        "asds_attempts": core_data.get("asds_attempts"),
    }