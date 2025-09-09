"""
Ponto de entrada principal para o pipeline ETL da SpaceX.
"""

import os
import sys
from datetime import datetime
from pipeline import run_etl_pipeline
from utils import setup_directories

# Caminho absoluto dos arquivos JSON (ajusta se necessário)
BASE_PATH = r"C:/Users/Furtunato Tito/Pictures/Tarefa2/"
JSON_FILES = {
    "launches": os.path.join(BASE_PATH, "spacex_launches.json"),
    "rockets": os.path.join(BASE_PATH, "spacex_rockets.json"),
    "launchpads": os.path.join(BASE_PATH, "spacex_launchpads.json"),
    "cores": os.path.join(BASE_PATH, "spacex_cores.json"),
    "payloads": os.path.join(BASE_PATH, "spacex_payloads.json"),
}

def validate_file_paths():
    """
    Valida se todos os arquivos JSON necessários existem.
    
    Returns:
        bool: True se todos os arquivos existem, False caso contrário.
    """
    missing_files = []
    for name, path in JSON_FILES.items():
        if not os.path.exists(path):
            missing_files.append(f"{name}: {path}")
    
    if missing_files:
        print("ERRO: Arquivos JSON não encontrados:")
        for file in missing_files:
            print(f"  - {file}")
        print("\nVerifique se os caminhos estão corretos e os arquivos existem.")
        return False
    
    return True

def main():
    """
    Função principal que executa o pipeline ETL.
    """
    print("=" * 60)
    print("SpaceX ETL Pipeline - SPX-ETL-2025-IdrA")
    print("=" * 60)
    print(f"Iniciado em: {datetime.now().isoformat()}")
    
    try:
        # Validar se arquivos existem
        if not validate_file_paths():
            sys.exit(1)
        
        # Criar estrutura de diretórios
        print("Configurando diretórios...")
        setup_directories()
        
        # Executar pipeline
        print("Iniciando o pipeline ETL da SpaceX...")
        run_etl_pipeline(JSON_FILES)
        
        print("=" * 60)
        print("Pipeline ETL concluído com sucesso!")
        print(f"Finalizado em: {datetime.now().isoformat()}")
        print("=" * 60)
        print("Resultados disponíveis em:")
        print("  - data/clean/ (dados limpos)")
        print("  - data/out/rejects/ (dados rejeitados)")
        print("  - data/out/quality_report.json (relatório de qualidade)")
        
    except KeyboardInterrupt:
        print("\nPipeline interrompido pelo usuário.")
        sys.exit(1)
    except Exception as e:
        print(f"\nERRO durante execução do pipeline: {e}")
        print("Verifique os logs para mais detalhes.")
        sys.exit(1)

if __name__ == "__main__":
    main()