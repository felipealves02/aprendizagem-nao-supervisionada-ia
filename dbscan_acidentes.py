import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN

# 1. Carregamento dos dados abertos de Recife (separados por vírgula)
df_acidentes = pd.read_csv('e6dda22f-a135-485a-bae9-5a26badf2b09.csv', sep=',')

# Remover registros sem coordenadas válidas
df_acidentes = df_acidentes.dropna(subset=['latitude', 'longitude'])

# 2. Conversão de graus para radianos (exigência da métrica Haversine)
coordenadas = np.radians(df_acidentes[['latitude', 'longitude']])

# 3. Configuração do DBSCAN
# Distância de 100 metros convertida para radianos pelo raio da Terra (6.371.000 m)
raio_terra_metros = 6371000
distancia_metros = 100 
epsilon = distancia_metros / raio_terra_metros

# min_samples=5: exige pelo menos 5 acidentes num raio de 100m para considerar uma zona crítica
dbscan = DBSCAN(eps=epsilon, min_samples=5, metric='haversine', algorithm='ball_tree')

# 4. Treinamento e marcação dos clusters
df_acidentes['Cluster_DBSCAN'] = dbscan.fit_predict(coordenadas)

# 5. Interpretação dos Resultados
pontos_criticos = df_acidentes[df_acidentes['Cluster_DBSCAN'] != -1]
acidentes_isolados = df_acidentes[df_acidentes['Cluster_DBSCAN'] == -1]

print(f"Total de Zonas Críticas (Clusters): {pontos_criticos['Cluster_DBSCAN'].nunique()}")
print(f"Total de Acidentes em Zonas Críticas: {len(pontos_criticos)}")
print(f"Total de Acidentes Isolados (Outliers): {len(acidentes_isolados)}")

# Bónus: Mostrar os 5 bairros com mais acidentes dentro das zonas críticas
print("\nTop 5 Bairros em Zonas Críticas:")
print(pontos_criticos['bairro'].value_counts().head(5))