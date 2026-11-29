import pandas as pd
from datetime import timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 1. Carregamento e junção das bases Olist reais
orders = pd.read_csv('olist_orders_dataset.csv')
customers = pd.read_csv('olist_customers_dataset.csv')
payments = pd.read_csv('olist_order_payments_dataset.csv')

# Unindo as tabelas (Merge) através das chaves em comum
df_olist = orders.merge(customers, on='customer_id').merge(payments, on='order_id')

# Convertendo a coluna de texto para formato de Data (Datetime)
df_olist['order_purchase_timestamp'] = pd.to_datetime(df_olist['order_purchase_timestamp'])

# ... (O restante do código da Etapa 2 em diante continua exatamente igual)
# 2. Preparação do RFM
# Definir a data atual da análise como 1 dia após a última compra do dataset
snapshot_date = df_olist['order_purchase_timestamp'].max() + timedelta(days=1)

rfm = df_olist.groupby('customer_unique_id').agg({
    'order_purchase_timestamp': lambda x: (snapshot_date - x.max()).days, # Recency
    'order_id': 'count',                                                  # Frequency
    'payment_value': 'sum'                                                # Monetary
}).reset_index()

rfm.rename(columns={
    'order_purchase_timestamp': 'Recency',
    'order_id': 'Frequency',
    'payment_value': 'Monetary'
}, inplace=True)

# 3. Tratamento de Outliers e Escalonamento
# K-Means é sensível a outliers; muitas vezes aplica-se log em dados financeiros
rfm_features = rfm[['Recency', 'Frequency', 'Monetary']]
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_features)

# 4. Aplicação do K-Means
# O número ideal de clusters (k) geralmente é definido pelo Método do Cotovelo ou Silhouette Score.
# Utilizaremos k=4 para segmentar em: Ouro, Prata, Bronze, e Inativos.
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# Visualizando a média de cada cluster para definir os perfis
perfis_clusters = rfm.groupby('Cluster').agg({
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': ['mean', 'count']
}).round(2)

print(perfis_clusters)