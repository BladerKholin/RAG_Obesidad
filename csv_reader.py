import pandas as pd

# Cargar el CSV
df = pd.read_csv("Respuestas/respuestas_10_RAG1.csv")
qdf = pd.read_csv("dataset_MAD_2026_10preguntas.csv")

# Imprimir las primeras filas
for i in range(10):
    print(qdf["pregunta"][i])
    print(df["respuesta"][i])  