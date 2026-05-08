import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_absolute_error,
                             mean_squared_error, r2_score)

# ── 1. DADOS ─────────────────────────────────────────
experiencia = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15,
               1.5, 3.5, 7, 9, 11, 13, 4.5, 6.5,
               2.5, 5.5]
salario     = [3.8, 4.5, 5.2, 5.8, 6.9, 7.4, 9.2,
               10.8, 12.5, 15.0, 4.1, 5.5, 8.3,
               10.0, 11.8, 13.5, 6.0, 7.9, 4.8, 7.2]

df = pd.DataFrame({'experiencia': experiencia,
                   'salario': salario})

X = df[['experiencia']]   # sempre 2D para o sklearn
y = df['salario']

print("Dataset:")
print(df.describe().round(2))

# ── 2. DIVISÃO TREINO / TESTE ─────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTreino: {len(X_train)} amostras")
print(f"Teste:  {len(X_test)} amostras")

# ── 3. TREINAR O MODELO ──────────────────────────────
modelo = LinearRegression()
modelo.fit(X_train, y_train)

print(f"\nCoeficientes do modelo:")
print(f"  β₀ (intercepto) = {modelo.intercept_:.4f}")
print(f"  β₁ (inclinação) = {modelo.coef_[0]:.4f}")
print(f"\nEquação: Salário = {modelo.intercept_:.2f}"
      f" + {modelo.coef_[0]:.2f} × Experiência")

# ── 4. PREDIÇÃO NO CONJUNTO DE TESTE ─────────────────
y_pred = modelo.predict(X_test)

print("\nComparativo Teste:")
resultado = pd.DataFrame({
    'Experiência': X_test['experiencia'].values,
    'Real (R$k)':  y_test.values,
    'Previsto':    y_pred.round(2),
    'Erro':        (y_pred - y_test.values).round(2)
}).sort_values('Experiência')
print(resultado.to_string(index=False))

# ── 5. MÉTRICAS DE AVALIAÇÃO ─────────────────────────
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nMétricas no conjunto de teste:")
print(f"  MAE  = {mae:.4f}")
print(f"  RMSE = {rmse:.4f}")
print(f"  R²   = {r2:.4f} ({r2*100:.1f}%)")

resumo_metricas = pd.DataFrame({
      'Métrica': ['MAE (Mean Absolute Error)',
                        'RMSE (Root Mean Squared Error)',
                        'R² (Coeficiente de Determinação)'],
      'Fórmula': ['Σ|Ŷ−Y| / n',
                        '√(Σ(Ŷ−Y)² / n)',
                        '1 − SS_res/SS_tot'],
      'Interpreta como...': [
            f"Em média, erro de R$ {mae*1000:,.0f} no salário previsto",
            'Penaliza mais erros grandes — mais sensível a outliers',
            f"{r2*100:.1f}% da variação do salário é explicada pelo modelo"
      ]
})
print("\nResumo das métricas:")
print(resumo_metricas.to_string(index=False))

# ── 6. INTERPRETAÇÕES ─────────────────────────────────
print("\nInterpretando os coeficientes:")
print(f"  β₀ = {modelo.intercept_:.2f}: Um profissional sem experiência (0 anos)"
        f" teria salário estimado de R$ {modelo.intercept_*1000:,.0f}."
        f"\n       Faz sentido como mínimo de mercado.")
print(f"  β₁ = {modelo.coef_[0]:.2f}: Cada ano adicional de experiência acrescenta"
        f" R$ {modelo.coef_[0]*1000:,.0f} ao salário esperado."
        f"\n       Esse é o 'valor' de um ano de experiência neste mercado.")

if r2 >= 0.95:
      faixa_r2 = 'R² ≈ 0,95 -> 95% da variação explicada (excelente)'
elif r2 >= 0.70:
      faixa_r2 = 'R² ≈ 0,70 -> modelo razoável'
elif r2 >= 0.30:
      faixa_r2 = 'R² ≈ 0,30 -> modelo fraco'
elif r2 >= 0:
      faixa_r2 = 'R² entre 0 e 0,30 -> explicação baixa da variação'
else:
      faixa_r2 = 'R² < 0 -> pior que simplesmente usar a média'

print("\nComo interpretar o R²?")
print("  R² varia de 0 a 1 (ou pode ser negativo se o modelo for pior que a média).")
print(f"  Faixa do seu modelo: {faixa_r2}")

# ── 7. GRÁFICO REAL VS PREVISTO ───────────────────────
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, color='#2563eb',
                  s=90, edgecolors='white', linewidths=1)

lim_min = min(y_test.min(), y_pred.min())
lim_max = max(y_test.max(), y_pred.max())
diag = np.linspace(lim_min, lim_max, 100)
plt.plot(diag, diag, 'r--', lw=1.8, label='Diagonal (predição perfeita)')

plt.xlabel('Salário Real (R$ mil)')
plt.ylabel('Salário Previsto (R$ mil)')
plt.title('Real vs Previsto')
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.show()

print("\nLeitura do gráfico Real vs Previsto:")
print("  Pontos próximos à diagonal indicam boas predições.")
print("  Padrões sistemáticos (curva, funil) podem indicar não-linearidade")
print("  e heterocedasticidade.")
# ── 8. PREVENDO NOVOS CASOS ──────────────────────────
exp_min_treino = X_train['experiencia'].min()
exp_max_treino = X_train['experiencia'].max()

print("=" * 50)
print("   SIMULADOR DE SALÁRIO POR EXPERIÊNCIA")
print("=" * 50)

casos_novos = pd.DataFrame({'experiencia': [3, 7, 11, 20]})
predicoes = modelo.predict(casos_novos)

for exp, sal in zip(casos_novos['experiencia'], predicoes):
    sal_min = sal * 0.9
    sal_max = sal * 1.1
    extrapolacao = exp < exp_min_treino or exp > exp_max_treino
    aviso = "  ⚠️  Extrapolação — cautela!" if extrapolacao else ""
    print(f"\n  {exp:2.0f} anos → R$ {sal:.2f}k")
    print(f"   Faixa: R$ {sal_min:.2f}k ~ R$ {sal_max:.2f}k{aviso}")

print("\n" + "=" * 50)
print(f"  Intervalo seguro do modelo: "
      f"{exp_min_treino:.0f} a {exp_max_treino:.0f} anos de experiência.")

# ── 10. CICLO COMPLETO DO MODELO ─────────────────────
print("\nCiclo completo do modelo:")
print("  1) Definir o problema e a variável alvo")
print("  2) Coletar e explorar os dados")
print("  3) Pré-processar e dividir em treino/teste")
print("  4) Treinar o modelo no conjunto de treino")
print("  5) Avaliar com MAE, RMSE e R² no teste")
print("  6) Interpretar os coeficientes")
print("  7) Usar para predições em novos dados")

# ── 11. LIMITES E CUIDADOS ───────────────────────────
print("\nLimites e cuidados na predição:")
print("  • Extrapolação: nunca confie em predições muito além do intervalo")
print("    dos dados de treino; o modelo não 'sabe' o que acontece lá.")
print("  • Correlação ≠ causalidade: o modelo captura relações, não")
print("    necessariamente causas; podem existir variáveis ocultas.")
print("  • Dados mudam: um modelo treinado em 2020 pode estar desatualizado")
print("    em 2026; monitore e retreine regularmente.")
print("  • Incerteza: toda predição tem intervalo de confiança; comunicar")
print("    apenas o ponto pode ser enganoso.")
