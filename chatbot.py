"""
chatbot.py – Assistente de Saúde Cardíaca (sem API key)
Conversa em português por regras → coleta dados clínicos → ML Pipeline N2
Aluno: André de Bem Zanella
"""
import sys, os, re, warnings, datetime
warnings.filterwarnings("ignore")

_DIR = os.path.dirname(os.path.abspath(__file__))
_VENV_PY = os.path.join(_DIR, "venv", "bin", "python3")
try:
    import numpy  # noqa: F401
except ImportError:
    if os.path.exists(_VENV_PY) and os.path.abspath(sys.executable) != os.path.abspath(_VENV_PY):
        os.execv(_VENV_PY, [_VENV_PY] + sys.argv)
    sys.exit("Erro: numpy não encontrado. Ative o venv.")

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

sys.path.insert(0, _DIR)
from N2_Pipeline_ML import (
    carregar_dados, construir_preprocessador, construir_pipelines,
    ajustar_modelos, avaliar_modelos, RANDOM_STATE,
)


R    = "\033[0m";  BOLD = "\033[1m";  VERDE = "\033[92m"; VERM  = "\033[91m"
AMAR = "\033[93m"; AZUL = "\033[94m"; CIAN  = "\033[96m"; CINZA = "\033[90m"

def b(t):   return f"{BOLD}{t}{R}"
def v(t):   return f"{VERDE}{t}{R}"
def ve(t):  return f"{VERM}{t}{R}"
def am(t):  return f"{AMAR}{t}{R}"
def az(t):  return f"{AZUL}{t}{R}"
def ci(t):  return f"{CIAN}{t}{R}"
def cin(t): return f"{CINZA}{t}{R}"

def extrair_numero(texto: str):
    """Extrai o primeiro número (int ou float) de uma string."""
    m = re.search(r"\d+[.,]?\d*", texto)
    if m:
        return float(m.group().replace(",", "."))
    return None

def normalizar(txt: str) -> str:
    return (txt.lower()
            .replace("ã", "a").replace("â", "a").replace("á", "a").replace("à", "a")
            .replace("é", "e").replace("ê", "e").replace("è", "e")
            .replace("í", "i").replace("ï", "i")
            .replace("ó", "o").replace("ô", "o").replace("õ", "o")
            .replace("ú", "u").replace("ü", "u")
            .replace("ç", "c"))

def contem(texto: str, *palavras) -> bool:
    t = normalizar(texto)
    return any(p in t for p in palavras)

def inferir_features(texto: str) -> dict:
    """
    Tenta extrair features clínicas de uma descrição livre de sintomas.
    Retorna dict com os valores inferidos (None = não identificado).
    """
    t = normalizar(texto)
    inf = {}

    if contem(t, "sou homem", " homem", "masculino", "sexo m"):
        inf["sex"] = 1
    elif contem(t, "sou mulher", " mulher", "feminino", "sexo f"):
        inf["sex"] = 0

    m_age = re.search(r"(\d{1,3})\s*(anos?|age)", t)
    if m_age:
        inf["age"] = float(m_age.group(1))

    if contem(t, "aperto no peito", "dor no peito que irradia", "irradia para o braco",
               "irradia para braco", "irradia para mandibula", "angina tipica",
               "dor classica", "dor cardiaca"):
        inf["cp"] = 3
    elif contem(t, "dor no peito mas nao", "dor nao parece", "pressao no peito",
                "peso no peito", "desconforto no peito"):
        inf["cp"] = 2
    elif contem(t, "queimacao no peito", "ardencia no peito", "dor atipica",
                "dor estranha no peito", "dor diferente"):
        inf["cp"] = 1
    elif contem(t, "sem dor no peito", "nao sinto dor", "nao tenho dor",
                "assintomatico", "nao doi o peito"):
        inf["cp"] = 0
    elif contem(t, "dor no peito", "dor peito", "doi o peito"):
        inf["cp"] = 3  # presume típica até confirmar

    if contem(t, "piora ao caminhar", "piora com esforco", "piora ao exercitar",
               "dor ao subir", "dor ao correr", "dor ao fazer esforco",
               "dor ao esforco", "quando me exercito", "ao me exercitar",
               "ao esforco fisico", "em atividade fisica", "quando subo",
               "subindo escada", "ao subir escada", "caminhando", "ao caminhar",
               "correndo", "ao correr", "esforco fisico", "fazer esforco"):
        inf["exang"] = 1
    elif contem(t, "nao piora", "sem relacao com esforco", "em repouso", "dor em repouso",
                "nao tem relacao", "nao muda com esforco"):
        inf["exang"] = 0

    if contem(t, "diabetes", "diabetico", "diabetica", "insulina", "glicemia alta"):
        inf["fbs"] = 1
    elif contem(t, "nao tenho diabetes", "sem diabetes", "glicemia normal"):
        inf["fbs"] = 0

    m_bp = re.search(r"pressao\s+(\d{2,3})", t)
    if m_bp:
        inf["trestbps"] = float(m_bp.group(1))
    elif contem(t, "pressao alta", "hipertensao", "hipertenso", "hipertensa"):
        inf["trestbps"] = 145.0  # valor representativo de hipertensão
    elif contem(t, "pressao normal", "pressao boa", "pressao controlada"):
        inf["trestbps"] = 120.0

    m_chol = re.search(r"colesterol\s+(\d{2,3})", t)
    if m_chol:
        inf["chol"] = float(m_chol.group(1))
    elif contem(t, "colesterol alto", "colesterol elevado", "hipercolesterol"):
        inf["chol"] = 280.0
    elif contem(t, "colesterol normal", "colesterol bom", "colesterol ok"):
        inf["chol"] = 200.0

    return inf




NAN = float("nan")

def _parse_opcao_binaria(txt: str):
    t = normalizar(txt).strip()
    if t in ("1",):
        return 1.0
    if t in ("0",):
        return 0.0
    if contem(t, "sim", "yes", "tenho", "sinto", "tem", "possuo"):
        return 1.0
    if contem(t, "nao", "no", "nenhum", "nunca", "nao tenho", "nao sinto"):
        return 0.0
    return None

def _parse_sex(txt: str):
    t = normalizar(txt)
    if contem(t, "masculino", "homem", "1", "m"):
        return 1.0
    if contem(t, "feminino", "mulher", "0", "f"):
        return 0.0
    return None

def _parse_cp(txt: str):
    t = normalizar(txt)
    n = extrair_numero(txt)
    if n is not None and n in (0, 1, 2, 3):
        return float(n)
    if contem(t, "angina tipica", "tipica", "aperto", "irradia", "classica", "3"):
        return 3.0
    if contem(t, "angina atipica", "atipica", "queimacao", "ardencia", "1"):
        return 1.0
    if contem(t, "nao anginosa", "nao cardiaca", "peso", "pressao", "2"):
        return 2.0
    if contem(t, "sem dor", "nenhuma dor", "nao doi", "assintomatico", "0"):
        return 0.0
    return None

def _parse_float(min_v, max_v, pular_ok=False):
    def f(txt: str):
        t = normalizar(txt)
        if pular_ok and (t.strip() == "nao" or contem(t, "nao sei", "nao tenho", "sem info",
                                                       "pular", "nao lembro", "desconheco", "nao fiz")):
            return NAN
        n = extrair_numero(txt)
        if n is not None and min_v <= n <= max_v:
            return float(n)
        return None
    return f

def _parse_restecg(txt: str):
    t = normalizar(txt)
    n = extrair_numero(txt)
    if n is not None and n in (0, 1, 2):
        return float(n)
    if contem(t, "normal", "0"):
        return 0.0
    if contem(t, "anormal", "st-t", "alteracao", "1"):
        return 1.0
    if contem(t, "hipertrofia", "ve", "2"):
        return 2.0
    if contem(t, "nao sei", "nao fiz", "nao tenho", "pular"):
        return NAN
    return None

def _parse_slope(txt: str):
    t = normalizar(txt)
    n = extrair_numero(txt)
    if n is not None and n in (0, 1, 2):
        return float(n)
    if contem(t, "descendente", "decrescente", "0"):
        return 0.0
    if contem(t, "plana", "horizontal", "1"):
        return 1.0
    if contem(t, "ascendente", "crescente", "subindo", "2"):
        return 2.0
    if contem(t, "nao sei", "nao fiz", "nao tenho", "pular"):
        return NAN
    return None

def _parse_thal(txt: str):
    t = normalizar(txt)
    n = extrair_numero(txt)
    if n is not None and n in (3, 6, 7):
        return float(n)
    if contem(t, "normal", "3"):
        return 3.0
    if contem(t, "fixo", "6"):
        return 6.0
    if contem(t, "reversivel", "7"):
        return 7.0
    if contem(t, "nao sei", "nao fiz", "nao tenho", "pular"):
        return NAN
    return None

PERGUNTAS = [
    {
        "feature":  "age",
        "question": "Qual é a sua idade?",
        "hint":     "Ex: 55",
        "parse":    _parse_float(1, 120),
    },
    {
        "feature":  "sex",
        "question": "Qual é o seu sexo biológico?",
        "hint":     "Digite  masculino / M  ou  feminino / F",
        "parse":    _parse_sex,
    },
    {
        "feature":  "cp",
        "question": "Como você descreveria o desconforto ou dor no peito?",
        "hint":     (
            "  0 – Sem dor\n"
            "  1 – Dor atípica (queimação, formigamento)\n"
            "  2 – Dor não cardíaca (aperto, peso)\n"
            "  3 – Angina típica (aperto que irradia para o braço/mandíbula)"
        ),
        "parse":    _parse_cp,
    },
    {
        "feature":  "exang",
        "question": "A dor ou desconforto piora quando você faz esforço físico\n"
                    "   (caminhar, subir escada, correr)?",
        "hint":     "Responda  sim  ou  não",
        "parse":    _parse_opcao_binaria,
    },
    {
        "feature":  "trestbps",
        "question": "Qual é a sua pressão arterial em repouso (mmHg)?",
        "hint":     "Ex: 130  — ou 'não sei' para pular",
        "parse":    _parse_float(60, 260, pular_ok=True),
    },
    {
        "feature":  "chol",
        "question": "Qual é o seu nível de colesterol (mg/dl)?",
        "hint":     "Ex: 220  — ou 'não sei' para pular",
        "parse":    _parse_float(80, 700, pular_ok=True),
    },
    {
        "feature":  "fbs",
        "question": "Você tem diabetes ou sua glicemia em jejum fica acima de 120 mg/dl?",
        "hint":     "Responda  sim  ou  não",
        "parse":    _parse_opcao_binaria,
    },
    {
        "feature":  "thalach",
        "question": "Qual a maior frequência cardíaca (bpm) que você atingiu durante\n"
                    "   atividade física ou em algum exame?",
        "hint":     "Ex: 150  — ou 'não sei' para pular",
        "parse":    _parse_float(40, 230, pular_ok=True),
    },
    # ── Perguntas opcionais (exames cardíacos) ────────────────────────────────
    {
        "feature":  "restecg",
        "question": "Você já fez um eletrocardiograma (ECG) em repouso?\n"
                    "   Se sim, qual foi o resultado?",
        "hint":     (
            "  0 – Normal\n"
            "  1 – Anormalidade na onda ST-T\n"
            "  2 – Hipertrofia ventricular esquerda\n"
            "  'não sei' para pular"
        ),
        "parse":    _parse_restecg,
        "opcional": True,
    },
    {
        "feature":  "oldpeak",
        "question": "No teste de esforço (ergometria), qual foi a depressão\n"
                    "   do segmento ST?",
        "hint":     "Ex: 1.5  — ou 'não sei' para pular",
        "parse":    _parse_float(0, 10, pular_ok=True),
        "opcional": True,
    },
    {
        "feature":  "slope",
        "question": "No teste de esforço, como foi a inclinação do segmento ST?",
        "hint":     (
            "  0 – Descendente\n"
            "  1 – Plana\n"
            "  2 – Ascendente\n"
            "  'não sei' para pular"
        ),
        "parse":    _parse_slope,
        "opcional": True,
    },
    {
        "feature":  "ca",
        "question": "Em algum cateterismo ou fluoroscopia, quantos vasos\n"
                    "   principais foram identificados com problema?",
        "hint":     "Digite 0, 1, 2 ou 3  — ou 'não sei' para pular",
        "parse":    _parse_float(0, 3, pular_ok=True),
        "opcional": True,
    },
    {
        "feature":  "thal",
        "question": "Você já fez teste de talassemia? Qual foi o resultado?",
        "hint":     (
            "  3 – Normal\n"
            "  6 – Defeito fixo\n"
            "  7 – Defeito reversível\n"
            "  'não sei' para pular"
        ),
        "parse":    _parse_thal,
        "opcional": True,
    },
]

FEATURES_OBRIGATORIAS = {"age", "sex", "cp", "exang"}


# ══════════════════════════════════════════════════════════════════════════════
# MODELOS ML
# ══════════════════════════════════════════════════════════════════════════════

MODEL_PATH = os.path.join(_DIR, "chatbot_models.pkl")

def obter_modelos():
    if os.path.exists(MODEL_PATH):
        dados = joblib.load(MODEL_PATH)
        return dados["modelos"], dados["metricas"]
    print(am("\n  Treinando modelos ML pela primeira vez (~1 min)..."))
    df = carregar_dados()
    X, y = df.drop("target", axis=1), df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    pre   = construir_preprocessador()
    pipes = construir_pipelines(pre)
    melhores, resultados = ajustar_modelos(pipes, X_tr, y_tr)
    metricas = avaliar_modelos(melhores, X_te, y_te)
    joblib.dump({"modelos": melhores, "metricas": metricas, "resultados": resultados}, MODEL_PATH)
    return melhores, metricas

def rodar_predicao(modelos, metricas, dados: dict):
    row = {k: (np.nan if (v is None or (isinstance(v, float) and np.isnan(v)))
               else float(v))
           for k, v in dados.items()}
    df_p = pd.DataFrame([row])
    preds = {}
    for nome, modelo in modelos.items():
        prob = float(modelo.predict_proba(df_p)[0][1])
        pred = int(modelo.predict(df_p)[0])
        preds[nome] = {"pred": pred, "prob": prob}
    votos = sum(1 for r in preds.values() if r["pred"] == 1)
    return preds, votos


# ══════════════════════════════════════════════════════════════════════════════
# ANÁLISE DE FATORES DE RISCO
# ══════════════════════════════════════════════════════════════════════════════

def analisar_fatores(dados: dict) -> tuple[list, list]:
    """
    Analisa os dados coletados e retorna (fatores_de_risco, pontos_positivos).
    Cada item é uma tupla (label, detalhe).
    """
    riscos  = []
    positivos = []

    age = dados.get("age")
    if age is not None and not (isinstance(age, float) and np.isnan(age)):
        if age >= 65:
            riscos.append(("Idade", f"{int(age)} anos — faixa de alto risco cardiovascular"))
        elif age >= 45:
            riscos.append(("Idade", f"{int(age)} anos — faixa de risco moderado"))
        else:
            positivos.append(("Idade", f"{int(age)} anos — baixo risco relacionado à idade"))

    sex = dados.get("sex")
    if sex == 1:
        riscos.append(("Sexo", "Masculino — homens têm risco cardiovascular maior"))
    elif sex == 0:
        positivos.append(("Sexo", "Feminino — menor risco cardiovascular em geral"))

    cp = dados.get("cp")
    if cp is not None and not (isinstance(cp, float) and np.isnan(cp)):
        cp_map = {
            3: ("Dor no peito (cp)", "Angina típica — padrão clássico de doença coronariana", True),
            2: ("Dor no peito (cp)", "Dor não-anginosa — risco moderado", True),
            1: ("Dor no peito (cp)", "Angina atípica — risco moderado", True),
            0: ("Dor no peito (cp)", "Assintomático — ausência de dor é positivo", False),
        }
        label, detalhe, eh_risco = cp_map.get(int(cp), ("cp", str(cp), False))
        (riscos if eh_risco else positivos).append((label, detalhe))

    exang = dados.get("exang")
    if exang == 1:
        riscos.append(("Angina por exercício", "Dor que piora com esforço — sinal importante"))
    elif exang == 0:
        positivos.append(("Angina por exercício", "Dor não relacionada ao esforço físico"))

    trestbps = dados.get("trestbps")
    if trestbps is not None and not (isinstance(trestbps, float) and np.isnan(trestbps)):
        if trestbps >= 140:
            riscos.append(("Pressão arterial", f"{int(trestbps)} mmHg — hipertensão estágio 1 ou 2"))
        elif trestbps >= 130:
            riscos.append(("Pressão arterial", f"{int(trestbps)} mmHg — pressão elevada"))
        else:
            positivos.append(("Pressão arterial", f"{int(trestbps)} mmHg — dentro da faixa normal"))

    chol = dados.get("chol")
    if chol is not None and not (isinstance(chol, float) and np.isnan(chol)):
        if chol >= 240:
            riscos.append(("Colesterol", f"{int(chol)} mg/dl — alto (risco aumentado)"))
        elif chol >= 200:
            riscos.append(("Colesterol", f"{int(chol)} mg/dl — limítrofe"))
        else:
            positivos.append(("Colesterol", f"{int(chol)} mg/dl — dentro do ideal"))

    fbs = dados.get("fbs")
    if fbs == 1:
        riscos.append(("Glicemia", "Glicemia em jejum > 120 mg/dl — sinal de diabetes"))
    elif fbs == 0:
        positivos.append(("Glicemia", "Glicemia em jejum normal"))

    thalach = dados.get("thalach")
    if thalach is not None and not (isinstance(thalach, float) and np.isnan(thalach)):
        if thalach < 100:
            riscos.append(("FC máxima", f"{int(thalach)} bpm — frequência cardíaca máxima baixa"))
        elif thalach >= 150:
            positivos.append(("FC máxima", f"{int(thalach)} bpm — boa capacidade cardiorrespiratória"))
        else:
            positivos.append(("FC máxima", f"{int(thalach)} bpm — dentro da faixa esperada"))

    ca = dados.get("ca")
    if ca is not None and not (isinstance(ca, float) and np.isnan(ca)):
        if ca >= 1:
            riscos.append(("Vasos comprometidos", f"{int(ca)} vaso(s) com alteração na fluoroscopia"))
        else:
            positivos.append(("Vasos comprometidos", "Nenhum vaso comprometido na fluoroscopia"))

    thal = dados.get("thal")
    if thal is not None and not (isinstance(thal, float) and np.isnan(thal)):
        if thal == 7:
            riscos.append(("Talassemia", "Defeito reversível — associado a isquemia"))
        elif thal == 6:
            riscos.append(("Talassemia", "Defeito fixo — alteração cardíaca estrutural"))
        elif thal == 3:
            positivos.append(("Talassemia", "Normal"))

    return riscos, positivos


def grau_risco(votos: int, n_riscos: int) -> tuple[str, str]:
    """Retorna (grau_texto, recomendacao) baseado nos votos ML e nº de fatores."""
    if votos == 3:
        grau = "MUITO ELEVADO"
        rec  = ("Procure um cardiologista com urgência. Os três modelos concordam "
                "em alto risco e múltiplos fatores clínicos foram identificados.")
    elif votos == 2:
        grau = "ELEVADO"
        rec  = ("Recomenda-se consulta cardiológica em breve. A maioria dos modelos "
                "indicou risco e há fatores clínicos que merecem atenção médica.")
    elif votos == 1:
        grau = "MODERADO"
        rec  = ("Alguns modelos identificaram padrões de risco. Considere consultar "
                "um médico para uma avaliação completa e exames preventivos.")
    else:
        if n_riscos >= 3:
            grau = "BAIXO (com fatores de atenção)"
            rec  = ("Os modelos não identificaram alto risco, mas há fatores clínicos "
                    "que merecem monitoramento regular com seu médico.")
        else:
            grau = "BAIXO"
            rec  = ("Os modelos não identificaram padrões de risco significativo. "
                    "Continue com hábitos saudáveis e check-ups regulares.")
    return grau, rec


# ══════════════════════════════════════════════════════════════════════════════
# GERAÇÃO DE RELATÓRIO
# ══════════════════════════════════════════════════════════════════════════════

def _val_str(v) -> str:
    """Formata um valor de feature para exibição."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "Não informado"
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v)

def gerar_relatorio(dados: dict, preds: dict, votos: int, metricas: dict,
                    riscos: list, positivos: list) -> str:
    """Gera e salva o relatório em .txt. Retorna o caminho do arquivo."""
    agora     = datetime.datetime.now()
    timestamp = agora.strftime("%Y%m%d_%H%M%S")
    nome_arq  = os.path.join(_DIR, f"relatorio_{timestamp}.txt")

    grau, rec = grau_risco(votos, len(riscos))
    consenso  = "RISCO ELEVADO" if votos >= 2 else "BAIXO RISCO"

    sep  = "=" * 66
    sep2 = "-" * 66

    linhas = [
        sep,
        "  RELATÓRIO DE AVALIAÇÃO DE RISCO CARDÍACO",
        f"  Gerado em: {agora.strftime('%d/%m/%Y às %H:%M:%S')}",
        "  Projeto N2 – Inteligência Artificial | André de Bem Zanella",
        "  Dataset: Heart Disease UCI | Modelos: LR · RF · GB",
        sep,
        "",
        "1. DADOS CLÍNICOS COLETADOS",
        sep2,
        "",
    ]

    labels = {
        "age":      "Idade",
        "sex":      "Sexo",
        "cp":       "Tipo de dor no peito",
        "trestbps": "Pressão arterial em repouso (mmHg)",
        "chol":     "Colesterol sérico (mg/dl)",
        "fbs":      "Glicemia em jejum > 120 mg/dl",
        "restecg":  "ECG em repouso",
        "thalach":  "Frequência cardíaca máxima (bpm)",
        "exang":    "Angina por exercício",
        "oldpeak":  "Depressão ST no exercício",
        "slope":    "Inclinação do segmento ST",
        "ca":       "Vasos comprometidos (fluoroscopia)",
        "thal":     "Talassemia",
    }
    traduz = {
        "sex":     {0: "Feminino", 1: "Masculino"},
        "cp":      {0: "Assintomático", 1: "Angina atípica",
                    2: "Dor não-anginosa", 3: "Angina típica"},
        "fbs":     {0: "Não", 1: "Sim"},
        "restecg": {0: "Normal", 1: "Anormalidade ST-T", 2: "Hipertrofia VE"},
        "exang":   {0: "Não", 1: "Sim"},
        "slope":   {0: "Descendente", 1: "Plana", 2: "Ascendente"},
        "thal":    {3: "Normal", 6: "Defeito fixo", 7: "Defeito reversível"},
    }

    for feat, label in labels.items():
        v = dados.get(feat)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            exib = "Não informado"
        else:
            iv = int(v)
            exib = traduz.get(feat, {}).get(iv, _val_str(v))
        linhas.append(f"  {label:<38} {exib}")

    linhas += [
        "",
        "2. RESULTADO DOS MODELOS DE MACHINE LEARNING",
        sep2,
        "",
        f"  {'Modelo':<26} {'Probabilidade':>14}  {'Predição':>10}  {'AUC-ROC':>8}",
        f"  {'-'*26} {'-'*14}  {'-'*10}  {'-'*8}",
    ]
    for nome, r in preds.items():
        status = "RISCO" if r["pred"] == 1 else "SEM RISCO"
        auc    = metricas[nome]["AUC-ROC"]
        linhas.append(
            f"  {nome:<26} {r['prob']*100:>13.1f}%  {status:>10}  {auc:>8.4f}"
        )
    linhas += [
        "",
        f"  Votos de risco: {votos} de 3 modelos",
        f"  Consenso:       {consenso}",
    ]

    linhas += [
        "",
        "3. FATORES DE RISCO IDENTIFICADOS",
        sep2,
        "",
    ]
    if riscos:
        for label, detalhe in riscos:
            linhas.append(f"  [!] {label}: {detalhe}")
    else:
        linhas.append("  Nenhum fator de risco clínico identificado nos dados informados.")

    linhas += [
        "",
        "4. PONTOS POSITIVOS / DENTRO DA NORMALIDADE",
        sep2,
        "",
    ]
    if positivos:
        for label, detalhe in positivos:
            linhas.append(f"  [+] {label}: {detalhe}")
    else:
        linhas.append("  Nenhum fator positivo identificado nos dados informados.")

    linhas += [
        "",
        "5. DIAGNÓSTICO E RECOMENDAÇÃO",
        sep2,
        "",
        f"  Grau de risco estimado: {grau}",
        "",
    ]
    for linha_rec in rec.rstrip(".").split(". "):
        if linha_rec.strip():
            linhas.append(f"  {linha_rec.strip()}.")
    linhas += [
        "",
        "  Próximos passos sugeridos:",
    ]
    if votos >= 2:
        passos = [
            "- Consulte um cardiologista o quanto antes",
            "- Realize um eletrocardiograma (ECG) se ainda não fez",
            "- Peça exames de sangue: colesterol, glicemia, hemograma",
            "- Monitorize sua pressão arterial diariamente",
            "- Evite esforços físicos intensos até avaliação médica",
        ]
    else:
        passos = [
            "- Mantenha check-ups anuais com seu médico",
            "- Monitore pressão arterial e colesterol regularmente",
            "- Pratique atividade física moderada com regularidade",
            "- Mantenha alimentação equilibrada e evite o tabagismo",
        ]
    for passo in passos:
        linhas.append(f"    {passo}")

    linhas += [
        "",
        sep,
        "  AVISO IMPORTANTE",
        sep2,
        "  Este relatório foi gerado por um sistema acadêmico de Machine Learning",
        "  e NÃO constitui diagnóstico médico. Os modelos foram treinados em um",
        "  dataset de 303 pacientes (Heart Disease UCI) e têm limitações.",
        "  Consulte sempre um profissional de saúde para avaliação clínica.",
        sep,
        "",
    ]

    with open(nome_arq, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas))

    return nome_arq


# ══════════════════════════════════════════════════════════════════════════════
# RESPOSTAS DINÂMICAS DO BOT
# ══════════════════════════════════════════════════════════════════════════════

def gerar_ack_sintomas(inf: dict) -> str:
    """Gera uma resposta de reconhecimento dos sintomas extraídos."""
    partes = []

    cp_desc = {0: "sem dor no peito", 1: "dor atípica no peito",
               2: "desconforto no peito", 3: "dor típica de angina no peito"}
    if "cp" in inf:
        partes.append(cp_desc.get(int(inf["cp"]), "dor no peito"))

    if "exang" in inf:
        partes.append("que piora com esforço" if inf["exang"] == 1
                      else "sem relação com esforço físico")

    if "fbs" in inf:
        partes.append("com diabetes" if inf["fbs"] == 1 else "sem diabetes")

    if "trestbps" in inf:
        partes.append(f"pressão arterial em torno de {int(inf['trestbps'])} mmHg")

    if not partes:
        return ("Entendi. Para fazer uma avaliação precisa, vou precisar de algumas "
                "informações clínicas.")

    descricao = ", ".join(partes)
    return (f"Entendido. Identifiquei os seguintes pontos: {descricao}. "
            "Vou fazer mais algumas perguntas para completar a avaliação.")

def resposta_invalida(p: dict) -> str:
    return (f"Não consegui entender sua resposta. "
            f"Por favor, tente novamente.\n   {am(p['hint'])}")

def confirmar_pergunta_opcional() -> str:
    return ("Você realizou algum exame cardíaco recentemente "
            "(ECG, teste ergométrico, cateterismo, talassemia)?")


# ══════════════════════════════════════════════════════════════════════════════
# EXIBIÇÃO TERMINAL
# ══════════════════════════════════════════════════════════════════════════════

def banner():
    print(ci("╔══════════════════════════════════════════════════════════╗"))
    print(ci("║") + b("   🫀  Assistente de Saúde Cardíaca  |  IA + ML          ") + ci("║"))
    print(ci("║") + "   Descreva seus sintomas — conduzirei a avaliação       " + ci("║"))
    print(ci("║") + "   N2 – Inteligência Artificial  |  André de Bem Zanella " + ci("║"))
    print(ci("╚══════════════════════════════════════════════════════════╝"))
    print()

def linha(): print(ci("─" * 58))

def print_bot(msg: str):
    print(f"\n{az(b('🤖 Assistente:'))} {msg}\n")

def print_pergunta(idx: int, total: int, p: dict):
    print(f"\n  {am(f'[{idx}/{total}]')} {az(b('🤖'))}", end=" ")
    print(p["question"])
    if "\n" in p.get("hint", ""):
        print(am(p["hint"]))
    else:
        print(f"   {cin(p['hint'])}")

def print_resultado(preds: dict, votos: int, metricas: dict,
                    riscos: list, positivos: list):
    print()
    linha()
    print(ci(b("  [ Resultado dos Modelos de Machine Learning ]")))
    linha()
    for nome, r in preds.items():
        n_blocos = int(r["prob"] * 24)
        barra = "█" * n_blocos + "░" * (24 - n_blocos)
        cor = VERM if r["prob"] > 0.5 else VERDE
        status = ve("RISCO") if r["pred"] == 1 else v("OK   ")
        auc = metricas[nome]["AUC-ROC"]
        print(f"  {nome:<24} {cor}{barra}{R} {cor}{r['prob']*100:5.1f}%{R}  [{status}]  {cin(f'AUC={auc:.3f}')}")
    linha()

    # ── Consenso ──────────────────────────────────────────────────────────────
    grau, rec = grau_risco(votos, len(riscos))
    risco_alto = votos >= 2
    cor_c  = VERM if risco_alto else VERDE
    emoji  = "⚠️ " if risco_alto else "✅"
    print(f"\n  {cor_c}{b(emoji + '  CONSENSO: ' + ('RISCO ELEVADO' if risco_alto else 'BAIXO RISCO'))}{R}")
    print(f"  {cor_c}{b('Grau estimado: ' + grau)}{R}")
    print(f"  ({votos} de 3 modelos indicam risco)\n")

    # ── Fatores de risco ──────────────────────────────────────────────────────
    if riscos:
        print(f"  {ve(b('Fatores de risco identificados:'))}")
        for label, detalhe in riscos:
            print(f"    {ve('▸')} {b(label)}: {detalhe}")
        print()

    if positivos:
        print(f"  {v(b('Pontos dentro da normalidade:'))}")
        for label, detalhe in positivos:
            print(f"    {v('▸')} {b(label)}: {detalhe}")
        print()

    # ── Recomendação ──────────────────────────────────────────────────────────
    linha()
    print(f"  {az(b('Diagnóstico e recomendação:'))}\n")
    for frase in rec.split(". "):
        if frase.strip():
            print(f"  {frase.strip()}.")
    print()
    if risco_alto:
        print(f"  {ve(b('Próximos passos:'))}")
        for passo in [
            "Consulte um cardiologista o quanto antes",
            "Realize um eletrocardiograma (ECG) se ainda não fez",
            "Peça exames: colesterol, glicemia, hemograma completo",
            "Monitore sua pressão arterial diariamente",
        ]:
            print(f"    • {passo}")
    else:
        print(f"  {v(b('Próximos passos:'))}")
        for passo in [
            "Mantenha check-ups anuais com seu médico",
            "Monitore pressão arterial e colesterol regularmente",
            "Pratique atividade física moderada com regularidade",
        ]:
            print(f"    • {passo}")
    print()
    print(am("  ⚠️  Este chatbot é projeto acadêmico e NÃO substitui avaliação médica."))
    linha()


# ══════════════════════════════════════════════════════════════════════════════
# LOOP PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def ler(prompt="Você: ") -> str:
    try:
        return input(f"\n{v(b(prompt))} ").strip()
    except (KeyboardInterrupt, EOFError):
        print(f"\n{az(b('🤖 Assistente:'))} Até logo! Cuide-se. 💙\n")
        sys.exit(0)

def sessao(modelos, metricas, entrada_inicial: str = None):
    """Executa uma sessão completa de avaliação."""
    dados = {p["feature"]: None for p in PERGUNTAS}
    perguntas_a_fazer = list(PERGUNTAS)

    # ── Fase 1: descrição livre de sintomas ───────────────────────────────────
    if entrada_inicial is not None:
        entrada = entrada_inicial
    else:
        linha()
        print_bot(
            "Vamos iniciar uma nova avaliação.\n"
            f"   {cin('Descreva seus sintomas ou como você está se sentindo.')}"
        )
        entrada = ler()

    if normalizar(entrada) in ("sair", "exit", "novo", "reset"):
        return normalizar(entrada)

    # Extrai o que consegue do texto inicial
    inferido = inferir_features(entrada)
    for feat, val in inferido.items():
        if feat in dados:
            dados[feat] = val

    # Responde ao que foi entendido
    print_bot(gerar_ack_sintomas({k: v for k, v in inferido.items()
                                  if k in dados and v is not None}))

    # Remove perguntas já respondidas pelo texto inicial
    perguntas_a_fazer = [p for p in perguntas_a_fazer
                         if dados.get(p["feature"]) is None]

    # Separa opcionais das obrigatórias/importantes
    perguntas_obrig = [p for p in perguntas_a_fazer if not p.get("opcional")]
    perguntas_opt   = [p for p in perguntas_a_fazer if p.get("opcional")]

    total_obrig = len(perguntas_obrig)

    # ── Fase 2: perguntas obrigatórias/importantes ────────────────────────────
    for idx, p in enumerate(perguntas_obrig, 1):
        tentativas = 0
        while True:
            print_pergunta(idx, total_obrig, p)
            resp = ler()
            cmd = normalizar(resp)
            if cmd in ("sair", "exit"):
                return "sair"
            if cmd in ("novo", "reset"):
                return "novo"

            val = p["parse"](resp)
            if val is None:
                tentativas += 1
                print_bot(resposta_invalida(p))
                if tentativas >= 3:
                    # Após 3 tentativas, pula a pergunta
                    dados[p["feature"]] = np.nan
                    print_bot("Tudo bem! Vou pular essa pergunta e usar um valor padrão.")
                    break
            else:
                dados[p["feature"]] = val
                # Feedback contextual
                if p["feature"] == "cp" and val == 3:
                    print_bot("Entendido — angina típica é um sinal importante a considerar.")
                elif p["feature"] == "exang" and val == 1:
                    print_bot("Dor que piora com esforço é um dado relevante para a avaliação.")
                break

    # ── Fase 3: perguntas opcionais (exames cardíacos) ────────────────────────
    if perguntas_opt:
        linha()
        print_bot(confirmar_pergunta_opcional())
        resp = ler()
        aceita_opcionais = _parse_opcao_binaria(resp)

        if aceita_opcionais == 1.0:
            print_bot("Ótimo! Essas informações aumentam a precisão da análise.")
            for idx, p in enumerate(perguntas_opt, 1):
                tentativas = 0
                while True:
                    print_pergunta(idx, len(perguntas_opt), p)
                    resp = ler()
                    cmd = normalizar(resp)
                    if cmd in ("sair", "exit"):
                        return "sair"
                    if cmd in ("novo", "reset"):
                        return "novo"
                    val = p["parse"](resp)
                    if val is None:
                        tentativas += 1
                        print_bot(resposta_invalida(p))
                        if tentativas >= 2:
                            dados[p["feature"]] = np.nan
                            break
                    else:
                        dados[p["feature"]] = val
                        break
        else:
            print_bot("Sem problema! Usarei os dados disponíveis para a avaliação.")
            for p in perguntas_opt:
                dados[p["feature"]] = np.nan

    # ── Fase 4: predição ──────────────────────────────────────────────────────
    linha()
    print_bot("Analisando seus dados com os modelos de Machine Learning...")

    preds,   votos    = rodar_predicao(modelos, metricas, dados)
    riscos, positivos = analisar_fatores(dados)
    print_resultado(preds, votos, metricas, riscos, positivos)

    # ── Fase 5: relatório ─────────────────────────────────────────────────────
    print_bot("Gerando relatório completo em arquivo de texto...")
    caminho = gerar_relatorio(dados, preds, votos, metricas, riscos, positivos)
    print(v(f"  Relatório salvo em: {b(os.path.basename(caminho))}"))
    print(cin(f"  Caminho completo: {caminho}\n"))

    return "continuar"


def main():
    os.system("cls" if os.name == "nt" else "clear")
    banner()

    # Saudação imediata antes de carregar os modelos
    print_bot(
        "Olá! Sou um assistente de avaliação de risco cardíaco.\n"
        f"   {cin('Aguarde um momento enquanto preparo os modelos de análise...')}"
    )

    modelos, metricas = obter_modelos()

    # Convida à conversa logo após o carregamento
    linha()
    print(f"\n{az(b('🤖 Assistente:'))} Pronto! Pode começar.\n"
          f"   Como você está se sentindo? Descreva seus sintomas.\n"
          f"   {cin('(\"sair\" para encerrar | \"novo\" para nova avaliação)')}\n")

    primeira_entrada = ler()

    while True:
        cmd = normalizar(primeira_entrada)
        if cmd in ("sair", "exit", "q"):
            print_bot("Até logo! Cuide-se e não deixe de consultar um médico. 💙")
            break

        resultado = sessao(modelos, metricas, entrada_inicial=primeira_entrada)
        primeira_entrada = None  # próximas sessões pedem entrada dentro de sessao()

        if resultado == "sair":
            print_bot("Até logo! Cuide-se e não deixe de consultar um médico. 💙")
            break
        elif resultado in ("novo", "continuar"):
            linha()
            print_bot(
                "Deseja fazer uma nova avaliação?\n"
                f"   {cin('Digite seus sintomas para começar, ou \"sair\" para encerrar.')}"
            )
            primeira_entrada = ler()


if __name__ == "__main__":
    main()
