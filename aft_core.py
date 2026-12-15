"""Núcleo do modelo AFT Log-Normal (portado do notebook 13C).

Sem dependência de scikit-learn: só numpy, pandas e scipy.

"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

# --------------------------------------------------------------------------- #
# Configuração (mesmos valores do notebook)
# --------------------------------------------------------------------------- #
ALPHA_PADRAO = 1.0
ALPHAS = [0.1, 1.0, 10.0, 100.0]

# Marcos de probabilidade: dias DEPOIS do prazo de referência (0 = no próprio prazo).
VERSAO_NUCLEO = "2026-12-07d"  # o app usa isto para invalidar o cache quando o núcleo muda
MARCOS_DIAS = (0, 30, 60, 120, 150, 180)
MARCOS_LONGOS_DIAS = (120, 150, 180)  # segunda régua de faixas: dias depois do prazo de referência

# Mínimo de obras concluídas para ajustar o "modelo da época" (verificação em contratos reais).
MIN_EVENTOS_PASSADO = 8

FOLD_STARTS = [28, 35, 42, 49]
TAMANHO_FOLD = 7
MIN_FOLD = 5

COLUNAS_DATA = [
    "data_os",
    "data_termino_original",
    "data_termino_vigente_final",
    "data_conclusao_definitiva",
]
COLUNAS_OBRIGATORIAS = [
    "id_contrato",
    "data_os",
    "prazo_original_dias",
    "data_termino_vigente_final",
    "data_conclusao_definitiva",
    "atraso_definitivo_dias",
    "status_final_controle",
]


def colunas_faltantes(df: pd.DataFrame) -> list[str]:
    return [c for c in COLUNAS_OBRIGATORIAS if c not in df.columns]


# --------------------------------------------------------------------------- #
# Preparação dos dados (Etapa 2 do notebook)
# --------------------------------------------------------------------------- #
def preparar_contratos(contratos: pd.DataFrame, data_corte) -> pd.DataFrame:
    """Classifica os contratos e constrói o target relativo ao prazo original."""
    data_corte = pd.Timestamp(data_corte)
    df = contratos.copy()

    for col in COLUNAS_DATA:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    df["prazo_original_dias"] = pd.to_numeric(df["prazo_original_dias"], errors="coerce")
    df["atraso_definitivo_dias"] = pd.to_numeric(df["atraso_definitivo_dias"], errors="coerce")

    concluido = df["data_conclusao_definitiva"].notna() & df["atraso_definitivo_dias"].notna()
    suspenso = (
        df["status_final_controle"].astype(str).str.upper().str.contains("SUSPENSO|PARALISADO")
    )

    df["grupo_modelagem"] = np.select(
        [concluido, suspenso],
        ["CONCLUIDO_COM_TARGET", "SUSPENSO_PARALISADO"],
        default="EM_ANDAMENTO_CENSURADO",
    )
    
    df["evento_conclusao"] = concluido.astype(int)

    # Linhas sem data de OS ou sem prazo válido não conseguem entrar no modelo.
    valido = df["data_os"].notna() & (df["prazo_original_dias"] > 0)
    df["flag_apto_modelagem"] = (
        (~df["grupo_modelagem"].eq("SUSPENSO_PARALISADO")) & valido
    ).astype(int)

    df["data_fim_observacao"] = df["data_conclusao_definitiva"].where(concluido, data_corte)
    df["tempo_observado_dias"] = (df["data_fim_observacao"] - df["data_os"]).dt.days.clip(lower=1)
    df["tempo_relativo_observado"] = df["tempo_observado_dias"] / df["prazo_original_dias"]
    df["log_prazo_original"] = np.log1p(df["prazo_original_dias"])

    # Dias aditivados. Base nova: soma dos dias da tabela de aditivos de prazo (coluna `dias_aditivados`).
    # Base antiga (sem essa coluna): diferença entre a data vigente e a data original, como antes.
    da_tabela = "dias_aditivados" in df.columns
    df["aditivos_da_tabela"] = da_tabela
    if da_tabela:
        adit = pd.to_numeric(df["dias_aditivados"], errors="coerce").fillna(0).clip(lower=0)
        df["dias_aditivados_app"] = adit
        df["prazo_vigente_atual_dias"] = df["prazo_original_dias"] + adit
    else:
        if "data_termino_vigente_final" in df.columns:
            prazo_vigente = (df["data_termino_vigente_final"] - df["data_os"]).dt.days
            df["prazo_vigente_atual_dias"] = prazo_vigente.where(
                prazo_vigente > 0, df["prazo_original_dias"]
            )
        else:
            df["prazo_vigente_atual_dias"] = df["prazo_original_dias"]
        df["dias_aditivados_app"] = (df["prazo_vigente_atual_dias"] - df["prazo_original_dias"]).clip(lower=0)
    df["limite_relativo_vigente"] = df["prazo_vigente_atual_dias"] / df["prazo_original_dias"]
    return df


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
class Padronizador:
    """Imputação pela mediana + padronização (equivale ao pipeline do notebook)."""

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        self.mediana_ = np.nanmedian(x)
        x = np.where(np.isnan(x), self.mediana_, x)
        self.media_ = x.mean()
        dp = x.std()  # ddof=0, igual ao StandardScaler
        self.escala_ = dp if dp > 0 else 1.0
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=float)
        x = np.where(np.isnan(x), self.mediana_, x)
        return (x - self.media_) / self.escala_


class Preparador:
    """Imputação pela mediana + padronização para várias colunas (equivale ao pipeline do notebook)."""

    def fit_transform(self, X):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        self.mediana_ = np.nanmedian(X, axis=0) if X.shape[1] else np.zeros(0)
        X = np.where(np.isnan(X), self.mediana_, X)
        self.media_ = X.mean(axis=0) if X.shape[1] else np.zeros(0)
        dp = X.std(axis=0) if X.shape[1] else np.zeros(0)
        self.escala_ = np.where(dp > 0, dp, 1.0)
        return (X - self.media_) / self.escala_

    def transform(self, X):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        X = np.where(np.isnan(X), self.mediana_, X)
        return (X - self.media_) / self.escala_


class LogNormalAFT:
    """AFT Log-Normal com censura, pesos e penalização L2 (intercepto livre).

    het=True: o log do sigma também varia linearmente com a primeira covariável (o log do prazo),
    ou seja, obras de prazos diferentes têm incertezas diferentes.
    """

    def __init__(self, alpha: float = 1.0, het: bool = False):
        self.alpha, self.het = alpha, het

    @staticmethod
    def _com_intercepto(X):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        return np.column_stack([np.ones(len(X)), X])

    def fit(self, X, tempo, evento, w=None):
        X1 = self._com_intercepto(X)
        y = np.log(np.maximum(np.asarray(tempo, dtype=float), 1e-8))
        evento = np.asarray(evento, dtype=int)
        w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
        p = X1.shape[1]
        q = 2 if (self.het and p > 1) else 1

        def neg_loglik(theta):
            beta, gama = theta[:p], theta[p:p + q]
            sigma = np.exp(X1[:, :q] @ gama)
            z = (y - X1 @ beta) / sigma
            loglik = np.where(
                evento == 1,
                norm.logpdf(z) - np.log(sigma) - y,  # concluído: densidade
                norm.logsf(z),                       # censurado: P(T > t observado)
            )
            return -(w * loglik).sum() + 0.5 * self.alpha * (np.sum(beta[1:] ** 2) + np.sum(gama[1:] ** 2))

        inicial = np.r_[np.median(y), np.zeros(p - 1), np.log(np.std(y) + 1e-3), np.zeros(q - 1)]
        self.resultado_ = minimize(
            neg_loglik, inicial, method="L-BFGS-B",
            bounds=[(None, None)] * p + [(-5, 3)] + [(-3, 3)] * (q - 1),
        )
        self.beta_, self.gama_, self.q_ = self.resultado_.x[:p], self.resultado_.x[p:p + q], q
        return self

    @property
    def sigma_(self) -> float:
        """Sigma no ponto médio das covariáveis (com sigma constante, é o próprio sigma)."""
        return float(np.exp(self.gama_[0]))

    def mu(self, X):
        return self._com_intercepto(X) @ self.beta_

    def sigma(self, X):
        return np.exp(self._com_intercepto(X)[:, :self.q_] @ self.gama_)

    def sobrevivencia(self, X, tempo_relativo):
        """P(T > t)."""
        t = np.maximum(np.asarray(tempo_relativo, dtype=float), 1e-8)
        return norm.sf((np.log(t) - self.mu(X)) / self.sigma(X))

    def amostras(self, X, n, rng):
        return np.exp(self.mu(X)[:, None] + self.sigma(X)[:, None] * rng.standard_normal((len(X), n)))


class RegLogistica:
    """Regressão logística com penalização L2 (C=1), padronizando e imputando as colunas.

    Equivale ao `LogisticRegression(C=1.0)` do scikit-learn (intercepto sem penalização), sem a dependência.
    Se só houver uma classe nos dados, devolve a taxa observada suavizada.
    """

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, X, y):
        y = np.asarray(y, dtype=int)
        self.prep_ = Preparador()
        Z = self.prep_.fit_transform(X)
        self.constante_ = None
        if y.min() == y.max() or Z.shape[1] == 0:
            self.constante_ = (y.sum() + 0.5) / (len(y) + 1)
            return self
        Z1 = np.column_stack([np.ones(len(Z)), Z])
        pen = np.r_[0.0, np.ones(Z.shape[1])]

        def perda(th):
            s = Z1 @ th
            p = 1.0 / (1.0 + np.exp(-np.clip(s, -500, 500)))
            valor = self.C * np.sum(np.logaddexp(0.0, -(2 * y - 1) * s)) + 0.5 * np.sum(pen * th ** 2)
            grad = self.C * (Z1.T @ (p - y)) + pen * th
            return valor, grad

        r = minimize(perda, np.zeros(Z1.shape[1]), jac=True, method="L-BFGS-B")
        self.coef_ = r.x
        return self

    def predict_proba(self, X):
        if self.constante_ is not None:
            return np.full(len(np.asarray(X)), self.constante_)
        Z = self.prep_.transform(X)
        s = np.column_stack([np.ones(len(Z)), Z]) @ self.coef_
        return 1.0 / (1.0 + np.exp(-np.clip(s, -500, 500)))


class ModeloObras:
    """Cenário A (contrato novo): AFT Log-Normal do tempo relativo ao prazo original, em função do prazo.

    Com `het=True` (padrão, "A1h" do notebook 24) o sigma também depende do prazo.
    """

    def __init__(self, alpha: float = ALPHA_PADRAO, het: bool = True):
        self.alpha, self.het = alpha, het

    def fit(self, prazo_original_dias, tempo_relativo, evento):
        log_prazo = np.log1p(np.asarray(prazo_original_dias, dtype=float))
        self.pad_ = Padronizador().fit(log_prazo)
        self.aft_ = LogNormalAFT(self.alpha, het=self.het).fit(
            self.pad_.transform(log_prazo).reshape(-1, 1), tempo_relativo, evento
        )
        self.n_eventos_ = int(np.sum(evento))
        self.n_censurados_ = int(len(evento) - np.sum(evento))
        return self

    # -- utilidades ----------------------------------------------------------
    def _X(self, prazo):
        prazo = np.atleast_1d(np.asarray(prazo, dtype=float))
        return self.pad_.transform(np.log1p(prazo)).reshape(-1, 1)

    @property
    def sigma(self) -> float:
        return self.aft_.sigma_

    @property
    def convergiu(self) -> bool:
        return bool(self.aft_.resultado_.success)

    # -- previsões -----------------------------------------------------------
    def mediana_relativa(self, prazo):
        return np.exp(self.aft_.mu(self._X(prazo)))

    def sobrevivencia(self, prazo, t_rel):
        return self.aft_.sobrevivencia(self._X(prazo), t_rel)

    def prob_exceder(self, prazo, ja_observado_rel, limite_rel):
        """P(T > limite | T > já observado). Se o limite já passou sem conclusão → 1."""
        prazo = np.atleast_1d(np.asarray(prazo, dtype=float))
        ja = np.broadcast_to(np.asarray(ja_observado_rel, dtype=float), prazo.shape)
        lim = np.broadcast_to(np.asarray(limite_rel, dtype=float), prazo.shape)
        prob = self.sobrevivencia(prazo, lim) / np.maximum(self.sobrevivencia(prazo, ja), 1e-12)
        return np.clip(np.where(lim <= ja, 1.0, prob), 0.0, 1.0)

    def quantil_condicional(self, prazo, ja_observado_rel, q):
        """Tempo relativo x tal que P(T <= x | T > já observado) = q."""
        prazo = np.atleast_1d(np.asarray(prazo, dtype=float))
        ja = np.broadcast_to(np.asarray(ja_observado_rel, dtype=float), prazo.shape)
        s0 = np.maximum(self.sobrevivencia(prazo, ja), 1e-12)
        z = norm.isf(np.clip((1.0 - q) * s0, 1e-300, 1 - 1e-12))
        X = self._X(prazo)
        return np.exp(self.aft_.mu(X) + self.aft_.sigma(X) * z)

    def cdf_condicional(self, prazo, ja_observado_rel, t_rel):
        """P(T <= t | T > já observado), para um único contrato e vários t."""
        t_rel = np.asarray(t_rel, dtype=float)
        s_t = self.aft_.sobrevivencia(self._X(prazo), t_rel)  # (n_t,)
        s_0 = max(float(self.sobrevivencia(prazo, ja_observado_rel)[0]), 1e-12)
        cdf = 1.0 - s_t / s_0
        return np.where(t_rel <= ja_observado_rel, 0.0, np.clip(cdf, 0.0, 1.0))


def treinar_modelo(df_prep: pd.DataFrame, alpha: float = ALPHA_PADRAO) -> ModeloObras:
    """Ajuste final: todos os contratos aptos (concluídos = evento, abertos = censurados)."""
    base = df_prep[df_prep["flag_apto_modelagem"].eq(1)]
    return ModeloObras(alpha).fit(
        base["prazo_original_dias"], base["tempo_relativo_observado"], base["evento_conclusao"]
    )


# --------------------------------------------------------------------------- #
# Contratos em andamento (Etapa 7 do notebook, com probabilidades condicionais)
# --------------------------------------------------------------------------- #
def prever_em_andamento(df_prep: pd.DataFrame, modelo: ModeloObras) -> pd.DataFrame:
    a = df_prep[
        df_prep["grupo_modelagem"].eq("EM_ANDAMENTO_CENSURADO") & df_prep["flag_apto_modelagem"].eq(1)
    ].copy()
    if a.empty:
        return a

    prazo = a["prazo_original_dias"].to_numpy(float)
    ja = a["tempo_relativo_observado"].to_numpy(float)

    a["prob_estourar_prazo_original"] = modelo.prob_exceder(prazo, ja, 1.0)
    a["prob_estourar_prazo_vigente"] = modelo.prob_exceder(
        prazo, ja, a["limite_relativo_vigente"].to_numpy(float)
    )
    # P(terminar até o prazo original + m dias), para cada marco m.
    decorridos = a["tempo_observado_dias"].to_numpy(float)
    for m in MARCOS_DIAS:
        a[f"prob_ate_original_mais_{m}"] = prob_ate(modelo, prazo, decorridos, prazo + m)
    mediana = modelo.quantil_condicional(prazo, ja, 0.5) * prazo
    p80 = modelo.quantil_condicional(prazo, ja, 0.8) * prazo
    a["duracao_mediana_dias"] = mediana
    a["termino_mediana"] = a["data_os"] + pd.to_timedelta(np.round(mediana), unit="D")
    a["termino_p80"] = a["data_os"] + pd.to_timedelta(np.round(p80), unit="D")
    return a.sort_values("prob_estourar_prazo_vigente", ascending=False)


# --------------------------------------------------------------------------- #
# Validação temporal (Etapas 3 e 4 do notebook; baseline + AFT)
# --------------------------------------------------------------------------- #
def c_index(tempo, evento, risco):
    t, e, r = (np.asarray(x, dtype=float) for x in (tempo, evento, risco))
    comparavel = (t[:, None] < t[None, :]) & (e[:, None] == 1)
    if not comparavel.any():
        return np.nan
    concordante = comparavel & (r[:, None] > r[None, :])
    empate = comparavel & (r[:, None] == r[None, :])
    return (concordante.sum() + 0.5 * empate.sum()) / comparavel.sum()


def _treino_no_passado(base: pd.DataFrame, cutoff) -> pd.DataFrame:
    train = base[base["data_os"] <= cutoff].copy()
    evento = train["evento_conclusao"].eq(1) & (train["data_conclusao_definitiva"] <= cutoff)
    fim = train["data_conclusao_definitiva"].where(evento, cutoff)
    train["evento_fold"] = evento.astype(int)
    train["tempo_rel_fold"] = (fim - train["data_os"]).dt.days.clip(lower=1) / train[
        "prazo_original_dias"
    ]
    return train


def _metricas(val: pd.DataFrame, pred_rel) -> dict:
    pred_rel = np.asarray(pred_rel, dtype=float)
    ok = val["evento_conclusao"].eq(1).to_numpy()
    y_rel = val["tempo_relativo_observado"].to_numpy()[ok]
    prazo = val["prazo_original_dias"].to_numpy()[ok]
    y_dias = val["tempo_observado_dias"].to_numpy()[ok]
    p_rel = pred_rel[ok]
    p_dias = p_rel * prazo
    return {
        "mae_duracao_dias": float(np.mean(np.abs(y_dias - p_dias))),
        "mae_relativo": float(np.mean(np.abs(y_rel - p_rel))),
        "cindex": c_index(y_rel, np.ones(ok.sum()), -p_rel),
        "cindex_censurado": c_index(
            val["tempo_relativo_observado"], val["evento_conclusao"], -pred_rel
        ),
    }


def validacao_temporal(
    df_prep: pd.DataFrame,
    alpha: float = ALPHA_PADRAO,
    fold_starts=FOLD_STARTS,
    tamanho_fold: int = TAMANHO_FOLD,
    min_fold: int = MIN_FOLD,
) -> pd.DataFrame:
    """Retorna uma linha por (fold, modelo) com as métricas de validação."""
    model_data = (
        df_prep[df_prep["flag_apto_modelagem"].eq(1)]
        .sort_values(["data_os", "id_contrato"])
        .reset_index(drop=True)
    )
    linhas = []
    fold_id = 0
    for start in fold_starts:
        val = model_data.iloc[start : start + tamanho_fold].copy()
        if len(val) < min_fold:
            continue
        cutoff = val["data_os"].min() - pd.Timedelta(days=1)
        train = _treino_no_passado(model_data.iloc[:start], cutoff)
        concl = train[train["evento_fold"].eq(1)]
        if len(concl) < 5:
            continue
        fold_id += 1
        info = {
            "fold": fold_id,
            "cutoff": cutoff.date(),
            "eventos_treino": int(train["evento_fold"].sum()),
            "censurados_treino": int(train["evento_fold"].eq(0).sum()),
            "concluidos_validacao": int(val["evento_conclusao"].sum()),
        }

        pred_base = np.full(len(val), concl["tempo_rel_fold"].median())
        linhas.append({**info, "modelo": "Baseline (mediana)", **_metricas(val, pred_base)})

        m = ModeloObras(alpha).fit(
            train["prazo_original_dias"], train["tempo_rel_fold"], train["evento_fold"]
        )
        pred_aft = m.mediana_relativa(val["prazo_original_dias"].to_numpy(float))
        linhas.append({**info, "modelo": "AFT Log-Normal", **_metricas(val, pred_aft)})
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------- #
# Marcos de probabilidade, faixas e previsão por contrato (usados pelo app)
# --------------------------------------------------------------------------- #
def prob_ate(modelo: ModeloObras, prazo_original, dias_decorridos, limite_dias):
    """P(a obra terminar até `limite_dias` após a OS | ainda não terminou em `dias_decorridos`).

    "Até" = no dia ou antes (probabilidade acumulada). Se o limite já ficou para trás sem a obra
    ter terminado, a probabilidade é 0. Aceita escalares ou arrays (um item por contrato).
    """
    prazo = np.atleast_1d(np.asarray(prazo_original, dtype=float))
    ja = np.asarray(dias_decorridos, dtype=float) / prazo
    lim = np.asarray(limite_dias, dtype=float) / prazo
    return 1.0 - modelo.prob_exceder(prazo, ja, lim)


def nomes_faixas(marcos=MARCOS_DIAS) -> list:
    """Nomes das faixas entre marcos consecutivos. Com (0, 30, 60):
    'Até o prazo', '1 a 30 dias depois', '31 a 60 dias depois', 'Mais de 60 dias depois'."""
    nomes = ["Até o prazo" if marcos[0] == 0 else f"Até {marcos[0]} dias depois"]
    for ant, atual in zip(marcos[:-1], marcos[1:]):
        nomes.append(f"{ant + 1} a {atual} dias depois")
    nomes.append(f"Mais de {marcos[-1]} dias depois")
    return nomes


def faixa_do_atraso(atraso_dias: float, marcos=MARCOS_DIAS) -> int:
    """Índice (em `nomes_faixas`) da faixa em que cai um término `atraso_dias` após o prazo de referência."""
    for i, m in enumerate(marcos):
        if atraso_dias <= m:
            return i
    return len(marcos)


def faixas_por_marco(modelo: ModeloObras, prazo_original, dias_decorridos, limite_dias, marcos=MARCOS_DIAS) -> list:
    """Probabilidade de a obra terminar em cada faixa (somam 1): lista de (nome, prob)."""
    acum = [float(prob_ate(modelo, prazo_original, dias_decorridos, limite_dias + m)[0]) for m in marcos]
    partes = [acum[0]] + [max(b - a, 0.0) for a, b in zip(acum[:-1], acum[1:])] + [max(1.0 - acum[-1], 0.0)]
    return list(zip(nomes_faixas(marcos), partes))


def previsao_contrato(modelo: ModeloObras, prazo_original, dias_decorridos, prazo_vigente=None,
                      marcos=MARCOS_DIAS, marcos_longos=MARCOS_LONGOS_DIAS) -> dict:
    """Tudo o que o app mostra para um contrato, condicional a a obra ainda não ter terminado.

    prazo_vigente: prazo em dias contados da OS (original + aditivos). None = sem aditivo conhecido.
    Chaves com "_longas"/"_longo" usam `marcos_longos` (120/150/180 dias depois do prazo de referência).
    As chaves "vigente*" são None quando não há aditivo.
    """
    prazo = float(prazo_original)
    decorridos = float(dias_decorridos)
    vigente = float(prazo_vigente) if prazo_vigente else prazo
    ja = decorridos / prazo

    def _marcos(limite, offsets=marcos):
        return [
            {"offset": m, "limite_dias": limite + m,
             "prob_ate": float(prob_ate(modelo, prazo, decorridos, limite + m)[0])}
            for m in offsets
        ]

    tem_adit = vigente > prazo

    quantis = {
        f"p{int(round(q * 100))}": float(modelo.quantil_condicional(prazo, ja, q)[0]) * prazo
        for q in (0.1, 0.5, 0.8, 0.9)
    }
    return {
        "dias_decorridos": decorridos,
        "prazo_original": prazo,
        "prazo_vigente": vigente,
        "quantis": quantis,
        "original": _marcos(prazo),
        "vigente": _marcos(vigente) if tem_adit else None,
        "original_longo": _marcos(prazo, marcos_longos),
        "vigente_longo": _marcos(vigente, marcos_longos) if tem_adit else None,
        "faixas": faixas_por_marco(modelo, prazo, decorridos, prazo, marcos),
        "faixas_vigente": faixas_por_marco(modelo, prazo, decorridos, vigente, marcos) if tem_adit else None,
        "faixas_longas": faixas_por_marco(modelo, prazo, decorridos, prazo, marcos_longos),
        "faixas_longas_vigente": (
            faixas_por_marco(modelo, prazo, decorridos, vigente, marcos_longos) if tem_adit else None
        ),
        "prob_estourar_original": float(modelo.prob_exceder(prazo, ja, 1.0)[0]),
        "prob_estourar_vigente": float(modelo.prob_exceder(prazo, ja, vigente / prazo)[0]),
    }


def treinar_no_passado(df_prep: pd.DataFrame, cutoff, alpha: float = ALPHA_PADRAO,
                       min_eventos: int = MIN_EVENTOS_PASSADO):
    """Modelo como ele seria ajustado na data `cutoff`, usando só o que se sabia até então.

    Entram os contratos com OS até `cutoff`; quem não tinha concluído até `cutoff` entra como
    censurado (mesmo que hoje já tenha terminado). Retorna (modelo, info); modelo = None quando
    havia menos de `min_eventos` obras concluídas ou o ajuste não convergiu.
    """
    cutoff = pd.Timestamp(cutoff)
    base = df_prep[df_prep["flag_apto_modelagem"].eq(1)]
    train = _treino_no_passado(base, cutoff)
    info = {
        "cutoff": cutoff.date(),
        "eventos": int(train["evento_fold"].sum()),
        "censurados": int(train["evento_fold"].eq(0).sum()),
    }
    if info["eventos"] < min_eventos:
        return None, info
    modelo = ModeloObras(alpha).fit(
        train["prazo_original_dias"], train["tempo_rel_fold"], train["evento_fold"]
    )
    return (modelo if modelo.convergiu else None), info



# =========================================================================== #
# Notebook 24 — modelo consolidado
#   Cenário A (contrato novo): A1h (acima) + chance de aditivo de prazo (hurdle).
#   Cenário B (em andamento): tempo que FALTA (M1/M0, "landmark" empilhado), A1h para obras no início
#   e chance de NOVO aditivo (D2).
# =========================================================================== #
LANDMARKS = (0.25, 0.5, 0.75, 1.0)   # marcos: 25/50/75/100% do prazo original
RITMO_F_MIN = 0.25                   # abaixo disso o modelo com % pago não foi treinado nem validado
LIM_ADITIVO = (1, 30, 60, 90)        # "algum aditivo" (>= 1 dia) e aditivos de 30/60/90 dias ou mais
N_BOOT = 200
N_DRAWS = 40
SEMENTE = 0


def coluna_pct_pago(marco) -> str:
    return "ritmo_pct_pago_hoje" if marco == "hoje" else f"ritmo_pct_pago_{int(round(marco * 100))}"


def coluna_adit_ate(marco) -> str:
    """Dias de aditivo de prazo já assinados até a data do marco."""
    return f"adit_dias_ate_{int(round(marco * 100))}"


def tem_pct_pago(df: pd.DataFrame) -> bool:
    return all(coluna_pct_pago(L) in df.columns for L in LANDMARKS)


def tem_adit_datados(df: pd.DataFrame) -> bool:
    return all(coluna_adit_ate(L) in df.columns for L in LANDMARKS)


def _pesos(ids) -> np.ndarray:
    """Cada contrato pesa o mesmo, qualquer que seja o número de marcos em que aparece."""
    return 1.0 / pd.Series(ids).groupby(pd.Series(ids)).transform("count").to_numpy()


def _logit_fit(X, y):
    return RegLogistica(C=1.0).fit(X, y)


# --------------------------------------------------------------------------- #
# Cenário A — chance de aditivo de prazo em contrato novo ("hurdle direto")
# --------------------------------------------------------------------------- #
class ModeloAditivoNovo:
    """P(algum aditivo) × distribuição log-normal dos dias aditivados, em função do prazo original.

    Obras em andamento com aditivo entram só com o que já foi aditivado (limite inferior, censura).
    """

    def fit(self, df_prep: pd.DataFrame, alpha: float = ALPHA_PADRAO):
        base = df_prep[df_prep["flag_apto_modelagem"].eq(1)]
        adit = base["dias_aditivados_app"].to_numpy(float)
        ev = base["evento_conclusao"].to_numpy(int)
        X = base[["log_prazo_original"]]

        usa = (ev == 1) | (adit > 0)
        self.logit_ = _logit_fit(X[usa], adit[usa] > 0)

        pos = adit > 0
        self.prep_pos_ = Preparador()
        Z = self.prep_pos_.fit_transform(X[pos])
        self.aft_pos_ = LogNormalAFT(alpha).fit(Z, adit[pos] / base["prazo_original_dias"].to_numpy(float)[pos], ev[pos])
        self.n_contratos_, self.n_com_aditivo_ = len(base), int(pos.sum())
        return self

    def probabilidades(self, prazo) -> dict:
        """{k: P(aditivo >= k dias)} para k em LIM_ADITIVO (k=1: algum aditivo)."""
        prazo = float(prazo)
        x = np.array([[np.log1p(prazo)]])
        p_any = float(self.logit_.predict_proba(x)[0])
        Z = self.prep_pos_.transform(x)
        mu, s = float(self.aft_pos_.mu(Z)[0]), float(self.aft_pos_.sigma(Z)[0])
        out = {}
        for k in LIM_ADITIVO:
            out[k] = p_any if k == 1 else p_any * float(norm.sf((np.log(k / prazo) - mu) / s))
        return out


def treinar_aditivo_novo(df_prep: pd.DataFrame, alpha: float = ALPHA_PADRAO):
    base = df_prep[df_prep["flag_apto_modelagem"].eq(1)]
    if len(base) < 15 or int((base["dias_aditivados_app"] > 0).sum()) < 5:
        return None
    return ModeloAditivoNovo().fit(df_prep, alpha)


# --------------------------------------------------------------------------- #
# Cenário B — tabela empilhada por marco
# --------------------------------------------------------------------------- #
def tabela_marcos(df_prep: pd.DataFrame) -> pd.DataFrame:
    """Linhas empilhadas: uma por (contrato, marco) em que a obra ainda estava aberta."""
    base = df_prep[df_prep["flag_apto_modelagem"].eq(1)]
    partes = []
    for L in LANDMARKS:
        s = base[base["tempo_relativo_observado"] > L]
        col_pct, col_ad = coluna_pct_pago(L), coluna_adit_ate(L)
        pct = pd.to_numeric(s[col_pct], errors="coerce") if col_pct in s.columns else pd.Series(np.nan, index=s.index)
        prazo = s["prazo_original_dias"].to_numpy(float)
        if col_ad in s.columns:
            ate = pd.to_numeric(s[col_ad], errors="coerce").to_numpy(float)
            novo = np.maximum(s["dias_aditivados_app"].to_numpy(float) - ate, 0.0)
            novo = np.where(np.isnan(ate), np.nan, novo)
        else:
            ate = novo = np.full(len(s), np.nan)
        partes.append(pd.DataFrame({
            "id_contrato": s["id_contrato"].to_numpy(),
            "f": L,
            "log_prazo": s["log_prazo_original"].to_numpy(float),
            "prazo": prazo,
            "pct_pago": np.asarray(pct, dtype=float),
            "rest": (s["tempo_relativo_observado"] - L).to_numpy(float),
            "evento": s["evento_conclusao"].to_numpy(int),
            "folga_rel": 1 + ate / prazo - L,
            "novo_adit_dias": novo,
        }))
    return pd.concat(partes, ignore_index=True)


def tabela_estado(df_prep: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por contrato apto: duração relativa observada (censurada nos abertos)."""
    base = df_prep[df_prep["flag_apto_modelagem"].eq(1)]
    return pd.DataFrame({
        "id_contrato": base["id_contrato"].to_numpy(),
        "log_prazo": base["log_prazo_original"].to_numpy(float),
        "R": base["tempo_relativo_observado"].to_numpy(float),
        "evento": base["evento_conclusao"].to_numpy(int),
    })


def _ajustar_ponderado(X, y_rest, evento, w, alpha):
    """AFT Log-Normal ponderado (imputação pela mediana + padronização). Devolve os parâmetros."""
    prep = Preparador()
    Z = prep.fit_transform(X)
    aft = LogNormalAFT(alpha).fit(Z, y_rest, evento, w)
    return {"prep": prep, "b": aft.beta_, "s": float(np.exp(aft.gama_[0])), "ok": bool(aft.resultado_.success)}


class ModeloNovoAditivo:
    """D2 (obra em andamento): P(novo aditivo) × log-normal dos dias novos.

    Covariáveis: log do prazo, folga até o prazo vigente (em múltiplos do prazo original) e % pago.
    """

    COLS = ["log_prazo", "folga_rel", "pct_pago"]

    def fit(self, tabela: pd.DataFrame, alpha: float = ALPHA_PADRAO):
        tc = tabela[(tabela["evento"] == 1) & tabela["novo_adit_dias"].notna() & tabela["folga_rel"].notna()]
        y = (tc["novo_adit_dias"] > 0).to_numpy(int)
        self.logit_ = _logit_fit(tc[self.COLS], y)
        pos = tc[tc["novo_adit_dias"] > 0]
        self.prep_pos_ = Preparador()
        Z = self.prep_pos_.fit_transform(pos[self.COLS])
        self.aft_pos_ = LogNormalAFT(alpha).fit(
            Z, pos["novo_adit_dias"] / pos["prazo"], np.ones(len(pos)), _pesos(pos["id_contrato"].to_numpy())
        )
        self.n_linhas_, self.n_com_novo_ = len(tc), int(y.sum())
        return self

    def probabilidades(self, prazo, f, dias_aditivados, pct_pago=None) -> dict:
        """{k: P(novo aditivo >= k dias)}, k em LIM_ADITIVO. `dias_aditivados`: já assinados até hoje."""
        prazo = float(prazo)
        pct = np.nan if pct_pago is None or pd.isna(pct_pago) else float(pct_pago)
        x = np.array([[np.log1p(prazo), 1 + float(dias_aditivados) / prazo - float(f), pct]])
        p_any = float(self.logit_.predict_proba(x)[0])
        Z = self.prep_pos_.transform(x)
        mu, s = float(self.aft_pos_.mu(Z)[0]), float(self.aft_pos_.sigma(Z)[0])
        return {k: (p_any if k == 1 else p_any * float(norm.sf((np.log(k / prazo) - mu) / s))) for k in LIM_ADITIVO}


class ModeloRestante:
    """Tempo que FALTA para terminar, conforme o estado da obra hoje.

    - M1: log do prazo + fração do prazo decorrida (f) + % pago. Vale com f >= RITMO_F_MIN e parcelas.
    - M0: log do prazo + f. Para obras sem parcelas.
    - A:  A1h condicionado a "ainda aberta", para obras com menos de RITMO_F_MIN do prazo decorrido.
    A incerteza soma o ruído do modelo e a dos parâmetros (bootstrap por contrato).
    """

    def __init__(self, alpha: float = ALPHA_PADRAO, n_boot: int = N_BOOT, n_draws: int = N_DRAWS):
        self.alpha, self.n_boot, self.n_draws = alpha, n_boot, n_draws

    def fit(self, tabela: pd.DataFrame, estado: pd.DataFrame | None = None):
        t = tabela[tabela["rest"] > 0].reset_index(drop=True)
        self.n_linhas_ = len(t)
        self.n_contratos_ = int(t["id_contrato"].nunique())
        self.n_eventos_ = int(t["evento"].sum())
        self.n_censurados_ = self.n_linhas_ - self.n_eventos_
        self.tem_m1_ = bool(t["pct_pago"].notna().sum() >= 20)
        self.tem_a_ = estado is not None and len(estado) >= 15
        colunas = {"M0": ["log_prazo", "f"], "M1": ["log_prazo", "f", "pct_pago"]}
        if not self.tem_m1_:
            colunas.pop("M1")
        self.colunas_ = colunas

        # D2: chance de novo aditivo (precisa dos dias aditivados até cada marco)
        self.d2_ = None
        com_adit = t["novo_adit_dias"].notna() & (t["evento"] == 1)
        if com_adit.sum() >= 30 and int((t.loc[com_adit, "novo_adit_dias"] > 0).sum()) >= 8:
            self.d2_ = ModeloNovoAditivo().fit(t, self.alpha)
        self.tem_d2_ = self.d2_ is not None

        rng = np.random.default_rng(SEMENTE)
        ids = t["id_contrato"].to_numpy()
        por_id = {k: np.flatnonzero(ids == k) for k in np.unique(ids)}
        chaves = np.array(list(por_id))
        por_id_est = {}
        if self.tem_a_:
            ide = estado["id_contrato"].to_numpy()
            por_id_est = {k: np.flatnonzero(ide == k) for k in np.unique(ide)}

        self.completo_, self.boot_ = {}, {}
        for nome, cols in colunas.items():
            self.completo_[nome] = _ajustar_ponderado(t[cols], t["rest"], t["evento"], _pesos(ids), self.alpha)
            self.boot_[nome] = []
        self.boot_["A"] = []
        for _ in range(self.n_boot):
            sorteio = rng.choice(chaves, len(chaves))
            idx = np.concatenate([por_id[k] for k in sorteio])
            tb = t.iloc[idx]
            w = _pesos(tb["id_contrato"].to_numpy())
            for nome, cols in colunas.items():
                self.boot_[nome].append(_ajustar_ponderado(tb[cols], tb["rest"], tb["evento"], w, self.alpha))
            if self.tem_a_:
                ie = np.concatenate([por_id_est[k] for k in sorteio if k in por_id_est])
                eb = estado.iloc[ie]
                prep = Preparador()
                aft = LogNormalAFT(self.alpha, het=True).fit(prep.fit_transform(eb[["log_prazo"]]), eb["R"], eb["evento"])
                self.boot_["A"].append({"prep": prep, "b": aft.beta_, "g": aft.gama_, "ok": bool(aft.resultado_.success)})
        self.z_ = rng.standard_normal((self.n_boot, self.n_draws))
        self.u_ = rng.uniform(size=(self.n_boot, self.n_draws))
        self.convergiu = all(p["ok"] for p in self.completo_.values())
        return self

    def modelo_para(self, f: float, pct_pago) -> str:
        if self.tem_a_ and f < RITMO_F_MIN:
            return "A"
        pct_ok = pct_pago is not None and not pd.isna(pct_pago)
        return "M1" if (self.tem_m1_ and pct_ok and f >= RITMO_F_MIN) else "M0"

    def amostras_restante(self, prazo_dias: float, f: float, pct_pago=None) -> np.ndarray:
        """Amostras do tempo que falta, relativo ao prazo original (incerteza do ruído e dos parâmetros)."""
        nome = self.modelo_para(f, pct_pago)
        lp = np.log1p(prazo_dias)
        if nome == "A":
            mus, sig = [], []
            for p in self.boot_["A"]:
                z = float(p["prep"].transform(np.array([[lp]]))[0, 0])
                mus.append(p["b"][0] + p["b"][1] * z)
                sig.append(np.exp(p["g"][0] + p["g"][1] * z))
            mu, s = np.array(mus)[:, None], np.array(sig)[:, None]
            lo = norm.cdf((np.log(max(f, 1e-8)) - mu) / s)         # P(já terminou até f): descartada
            q = np.clip(lo + (1 - lo) * self.u_, 1e-9, 1 - 1e-9)
            return (np.exp(mu + s * norm.ppf(q)) - f).ravel()
        x = np.array([[lp, f] + ([float(pct_pago)] if nome == "M1" else [])])
        mus = []
        for p in self.boot_[nome]:
            mus.append(p["b"][0] + p["b"][1:] @ p["prep"].transform(x)[0])
        s = np.array([p["s"] for p in self.boot_[nome]])
        return np.exp(np.array(mus)[:, None] + s[:, None] * self.z_).ravel()

    def para_contrato(self, pct_pago=None, dias_aditivados: float = 0.0) -> "EstadoContrato":
        return EstadoContrato(self, pct_pago, dias_aditivados)


class EstadoContrato:
    """Adaptador: expõe a mesma interface de `ModeloObras` (tempo total relativo, condicional a
    "ainda aberta"), para que `previsao_contrato` e o app funcionem sem mudanças."""

    def __init__(self, modelo: ModeloRestante, pct_pago=None, dias_aditivados: float = 0.0):
        self.m, self.pct, self.adit = modelo, pct_pago, float(dias_aditivados or 0.0)
        self.n_eventos_, self.n_censurados_ = modelo.n_eventos_, modelo.n_censurados_
        self.convergiu = modelo.convergiu
        self._cache = {}

    def _s(self, prazo, ja):
        prazo, ja = float(np.atleast_1d(prazo)[0]), float(np.atleast_1d(ja)[0])
        k = (round(prazo, 3), round(ja, 6))
        if k not in self._cache:
            self._cache[k] = np.sort(self.m.amostras_restante(prazo, ja, self.pct))
        return self._cache[k], ja

    def modelo_usado(self, prazo, ja) -> str:
        return self.m.modelo_para(float(ja), self.pct)

    def prob_novo_aditivo(self, prazo, ja) -> dict | None:
        """{k: P(novo aditivo >= k dias)} ou None se a base não tem aditivos datados."""
        if not self.m.tem_d2_:
            return None
        return self.m.d2_.probabilidades(prazo, ja, self.adit, self.pct)

    def cdf_condicional(self, prazo, ja, t_rel):
        s, ja = self._s(prazo, ja)
        t = np.asarray(t_rel, dtype=float)
        return np.where(t <= ja, 0.0, np.searchsorted(s, t - ja, side="right") / len(s))

    def prob_exceder(self, prazo, ja, limite_rel):
        s, ja = self._s(prazo, ja)
        lim = float(np.atleast_1d(limite_rel)[0])
        if lim <= ja:
            return np.array([1.0])
        return np.array([1.0 - np.searchsorted(s, lim - ja, side="right") / len(s)])

    def quantil_condicional(self, prazo, ja, q):
        s, ja = self._s(prazo, ja)
        return np.array([ja + float(np.quantile(s, q))])


def treinar_restante(df_prep: pd.DataFrame, alpha: float = ALPHA_PADRAO) -> ModeloRestante | None:
    """Ajuste final do modelo do tempo que falta. None se houver poucos dados."""
    t = tabela_marcos(df_prep)
    if t["evento"].sum() < MIN_EVENTOS_PASSADO or t["id_contrato"].nunique() < 15:
        return None
    return ModeloRestante(alpha).fit(t, tabela_estado(df_prep))


def prever_em_andamento_restante(df_prep: pd.DataFrame, modelo: ModeloRestante, usar_pct: bool = True) -> pd.DataFrame:
    """Contratos em andamento (aptos): marcos de probabilidade, mediana, intervalo e chance de novo aditivo.

    `usar_pct=False` ignora o % pago (use quando a data de corte não é a da base, pois o % pago seria antigo).
    """
    a = df_prep[
        df_prep["grupo_modelagem"].eq("EM_ANDAMENTO_CENSURADO") & df_prep["flag_apto_modelagem"].eq(1)
    ].copy()
    if a.empty:
        return a
    col = coluna_pct_pago("hoje")
    linhas = []
    for _, r in a.iterrows():
        prazo, dec = float(r["prazo_original_dias"]), float(r["tempo_observado_dias"])
        pct = r[col] if (usar_pct and col in a.columns and pd.notna(r[col])) else None
        est = modelo.para_contrato(pct, r["dias_aditivados_app"])
        ja = dec / prazo
        p = previsao_contrato(est, prazo, dec, float(r["prazo_vigente_atual_dias"]), MARCOS_DIAS)
        usado = est.modelo_usado(prazo, ja)
        linha = {f"prob_ate_original_mais_{m['offset']}": m["prob_ate"] for m in p["original"]}
        linha.update({
            "prob_estourar_prazo_original": p["prob_estourar_original"],
            "prob_estourar_prazo_vigente": p["prob_estourar_vigente"],
            "duracao_mediana_dias": p["quantis"]["p50"],
            "dur_p10": p["quantis"]["p10"], "dur_p80": p["quantis"]["p80"], "dur_p90": p["quantis"]["p90"],
            "modelo_usado": usado,
            "confianca": ("baixa (início da obra)" if usado == "A"
                          else "baixa (sem parcelas)" if usado == "M0" and pct is None and usar_pct and modelo.tem_m1_
                          else "validada"),
        })
        novo = est.prob_novo_aditivo(prazo, ja)
        if novo is not None:
            linha.update({f"prob_novo_aditivo_{k}": v for k, v in novo.items()})
        linhas.append(linha)
    extra = pd.DataFrame(linhas, index=a.index)
    a = pd.concat([a, extra], axis=1)
    for nome, dur in (("termino_mediana", "duracao_mediana_dias"), ("termino_p10", "dur_p10"),
                      ("termino_p80", "dur_p80"), ("termino_p90", "dur_p90")):
        a[nome] = a["data_os"] + pd.to_timedelta(np.round(a[dur]), unit="D")
    return a.sort_values("prob_estourar_prazo_vigente", ascending=False)
