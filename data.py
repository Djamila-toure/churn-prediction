"""Génère un jeu de données SYNTHÉTIQUE de clients télécom (aucune donnée réelle)."""
import numpy as np
import pandas as pd


def generate(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    contract = rng.choice(["mensuel", "1 an", "2 ans"], n, p=[0.55, 0.25, 0.20])
    monthly = np.round(rng.normal(65, 25, n).clip(15, 130), 2)
    support_calls = rng.poisson(1.5, n)
    internet = rng.choice(["fibre", "adsl", "aucun"], n, p=[0.45, 0.4, 0.15])
    paperless = rng.integers(0, 2, n)
    # probabilité de départ : règle cachée + bruit
    z = (-0.8 - 0.04 * tenure + 0.015 * (monthly - 65) + 0.35 * support_calls
         + np.where(contract == "mensuel", 1.1, np.where(contract == "1 an", 0.0, -0.9))
         + np.where(internet == "fibre", 0.3, 0.0) + 0.2 * paperless)
    p = 1 / (1 + np.exp(-z))
    churn = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"anciennete_mois": tenure, "contrat": contract, "facture_mensuelle": monthly,
                         "appels_support": support_calls, "internet": internet,
                         "facture_dematerialisee": paperless, "depart": churn})
