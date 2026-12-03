"""Plugin-local domain errors for ml29 (mapped to HTTP 422 via registry.extra_predict_exceptions).

Kept inside the plugin instead of app/domain/services/exceptions.py because this integration was
scoped to not modify app/domain (same approach as ml24, ml26 and ml38); they can be promoted to
the domain module in a later refactor.
"""


class SurplusInputContractError(ValueError):
    """Raised when a batch file lacks any of the 15 predictor columns of the memoria (4.3).

    The original predictor stops with ``ValueError("Faltan columnas predictoras: …")``.
    """


class NonPositiveAssignedRawMaterialError(ValueError):
    """Raised when ``cantidad_mp_asignada_kg`` is missing, zero or negative.

    The model estimates the surplus as a fraction of the assigned raw material and converts it
    back to kg multiplying by it; the delivered trainer rejects non-positive values with
    "La materia prima asignada debe ser positiva." (trainer._relative_target).
    """
