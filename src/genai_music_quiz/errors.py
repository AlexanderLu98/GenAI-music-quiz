class PipelineError(Exception):
    code = "pipeline_error"


class ValidationError(PipelineError):
    code = "validation_error"


class TranslationError(PipelineError):
    code = "translation_error"


class PolicyGateError(PipelineError):
    code = "policy_gate_error"


class PersistenceError(PipelineError):
    code = "persistence_error"
