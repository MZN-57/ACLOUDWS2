from pathlib import Path
from app.core.config import get_settings
from app.services.ai_model import load_inference_model, run_full_pipeline

_model_bundle = None


def _get_model_bundle():
    global _model_bundle
    if _model_bundle is not None:
        return _model_bundle

    settings = get_settings()
    model_path = Path(settings.model_dir).resolve().as_posix()
    _model_bundle = load_inference_model(model_path, settings.base_model_name)
    return _model_bundle

def resume_analyze(text: str):
    """
    Analyze resume text and extract structured information.
    
    Args:
        text (str): Extracted text from resume file
        
    Returns:
        dict: Structured information including personal info, skills, projects, etc.
    """
    tok, mdl, lbl_cfg = _get_model_bundle()
    result, _, _ = run_full_pipeline(text, tok, mdl, lbl_cfg, min_confidence=0.3)
    return result