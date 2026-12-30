"""Exploratory fusion; never represent unvalidated weights as a verdict."""
import math


def fuse_scores(visual=None, audio=None):
    scores={}
    for name,score in (("visual",visual),("audio",audio)):
        if score is not None:
            if not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1:
                raise ValueError(f"Invalid {name} score")
            scores[name]=float(score)
    if not scores:
        return {"status":"inconclusive","score":None,"reason":"No supported model evidence."}
    if len(scores)==1:
        return {"status":"single_modality","score":None,"reason":"Only one modality was scored; no multimodal fusion."}
    return {"status":"experimental_fusion","score":sum(scores.values())/2,
            "disagreement":(scores["visual"]>=.5)!=(scores["audio"]>=.5),
            "reason":"Equal-weight arithmetic baseline; weights and threshold are not validated on aligned audiovisual data."}
