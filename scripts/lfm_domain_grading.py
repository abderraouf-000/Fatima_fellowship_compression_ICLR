"""Task grading adapters. Program execution requires the old isolated CPU gate.

Never call score() on untrusted responses outside bounded CPU grading workers.
Tests in this repository use only fixed, known fixtures.
"""
import json
import re
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"src/domain_eval_vendor"))
from src.mixed_domain_pruning.calibration import canonical_hash


def json_text(text):
    text=text.strip()
    if text.startswith("```"):
        match=re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```",text,re.S)
        if not match: raise ValueError("Invalid JSON fence")
        text=match.group(1).strip()
    return json.loads(text)


def entity_set(items, length):
    if not isinstance(items,list): raise ValueError("Expected entity array")
    result=set()
    for item in items:
        if not isinstance(item,dict) or set(item)!={"start","end","type"}:
            raise ValueError("Invalid entity fields")
        a,b,t=item["start"],item["end"],item["type"]
        if type(a)is not int or type(b)is not int or not 0<=a<b<=length or t not in ("PER","ORG","LOC","MISC"):
            raise ValueError("Invalid entity span/type")
        if (a,b,t) in result: raise ValueError("Duplicate entity")
        result.add((a,b,t))
    return result


def python_code(text):
    match=re.fullmatch(r"\s*```(?:python|py)?\s*\n(.*?)\n```\s*",text,re.S)
    return match.group(1) if match else text


def score(domain, example, response, *, isolated_code=False):
    raw=example["raw"]
    parsed=response["parsed"]
    if response["item_id"]!=example["id"]:
        raise ValueError("Question/response mismatch")
    complete=parsed["status"]=="complete" and response["stop_reason"]=="eos"
    text=parsed.get("final_text") or ""
    if len(text.encode())>1024**2: raise ValueError("Oversized response")
    if not complete:
        failure={"passed":False,"reason":"incomplete_or_missing_final"}
        if domain=="entity_extraction":
            from scripts.lfm_domain_data import entities
            failure.update(tp=0,fp=0,fn=len(entities(raw)),format_failure=True)
        if domain=="instruction_following": failure["instructions"]=[False]*len(raw["instruction_id_list"])
        return failure
    if domain in ("science","commonsense"):
        label=text.strip()
        return {"passed":label==example["answer"],"reason":"strict_final_choice","prediction":label}
    if domain=="entity_extraction":
        from scripts.lfm_domain_data import entities
        gold=entity_set(entities(raw),len(raw["tokens"]))
        try: prediction=entity_set(json_text(text),len(raw["tokens"]))
        except (ValueError,TypeError,KeyError):
            return {"passed":False,"tp":0,"fp":0,"fn":len(gold),"format_failure":True}
        return {"passed":prediction==gold,"tp":len(prediction&gold),"fp":len(prediction-gold),"fn":len(gold-prediction),"format_failure":False}
    if domain=="math":
        from math_verify import parse,verify,LatexExtractionConfig,ExprExtractionConfig
        gold=parse("$"+str(example["answer"])+"$",extraction_config=[LatexExtractionConfig()])
        pred=parse(text,extraction_config=[LatexExtractionConfig(),ExprExtractionConfig()])
        if not gold: raise ValueError("Reference math answer could not be parsed")
        return {"passed":bool(verify(gold,pred)),"reason":"math_verify_0.8.0"}
    if domain=="instruction_following":
        from instruction_following_eval.evaluation_lib import InputExample,test_instruction_following_strict
        from langdetect import DetectorFactory
        DetectorFactory.seed=1234
        inp=InputExample(key=raw["key"],instruction_id_list=raw["instruction_id_list"],prompt=raw["prompt"],kwargs=raw["kwargs"])
        outcome=test_instruction_following_strict(inp,{inp.prompt:text})
        return {"passed":outcome.follow_all_instructions,"instructions":outcome.follow_instruction_list,"reason":"official_IFEval_strict"}
    if domain=="tool_calling":
        from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
        from bfcl_eval.constants.enums import Language
        try:
            payload=json_text(text.removeprefix("<functioncall>").strip())
            if not isinstance(payload,dict) or set(payload)!={"name","arguments"} or not isinstance(payload["name"],str) or not isinstance(payload["arguments"],dict):
                raise ValueError("Expected one function call")
            outcome=ast_checker(raw["function"],[{payload["name"]:payload["arguments"]}],raw["ground_truth"],Language.PYTHON,"simple_python","lfm")
        except (ValueError,TypeError,KeyError):
            return {"passed":False,"reason":"invalid_function_call"}
        return {"passed":bool(outcome["valid"]),"reason":"pinned_BFCL_simple_AST_custom_JSON_adapter","details":outcome}
    if domain=="coding":
        from scripts.lfm_pilot_code_grader import require_isolated_runtime,run_case
        uid,gid=require_isolated_runtime(explicitly_requested=isolated_code)
        code=python_code(text)
        if len(code.encode())>65536:return {"passed":False,"reason":"oversized_program"}
        case={"case_id":"domain_case","item_id":example["id"],"response_sha256":canonical_hash(response),"code":code,"test":raw["test"],"entry_point":raw["entry_point"]}
        outcome=run_case(case,uid,gid)
        return {"passed":outcome["passed"],"reason":"original_HumanEval_tests_bounded_supervisor","details":outcome}
    raise ValueError("Unknown domain")
