"""Post-hoc diagnostic extraction v1; no answer repairs or execution.

Keep strict-format results separately. Apply these rules to every method.
Reject ambiguous multiple blocks/calls and nonliteral tool arguments.
"""
import ast
import copy
import json
import re

POLICY = 'diagnostic_wrapper_extraction_v1'

def extract(domain, text):
    if len(text.encode()) > 65536: raise ValueError('Oversized answer')
    text = text.strip()
    if domain == 'coding':
        blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)\n```', text, re.S)
        if text.count('```') != 2 or len(blocks) != 1:
            raise ValueError('Exactly one Python code block required')
        return blocks[0]
    if domain != 'tool_calling': raise ValueError('Unsupported domain')
    if text.startswith('<functioncall>'):
        body = text[len('<functioncall>'):].strip()
        if body.endswith('</functioncall>'): body = body[:-len('</functioncall>')].strip()
        payload = json.loads(body)
    elif text.startswith('<|tool_call_start|>') and text.endswith('<|tool_call_end|>'):
        body = text[len('<|tool_call_start|>'):-len('<|tool_call_end|>')]
        node = ast.parse(body, mode='eval').body
        if not isinstance(node, ast.List) or len(node.elts) != 1: raise ValueError('One call required')
        call = node.elts[0]
        if not isinstance(call, ast.Call) or call.args: raise ValueError('Named arguments required')
        parts = []; name = call.func
        while isinstance(name, ast.Attribute):
            parts.append(name.attr); name = name.value
        if not isinstance(name, ast.Name): raise ValueError('Invalid function name')
        parts.append(name.id)
        arguments = {}
        for kw in call.keywords:
            if kw.arg is None or kw.arg in arguments: raise ValueError('Duplicate/expanded argument')
            arguments[kw.arg] = ast.literal_eval(kw.value)
        payload = {'name': '.'.join(reversed(parts)), 'arguments': arguments}
    else: raise ValueError('Unrecognized call wrapper')
    if not isinstance(payload, dict) or set(payload) != {'name', 'arguments'}:
        raise ValueError('Invalid call fields')
    if not isinstance(payload['name'], str) or not isinstance(payload['arguments'], dict):
        raise ValueError('Invalid call types')
    return '<functioncall>' + json.dumps(payload, allow_nan=False)

def extracted_case(case):
    result = copy.deepcopy(case)
    r = result['response']
    if r['stop_reason'] != 'eos' or r['parsed']['status'] != 'complete':
        raise ValueError('Incomplete answer')
    r['parsed']['final_text'] = extract(r['domain'], r['parsed']['final_text'])
    return result
