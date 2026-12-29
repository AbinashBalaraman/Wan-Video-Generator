"""Prepare an existing local ComfyUI API-format Wan workflow, optionally enqueue it on loopback."""
import argparse
import json
from pathlib import Path
import sys
import urllib.request
import urllib.error

def prepare(graph, node, prompt, *, field="text"):
    if not isinstance(graph,dict) or not graph or "nodes" in graph:
        raise ValueError("Export an API-format workflow (node-ID map), not editor canvas JSON.")
    if not all(isinstance(v,dict) and isinstance(v.get("class_type"), str) and isinstance(v.get("inputs"),dict) for v in graph.values()):
        raise ValueError("Missing API node class_type/inputs.")
    if node not in graph or not isinstance(graph[node]["inputs"].get(field),str):
        raise ValueError("Prompt target must point to an existing string input on an exact node ID.")
    if not prompt.strip():raise ValueError("Empty prompt.")
    result=dict(graph)
    result[node]={**graph[node],"inputs":{**graph[node]["inputs"],field:prompt}}
    return result


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args): return None


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("workflow",type=Path);p.add_argument("--node",required=True)
    p.add_argument("--field",default="text");p.add_argument("--prompt",required=True)
    p.add_argument("--output",type=Path);p.add_argument("--submit",action="store_true")
    p.add_argument("--port",type=int,default=8188)
    a=p.parse_args(argv)
    try:
        g=prepare(json.loads(a.workflow.read_text(encoding="utf-8")),a.node,a.prompt,field=a.field)
        body=json.dumps({"prompt":g}).encode("utf-8")
        if a.output:
            with a.output.open("xb") as out:out.write(body+b"\n")
        if not a.submit:
            if not a.output:print(body.decode())
            return 0
        if not 1<=a.port<=65535:raise ValueError("Invalid loopback port.")
        request=urllib.request.Request(f"http://127.0.0.1:{a.port}/prompt",data=body,headers={"Content-Type":"application/json"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect()).open(request,timeout=15) as r:
            result=json.load(r)
        if not result.get("prompt_id"):raise ValueError("ComfyUI did not confirm queue acceptance.")
        print(json.dumps({"status":"queued","prompt_id":result["prompt_id"]}));return 0
    except (OSError,ValueError,TypeError) as exc:
        print(f"WanGen: {exc}",file=sys.stderr);return 2

if __name__=="__main__":raise SystemExit(main())
