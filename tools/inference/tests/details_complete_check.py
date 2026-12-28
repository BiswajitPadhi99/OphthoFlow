import sys, os, yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import registry

def main():
    wired = [t.tool_name for t in registry.list_tools()]
    missing = []
    for name in wired:
        m = yaml.safe_load(open(f"manifests/{name}.yaml"))
        d = m.get("details")
        if not d or not all(k in d for k in ("summary", "input", "output")):
            missing.append(name)
    assert not missing, f"manifests missing details: {missing}"
    d = registry.describe(wired[0])
    assert d["details"] and "summary" in d["details"]
    print(f"all {len(wired)} wired tools have details{{summary,input,output}}")
    print("ALL PASS")

if __name__ == "__main__":
    main()
