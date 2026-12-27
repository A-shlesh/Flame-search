"""Show the three calls in the terminal: find, inspect, open. The engine must be running on port 8787."""
import json, sys, time, urllib.error, urllib.request

query = " ".join(sys.argv[1:]) or "RFC 6265 cookie minimum bytes per cookie"
BOLD, YELLOW, GREY, END = "\033[1m", "\033[30;103m", "\033[90m", "\033[0m"


def call(path, **body):
    data = json.dumps({"contract": "agent-search/1", **body}).encode()
    request = urllib.request.Request("http://127.0.0.1:8787" + path, data, {"Content-Type": "application/json"})
    began = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            answer = json.load(reply)
    except urllib.error.HTTPError as error:
        answer = json.load(error)
    except OSError:
        sys.exit("The engine is not running. Start it first, then try again.")
    print(f"\n{YELLOW} POST {path} {END} {GREY}{time.monotonic() - began:.1f} s{END}")
    if "error" in answer:
        sys.exit(f"  {answer['error']['message']}")
    return answer


print(f"{BOLD}Question:{END} {query}")
results = call("/find", query=query, role=None, freshness=None)["results"]
if not results:
    sys.exit("  No source found.")
for item in results[:3]:
    print(f"  trust {item['trust']}  {item['url']}\n  {GREY}{item['why']}{END}")
url = results[0]["url"]
outline = call("/inspect", url=url, query=query)["outline"]
if not outline:
    sys.exit("  No readable section.")
for part in outline[:4]:
    print(f"  {part['tokens']:>4} tokens  {part['title']}  {GREY}{part['slice_id']}{END}")
content = call("/open", url=url, slice_id=outline[0]["slice_id"])["content"]
print("  " + content[:900].replace("\n", "\n  "))
