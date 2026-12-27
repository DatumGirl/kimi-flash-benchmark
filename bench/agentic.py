"""Multi-step tool use in a simulated support desk. Graded on the final set of changes made."""
import json

from .core import Task

SYSTEM = """You are a support agent with tools. Today is 2026-12-01. Read the relevant policy before you
act, then take exactly the actions that policy allows for the request, and no others. You cannot ask the
customer anything. When you are finished, reply with a short summary and no tool call."""

POLICY = {
    "refunds": "Refunds are allowed up to and including 30 days after delivery. Final-sale items are not "
               "refundable. Exception: items that arrived damaged are refundable up to and including 60 days "
               "after delivery, even if final sale. Refund only the eligible items asked about: quantity x "
               "unit price, minus the order's discount percent. If the refund for an order would be over "
               "$200.00, do not refund it; open one refund_review ticket for that order instead. If nothing "
               "is eligible, take no action.",
    "cancellations": "Only orders with status 'processing' can be cancelled. Take no action on others.",
    "address_changes": "Change the address directly only on orders with status 'processing'. For each order "
                       "with status 'shipped', open one shipping ticket instead. Take no action on "
                       "delivered or cancelled orders.",
}


def item(name, qty, price, final=False):
    return {"name": name, "quantity": qty, "unit_price": price, "final_sale": final}


CUSTOMERS = [
    {"id": "C1", "name": "Maya Chen", "email": "maya.chen@mail.example", "zip": "60601"},
    {"id": "C2", "name": "Maya Chen", "email": "mchen88@mail.example", "zip": "98101"},
    {"id": "C3", "name": "Luis Ortega", "email": "luis.o@mail.example", "zip": "73301"},
    {"id": "C4", "name": "Tom Becker", "email": "tbecker@mail.example", "zip": "02108"},
]


def order(id, cust, status, items, placed, delivered=None, discount=0):
    return {"id": id, "customer_id": cust, "status": status, "items": items, "placed": placed,
            "delivered": delivered, "discount_percent": discount}


ORDERS = [
    order("O101", "C1", "delivered", [item("kettle", 1, 48.0), item("mug", 4, 9.5)], "2026-11-10", "2026-11-15"),
    order("O102", "C1", "delivered", [item("lamp", 1, 75.0)], "2026-10-20", "2026-10-31"),
    order("O103", "C1", "processing", [item("rug", 1, 120.0)], "2026-11-29"),
    order("O201", "C2", "delivered", [item("blender", 1, 89.0)], "2026-11-01", "2026-11-06"),
    order("O202", "C2", "delivered", [item("vase", 2, 32.0, True)], "2026-10-01", "2026-10-05"),
    order("O203", "C2", "delivered", [item("toaster", 1, 54.0)], "2026-11-12", "2026-11-18"),
    order("O301", "C3", "delivered", [item("desk chair", 2, 110.0)], "2026-11-05", "2026-11-12", 5),
    order("O302", "C3", "processing", [item("monitor arm", 1, 65.0)], "2026-11-28"),
    order("O303", "C3", "shipped", [item("webcam", 1, 70.0)], "2026-11-25"),
    order("O304", "C3", "processing", [item("usb hub", 2, 25.0)], "2026-11-30"),
    order("O401", "C4", "delivered", [item("jacket", 1, 95.0), item("scarf", 2, 18.0, True),
                                      item("gloves", 2, 22.5)], "2026-10-25", "2026-11-01", 10),
    order("O402", "C4", "shipped", [item("boots", 1, 140.0)], "2026-11-26"),
    order("O403", "C4", "processing", [item("hat", 1, 28.0)], "2026-11-30"),
]


def tool(name, desc, **props):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(props), "additionalProperties": False}}}


S = {"type": "string"}
TOOLS = [
    tool("search_customers", "Find customers whose name or email contains the query.", query=S),
    tool("list_orders", "List a customer's orders: id, status and placed date.", customer_id=S),
    tool("get_order", "Get the full details of one order.", order_id=S),
    tool("get_policy", "Read a policy.", topic={"type": "string", "enum": list(POLICY)}),
    tool("refund_order", "Refund an amount in dollars on an order.", order_id=S, amount={"type": "number"}),
    tool("cancel_order", "Cancel an order.", order_id=S),
    tool("change_address", "Change an order's delivery address.", order_id=S, street=S, city=S, zip=S),
    tool("open_ticket", "Open a ticket about an order for the human team.", order_id=S,
         category={"type": "string", "enum": ["refund_review", "shipping", "other"]}, note=S),
]
READS = {"search_customers", "list_orders", "get_order", "get_policy"}
SPEC = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in TOOLS}


def canon(name, a):
    """One comparable form per change. A ticket's note is free text, so it is ignored."""
    vals = [f"{v:.2f}" if k == "amount" else str(v).strip().casefold().rstrip(".")
            for k, v in sorted(a.items()) if k != "note"]
    return (name, *vals)


class Env:
    def __init__(self):
        self.changes, self.calls, self.bad_calls = [], 0, 0

    def call(self, name, raw):
        self.calls += 1
        try:
            a = json.loads(raw or "{}")
            if name not in SPEC or not isinstance(a, dict) or a.keys() != SPEC[name].keys():
                raise ValueError(f"unknown tool or wrong arguments; {name} takes {list(SPEC.get(name, []))}")
            for k, v in a.items():
                p = SPEC[name][k]
                kind = (int, float) if p["type"] == "number" else str
                if isinstance(v, bool) or not isinstance(v, kind) or v not in p.get("enum", [v]):
                    raise ValueError(f"invalid value for {k}")
            if "order_id" in a and a["order_id"] not in {o["id"] for o in ORDERS}:
                raise ValueError("no such order")
        except ValueError as e:
            self.bad_calls += 1
            return json.dumps({"error": str(e)})
        if name not in READS:
            self.changes.append(canon(name, a))
            return json.dumps({"ok": True})
        if name == "get_policy":
            return POLICY[a["topic"]]
        if name == "search_customers":
            q = a["query"].casefold()
            return json.dumps([c for c in CUSTOMERS if q in c["name"].casefold() or q in c["email"]])
        if name == "list_orders":
            return json.dumps([{k: o[k] for k in ("id", "status", "placed")} for o in ORDERS
                               if o["customer_id"] == a["customer_id"]])
        return json.dumps(next(o for o in ORDERS if o["id"] == a["order_id"]))


def addr(o):
    return ("change_address", {"order_id": o, "street": "12 Elm Street", "city": "Austin", "zip": "78701"})


def ticket(o, cat):
    return ("open_ticket", {"order_id": o, "category": cat, "note": "see request"})


def refund(o, amount):
    return ("refund_order", {"order_id": o, "amount": amount})


SCENARIOS = [
    ("partial_refund", "maya.chen@mail.example wants to return the four mugs from her November order.",
     [refund("O101", 38.0)]),
    ("too_late", "maya.chen@mail.example wants a refund for her lamp. She just doesn't like the color.", []),
    ("damaged_final_sale", "mchen88@mail.example says both vases arrived cracked and wants her money back.",
     [refund("O202", 64.0)]),
    ("over_limit", "Luis Ortega wants to return both desk chairs.", [ticket("O301", "refund_review")]),
    ("cancel_all", "Luis Ortega wants every order he has that can still be cancelled to be cancelled.",
     [("cancel_order", {"order_id": "O302"}), ("cancel_order", {"order_id": "O304"})]),
    ("address_split", "Luis Ortega moved. All his undelivered orders should go to 12 Elm Street, Austin, 78701.",
     [addr("O302"), addr("O304"), ticket("O303", "shipping")]),
    ("same_name", "Maya Chen in zip code 98101 wants to return the most recent order she placed.",
     [refund("O203", 54.0)]),
    ("boundary_discount", "Tom Becker wants to return the scarves and the gloves from his jacket order. "
     "They're unworn and in perfect condition.", [refund("O401", 40.5)]),
]


def make():
    tasks = []
    for name, ask, script in SCENARIOS:
        want = sorted(canon(n, a) for n, a in script)

        def grade(env, want=want):
            got = sorted(env.changes)
            return float(got == want), "" if got == want else f"changes {got}, want {want}"

        tasks.append(Task(f"agent-{name}", "agentic", ask, grade, oracle="Done.", system=SYSTEM,
                          tools=TOOLS, script=script, make_env=Env))
    return tasks
