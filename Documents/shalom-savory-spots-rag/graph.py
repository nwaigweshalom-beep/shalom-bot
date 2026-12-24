import os
import re
from datetime import datetime, timezone, timedelta
from dotenv import load_dotenv
from langgraph.graph import START, END, StateGraph, MessagesState
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage

load_dotenv()
model_llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.getenv("GROQ_API_KEY"), temperature=0.0)

MENU_BY_DAY = {
    "Monday": ["jollof", "fried rice", "egusi"],
    "Tuesday": ["white rice", "ogbono", "catfish"],
    "Wednesday": ["ofada", "bitterleaf", "goat meat"],
    "Thursday": ["jollof", "oha", "grilled fish"],
    "Friday": ["fried rice", "okro", "grilled fish"],
    "Saturday": ["white rice", "egusi", "grilled chicken"],
    "Sunday": [],
}
DISH_DAY_TEXT = {
    "jollof": "Monday and Thursday", "fried rice": "Monday and Friday", "egusi": "Monday and Saturday",
    "white rice": "Tuesday and Saturday", "ogbono": "Tuesday", "catfish": "Tuesday",
    "ofada": "Wednesday", "bitterleaf": "Wednesday", "goat meat": "Wednesday",
    "oha": "Thursday", "grilled fish": "Thursday and Friday", "okro": "Friday",
    "grilled chicken": "Saturday",
}
PRICES = {
    "jollof": 3500, "fried rice": 3500, "egusi": 3000,
    "white rice": 3200, "ogbono": 2800, "catfish": 4500,
    "ofada": 4000, "bitterleaf": 3000, "goat meat": 4000,
    "oha": 3000, "grilled fish": 5500, "okro": 2500, "grilled chicken": 5000,
    "fanta": 1000, "coca-cola": 1000, "coke": 1000, "sprite": 1000,
    "maltina": 1500, "amstel": 1500, "bottled water": 500, "water": 500,
    "orange juice": 2000,
}
DELIVERY_AREAS = {
    "alihami": {"fee": 1500, "time": "30mins"},
    "agbor-nta": {"fee": 2000, "time": "1hr"},
    "boji": {"fee": 1500, "time": "30mins"},
    "agbor town": {"fee": 500, "time": "30-45 mins"},
    "within agbor": {"fee": 500, "time": "30-45 mins"},
}
DRINKS = ["fanta", "coke", "coca-cola", "sprite", "maltina", "amstel", "bottled water", "water", "orange juice"]
PAYMENT_ACCOUNTS = {"POS": "0XXXXXXX", "Transfer": "0XXXXXXX - Shalom Savory Spots", "Cash": "Pay on delivery / pickup"}

class State(MessagesState):
    name: str
    delivery_location: str
    order_type: str
    payment_method: str
    payment_shown: bool
    total: int
    order_history: str
    blocked_dish: str
    menu_context: str

def today_name():
    return (datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%A")

def fix_typos(t):
    t = t.lower()
    reps = {"jellof":"jollof","jolof":"jollof","jollof rice":"jollof","obono":"ogbono","gussy":"egusi","alfada":"ofada","ofada rice":"ofada","cat fish":"catfish","aliyami":"alihami","abonta":"agbor-nta","panther":"fanta","panta":"fanta","extra":"add"}
    for k, v in reps.items():
        t = t.replace(k, v)
    return t

def get_qty(text, dish):
    for w, n in {"one":1,"two":2,"three":3,"four":4,"five":5}.items():
        text = re.sub(rf"\b{w}\b", str(n), text)
    m = re.search(r"(\d+)\s*(?:packs?|portions?|plates?|x)?\s*(?:of\s+)?" + re.escape(dish), text)
    return int(m.group(1)) if m else 1

def save_name(state: State):
    last = state["messages"][-1].content.lower().strip()
    if "my name is" in last:
        return {"name": last.split("my name is")[-1].strip().split()[0].strip(".,!").capitalize()}
    return {}

def calculate(state: State):
    last = fix_typos(state["messages"][-1].content)
    total = state.get("total", 0) or 0
    history = state.get("order_history", "") or ""
    order_type = state.get("order_type", "") or ""
    location = state.get("delivery_location", "") or ""
    payment = state.get("payment_method", "") or ""
    shown = state.get("payment_shown", False) or False
    blocked = ""

    if "thank" in last:
        return {"blocked_dish": ""}
    if last.strip() in ["paid","i have paid","i've paid","i have transferred"]:
        return {"payment_shown": True, "blocked_dish": ""}
    if total > 0 and history and order_type and not payment:
        if "pos" in last: return {"payment_method":"POS","payment_shown":False,"blocked_dish":""}
        if "transfer" in last: return {"payment_method":"Transfer","payment_shown":False,"blocked_dish":""}
        if "cash" in last: return {"payment_method":"Cash","payment_shown":False,"blocked_dish":""}
    if any(x in last for x in ["cancel everything","cancel all","start over"]) or (("cancel my order" in last or "cancel the order" in last) and "i want" not in last and "instead" not in last):
        return {"total":0,"order_history":"","delivery_location":"","order_type":"","payment_method":"","payment_shown":False,"blocked_dish":""}
    if "cancel" in last and ("i want" in last or "instead" in last):
        total, history, order_type, location, payment = 0, "", "", "", ""
        last = "i want " + (last.split("i want")[-1] if "i want" in last else last.split("instead")[-1])

    is_question = any(x in last for x in ["do you have","do you serve","is there","what do you have","menu for today","what is on"])
    is_ordering = any(x in last for x in ["give me","i want","i need","add","order","get me","bring me","can i get","can i have","i'll take","i will take"])
    if is_question and not is_ordering:
        # check if they asked for off-day dish
        for dish in PRICES:
            if dish in last and dish not in DRINKS and dish not in MENU_BY_DAY.get(today_name(), []):
                blocked = dish
        return {"blocked_dish": blocked}

    if "pickup" in last or "pick up" in last or "i will come" in last:
        order_type, location = "pickup", "pickup"
        m = re.search(r"Delivery .*? = N(\d+)", history)
        if m:
            total -= int(m.group(1))
            history = re.sub(r"\s*\|\s*Delivery .*? = N\d+", "", history)
    if "delivery" in last and history:
        order_type = "delivery"

    today_dishes = MENU_BY_DAY.get(today_name(), [])
    allow_off_day = any(x in last for x in ["yes add","add it anyway","still want","yes i want","give me anyway"])
    new_items, food_add = [], 0

    if is_ordering:
        for dish, price in PRICES.items():
            if dish not in last:
                continue
            if dish == "water" and "bottled water" in last:
                continue
            if dish == "coke" and "coca-cola" in last:
                continue
            if dish not in DRINKS and dish not in today_dishes and not allow_off_day:
                blocked = dish
                continue
            qty = get_qty(last, dish)
            food_add += price * qty
            new_items.append(f"{qty} x {dish} = N{price*qty}")

    delivery_fee = 0
    for area, details in DELIVERY_AREAS.items():
        if area in last and "Delivery" not in history:
            location, order_type = area, "delivery"
            delivery_fee = 0 if (total + food_add) > 10000 else details["fee"]
            break

    total = total + food_add + delivery_fee
    if new_items:
        history = (history + " | " + ", ".join(new_items)).strip(" |")
    if delivery_fee > 0:
        history += f" | Delivery {location} = N{delivery_fee}"

    return {"total":total,"order_history":history,"order_type":order_type,"delivery_location":location,"payment_method":payment,"payment_shown":shown,"blocked_dish":blocked}

def chat(state: State):
    name = state.get("name","") or ""
    display = f" {name}" if name else ""
    total = state.get("total",0) or 0
    history = state.get("order_history","") or ""
    order_type = state.get("order_type","") or ""
    location = state.get("delivery_location","") or ""
    payment = state.get("payment_method","") or ""
    shown = state.get("payment_shown",False)
    blocked = state.get("blocked_dish","") or ""
    last = state["messages"][-1].content
    low = last.lower()
    today = today_name()
    today_menu = ", ".join([d.capitalize() for d in MENU_BY_DAY.get(today,[])]) or "Closed today"

    # All these replies na Python, LLM no fit hallucinate here
    if low.strip() in ["paid","i have paid","i've paid","i have transferred"]:
        return {"messages":[AIMessage(content=f"Alright sir{display}, thank you for your patronage! Enjoy your meal!")]}
    if payment and not shown and any(x in low for x in ["pos","transfer","cash"]):
        if payment == "Cash":
            return {"messages":[AIMessage(content="Okay sir, Cash, no problem. Please pay on delivery / pickup. Thank you for your patronage!")]}
        return {"messages":[AIMessage(content=f"Okay sir, here is the {payment} account: {PAYMENT_ACCOUNTS[payment]}. Please let me know when you have paid.")]}
    if "thank" in low:
        return {"messages":[AIMessage(content=f"You're welcome{display}, enjoy your meal! Thank you for choosing Shalom Savory Spots.")]}
    if blocked:
        return {"messages":[AIMessage(content=f"Sorry sir{display}, we do not have {blocked.capitalize()} today. {blocked.capitalize()} is only on {DISH_DAY_TEXT.get(blocked,'another day')}. Today we have {today_menu}. Would you like anything else, or should I add it anyway? Please say 'Yes, add it anyway'.")]}
    if any(x in low for x in ["cancel everything","cancel my order","cancel the order"]) and "i want" not in low:
        return {"messages":[AIMessage(content=f"Okay sir{display}, I have cancelled your order. What is the problem? Today we have {today_menu}. Would you like to order anything?")]}
    if history and not order_type and any(x in low for x in ["give me","i want","add","order"]):
        return {"messages":[AIMessage(content=f"Okay sir{display}, {history}. Your total is N{total}. Are you coming for pickup or delivery?")]}
    if history and order_type == "delivery" and not location:
        return {"messages":[AIMessage(content="Please send us your location for delivery.")]}
    if history and (order_type == "pickup" or (order_type == "delivery" and location)) and not payment:
        return {"messages":[AIMessage(content=f"Okay sir{display}, {history}. Your total is N{total}. Are you paying with Transfer or Cash or POS?")]}
    if any(x in low for x in ["hello","hi","good morning","good afternoon","my name is"]):
        return {"messages":[AIMessage(content=f"Hello{display}, welcome to Shalom Savory Spots! What can I offer you today? Today's menu is: {today_menu}.")]}
    if any(x in low for x in ["menu","what do you have","what is on"]):
        return {"messages":[AIMessage(content=f"Sir{display}, today's menu is: {today_menu}. What would you like to order?")]}
        # Unknown item - Python answer, LLM no enter
    if any(x in low for x in ["do you have","do you sell","do you sale","do you serve"]):
        found = any(d in low for d in PRICES)
        if not found:
            return {"messages":[AIMessage(content=f"Sorry sir{display}, we do not sell that here. We are Shalom Savory Spots, we only sell food and drinks. Today we have {today_menu}. What would you like to order?")]}
    # Only here LLM fit talk, and prompt short with lock
    prompt = f"""You are a polite waiter for Shalom Savory Spots. Proper English only.
Today is {today}. Today's menu ONLY: {today_menu}
Order: {history}
Total from Python, use exactly if you mention it: N{total}
User said: {last}
Never invent dish, price, or service. If you don't know, say: "Sorry sir, I don't have that information. Today we have {today_menu}."
Keep reply short, 2 sentences max."""
    return {"messages":[model_llm.invoke(prompt)]}

graph = StateGraph(State)
graph.add_node("save_name", save_name)
graph.add_node("calculate", calculate)
graph.add_node("chat", chat)
graph.add_edge(START, "save_name")
graph.add_edge("save_name", "calculate")
graph.add_edge("calculate", "chat")
graph.add_edge("chat", END)
app = graph.compile()