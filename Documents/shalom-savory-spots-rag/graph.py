import os
import re
from datetime import datetime, timezone, timedelta
from dotenv import load_dotenv
from langgraph.graph import START, END, StateGraph, MessagesState
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
model_llm = ChatGroq(model="openai/gpt-oss-20b", api_key=api_key, temperature=0.0)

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
    "oha": 3000, "grilled fish": 5500, "okro": 2500,
    "grilled chicken": 5000,
    "fanta": 1000, "coke": 1000, "coca-cola": 1000, "sprite": 1000,
    "maltina": 1500, "amstel": 1500, "bottled water": 500, "water": 500,
    "orange juice": 2000,
}
DELIVERY_AREAS = {
    "alihami": {"fee": 1500, "time": "30mins"},
    "aliyami": {"fee": 1500, "time": "30mins"},
    "agbor-nta": {"fee": 2000, "time": "1hr"},
    "abonta": {"fee": 2000, "time": "1hr"},
    "boji": {"fee": 1500, "time": "30mins"},
    "agbor town": {"fee": 500, "time": "30-45 mins"},
    "within agbor": {"fee": 500, "time": "30-45 mins"},
}
DRINKS = ["fanta", "coke", "coca-cola", "sprite", "maltina", "amstel", "bottled water", "water", "orange juice"]
# *** REPLACE WITH YOUR REAL NUMBERS LATER ***
PAYMENT_ACCOUNTS = {"POS": "0XXXXXXX", "Transfer": "0XXXXXXX - Shalom Savory Spots", "Cash": "Pay on delivery / pickup"}

print("Reading PDF + Indexing...")
pdf_path = os.path.join(os.path.dirname(__file__), "shalom_savory_spots.pdf")
loader = PyPDFLoader(pdf_path)
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.from_documents(chunks, embeddings)
retriever = db.as_retriever(search_kwargs={"k": 5})
print("Index ready!")

class State(MessagesState):
    name: str
    delivery_location: str
    order_type: str
    payment_method: str
    payment_shown: bool
    total: int
    menu_context: str
    order_history: str

def fix_typos(t):
    t = t.lower()
    t = t.replace("jellof", "jollof").replace("jolof", "jollof").replace("jelof", "jollof")
    t = t.replace("jollof rice", "jollof").replace("pacs", "packs").replace("pac", "packs")
    t = t.replace("obono", "ogbono").replace("oborno", "ogbono").replace("ogbono soup", "ogbono")
    t = t.replace("gussy", "egusi").replace("gusi", "egusi")
    t = t.replace("alfada", "ofada").replace("ofada rice", "ofada")
    t = t.replace("egusi soup", "egusi").replace("catfish pepper soup", "catfish").replace("cat fish", "catfish")
    t = t.replace("aliyami", "alihami").replace("abonta", "agbor-nta")
    t = t.replace("extra", "add").replace("panther", "fanta").replace("panta", "fanta")
    t = t.replace("white rice burner", "white rice").replace("farther rice", "fried rice")
    t = t.replace("mood of payment", "payment").replace("mode of payment", "payment")
    return t

def get_qty(text, dish):
    text = text.lower()
    word_to_num = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    for w, n in word_to_num.items():
        text = re.sub(rf"\b{w}\b", str(n), text)
    m = re.search(r"(\d+)\s*(?:packs?|portions?|plates?|x)?\s*(?:of\s+)?" + re.escape(dish), text)
    if m:
        return int(m.group(1))
    return 1

def save_name(state: State):
    last = state["messages"][-1].content.lower().strip()
    if "my name is" in last:
        name = last.split("my name is")[-1].strip().split()[0].strip(".,!").capitalize()
        return {"name": name}
    if last.startswith("i'm ") or last.startswith("i am "):
        if "coming" not in last and "pick" not in last and "delivery" not in last:
            name = last.replace("i'm ", "").replace("i am ", "").strip().split()[0].strip(".,!").capitalize()
            if len(name) < 15:
                return {"name": name}
    return {}
def delivery_and_calculate(state: State):
    raw = state["messages"][-1].content
    last = fix_typos(raw)
    old_total = state.get("total", 0) or 0
    old_history = state.get("order_history", "") or ""
    old_order_type = state.get("order_type", "") or ""
    old_location = state.get("delivery_location", "") or ""
    old_payment = state.get("payment_method", "") or ""
    old_shown = state.get("payment_shown", False) or False

    if "thank you" in last or last.strip() == "thanks":
        return {"total": old_total, "order_history": old_history, "order_type": old_order_type, "delivery_location": old_location, "payment_method": old_payment, "payment_shown": old_shown}

    if last.strip() in ["paid", "i have paid", "i've paid", "done paying", "i have transferred"]:
        return {"total": old_total, "order_history": old_history, "order_type": old_order_type, "delivery_location": old_location, "payment_method": old_payment, "payment_shown": True}

    # PAYMENT - catch ANY way: "pos", "am paying with pos", "i will pay with pos"
    if old_total > 0 and old_history and old_order_type and not old_payment:
        if "pos" in last:
            return {"total": old_total, "order_history": old_history, "order_type": old_order_type, "delivery_location": old_location, "payment_method": "POS", "payment_shown": False}
        if "transfer" in last:
            return {"total": old_total, "order_history": old_history, "order_type": old_order_type, "delivery_location": old_location, "payment_method": "Transfer", "payment_shown": False}
        if "cash" in last:
            return {"total": old_total, "order_history": old_history, "order_type": old_order_type, "delivery_location": old_location, "payment_method": "Cash", "payment_shown": False}

    # *** REPLACE / CANCEL + NEW DISH - MUST COME FIRST ***
    # "cancel my order, i want ogbono" -> wipe old, add ogbono
    is_replace = "instead" in last or ("cancel" in last and any(x in last for x in ["i want", "give me", "i need"]))
    if is_replace and "cancel" in last:
        old_total = 0
        old_history = ""
        old_order_type = ""
        old_location = ""
        old_payment = ""
        # Keep only the new dish part: "i want ogbono"
        last = re.sub(r".*?cancel[^,]*,?\s*", "", last)
        if not last:
            last = "i want ogbono"
        # Fall through to ordering below with cleared old order

    # CANCEL EVERYTHING - ONLY if no new dish
    elif any(x in last for x in ["cancel everything", "cancel all", "start over", "cancel my order", "cancel the order", "i don't want the order", "i dont want the order"]):
        return {"total": 0, "order_history": "", "delivery_location": "", "order_type": "", "payment_method": "", "payment_shown": False}

    today = (datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%A")
    today_dishes = MENU_BY_DAY.get(today, [])
    allow_off_day = any(x in last for x in ["yes add", "add it anyway", "still want", "yes i want", "yes, add", "give me anyway", "i still want"])

    is_question = any(x in last for x in ["do you have", "do u have", "do you serve", "is there", "is it available", "do you sell", "have you got", "what do you have", "what is on", "what's on", "menu for today"])
    is_ordering = any(x in last for x in ["give me", "i want", "i need", "i will take", "i'll take", "add", "order", "get me", "buy", "bring me", "let me have", "can i get", "can i have"])
    if is_question and not is_ordering:
        return {"total": old_total, "order_history": old_history, "order_type": old_order_type, "delivery_location": old_location, "payment_method": old_payment, "payment_shown": old_shown}

    order_type = old_order_type
    if "pick up" in last or "pickup" in last or "i will pick" in last or "i will come" in last or "coming for pickup" in last:
        order_type = "pickup"
        if "Delivery" in old_history:
            m = re.search(r"Delivery .*? = N(\d+)", old_history)
            if m:
                old_total -= int(m.group(1))
            old_history = re.sub(r"\| Delivery .*? = N\d+", "", old_history).strip(" |")
            return {"total": old_total, "order_history": old_history, "order_type": "pickup", "delivery_location": "pickup", "payment_method": old_payment, "payment_shown": old_shown}
    if "delivery" in last and old_history:
        order_type = "delivery"

    total = old_total
    history = old_history
    # Cancel ONE item: "cancel jollof, give me fried rice"
    if "cancel" in last and "cancel everything" not in last and "cancel the order" not in last and "cancel my order" not in last and not is_replace:
        for dish, price in PRICES.items():
            if dish in last:
                qty = get_qty(last, dish)
                m = re.search(r"(\d+)\s*x\s*" + re.escape(dish), history)
                if m and ("give me" in last or "instead" in last):
                    qty = int(m.group(1))
                total -= price * qty
                history = history.replace(f"{qty} x {dish} = N{price*qty}", "").replace("  ", " ").strip()
                if total < 0: total = 0

    food_add = 0
    new_items = []
    add_text = last
    if "cancel" in last and ("give me" in last or "instead" in last) and not is_replace:
        if "give me" in last:
            add_text = last.split("give me")[-1]
        else:
            add_text = last.split("instead")[-1]

    if is_ordering or "cancel" in last or is_replace:
        for dish, price in PRICES.items():
                if dish == "water" and "bottled water" in add_text:
                    continue
                if dish not in DRINKS and dish not in today_dishes and not allow_off_day:
                    print(f"[BLOCKED: {dish} is NOT for {today}, not added]")
                    continue
                qty = get_qty(add_text, dish)
                food_add += price * qty
                new_items.append(f"{qty} x {dish} = N{price*qty}")

    delivery_fee = 0
    delivery_loc = old_location
    for area, details in DELIVERY_AREAS.items():
        if area in last:
            delivery_loc = area
            order_type = "delivery"
            delivery_fee = 0 if (total + food_add) > 10000 else details["fee"]
            break

    new_total = total + food_add + delivery_fee
    new_history = history
    if new_items:
        new_history = (history + " | " + ", ".join(new_items)).strip(" |")
    if delivery_fee > 0:
        new_history += f" | Delivery {delivery_loc} = N{delivery_fee}"
    if delivery_fee == 0 and delivery_loc and delivery_loc != "pickup" and "delivery" in last and "Delivery" not in new_history and old_location != delivery_loc:
        new_history += f" | Delivery {delivery_loc} = FREE"

    return {"delivery_location": delivery_loc, "total": new_total, "order_history": new_history, "order_type": order_type, "payment_method": old_payment, "payment_shown": old_shown}

def retrieve_menu(state: State):
    last = state["messages"][-1].content
    found = retriever.invoke(last)
    menu = "\n\n".join([d.page_content for d in found])
    return {"menu_context": menu}

def chat_with_node(state: State):
    menu = state.get("menu_context", "")
    name = state.get("name", "")
    location = state.get("delivery_location", "")
    order_type = state.get("order_type", "")
    payment = state.get("payment_method", "")
    payment_shown = state.get("payment_shown", False)
    total = state.get("total", 0) or 0
    history_text = state.get("order_history", "")
    last_q = state["messages"][-1].content
    last_lower = last_q.lower()
    today = (datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%A")
    today_menu = ", ".join(MENU_BY_DAY.get(today, []))
    display_name = f" {name}" if name else ""
    today_dishes_str = ", ".join([d.capitalize() for d in MENU_BY_DAY.get(today, [])])
    from langchain_core.messages import AIMessage

    if last_lower.strip() in ["paid", "i have paid", "i've paid", "done paying", "i have transferred"]:
        return {"messages": [AIMessage(content=f"Alright sir{display_name}, thank you for your patronage! We appreciate you, enjoy your meal!")]}

    # PAYMENT just chosen - show account, NEVER greet again
    if payment and not payment_shown and ("pos" in last_lower or "transfer" in last_lower or "cash" in last_lower):
        acct = PAYMENT_ACCOUNTS.get(payment, "0XXXXXXX")
        if payment == "Cash":
            return {"messages": [AIMessage(content="Okay sir, Cash, no problem. Please pay on delivery / pickup. Thank you sir, thank you for your patronage!")]}
        return {"messages": [AIMessage(content=f"Okay sir, here is the {payment} account for payment: {acct}. Please let me know when you have paid.")]}

    if "thank you" in last_lower or "thanks" in last_lower:
        return {"messages": [AIMessage(content=f"You're welcome{display_name}, enjoy your meal! Thank you for choosing Shalom Savory Spots.")]}

    # REPLACE: cancel + want new dish - give new dish, NOT ask problem
    if "cancel" in last_lower and ("instead" in last_lower or "i want" in last_lower):
        # Find which dish user wants
        wanted = ""
        for d in PRICES.keys():
            if d in last_lower:
                wanted = d.capitalize()
        if wanted and history_text:
            return {"messages": [AIMessage(content=f"Okay sir{display_name}, I have cancelled your previous order. Here is {wanted} for you. Your total is N{total}. Are you coming for pickup or delivery?")]}

    # CANCEL EVERYTHING ALONE - ask problem, suggest ONLY today menu
    if "instead" not in last_lower and "i want" not in last_lower and any(x in last_lower for x in ["cancel the order", "cancel my order", "cancel everything", "i don't want the order", "i dont want the order"]):
        return {"messages": [AIMessage(content=f"Okay sir{display_name}, what is the problem? What would you like me to do? Would you like to order from today's menu? We have {today_dishes_str} today.")]}

    is_close = any(w in last_lower for w in ["close order", "thats all", "that's all", "all for now", "that's it", "thats it", "no more", "done", "finish", "complete", "summarize", "summarize my order", "finalize"])
    stage_instruction = ""
    if history_text and not order_type and any(x in last_lower for x in ["give me", "i want", "add", "order"]):
        stage_instruction = f"User just ordered. Say: 'Okay sir{display_name}, {history_text}, your total order is N{total}. Are you coming for pickup or delivery?' Use EXACT total N{total}. Then STOP."
    elif history_text and order_type == "delivery" and not location:
        stage_instruction = "User said delivery but no location yet. Say: 'Please send us your location for delivery.' Then STOP."
    elif history_text and (order_type == "pickup" or (order_type == "delivery" and location)) and not payment:
        if "pickup" in last_lower or "delivery" in last_lower or (location and location.lower() in last_lower) or "alihami" in last_lower:
            stage_instruction = f"Pickup/delivery confirmed. Order: {history_text}, Total: N{total}. Ask: 'Sir, are you paying with Transfer or Cash or POS?' Use EXACT total N{total}. Then STOP."
    elif is_close and not order_type:
        stage_instruction = f"User said thats all, but we do NOT know pickup or delivery yet. Say: 'Your order is {history_text}. Are you coming for pickup or delivery?' Then STOP."
    elif is_close and order_type and not payment:
        stage_instruction = f"Summarize: {history_text}, Total N{total}, then ask: 'Sir, are you paying with Transfer or Cash or POS?' Use EXACT total N{total}. Then STOP."

    prompt = f"""You are a friendly, polite waiter for Shalom Savory Spots. You MUST speak proper, clean English always. NEVER use Pidgin or broken English. NEVER say "you want make I", "I don cancel", "I don add". Say "Would you like me to", "I have cancelled", "I have added".
Today is {today}. Today's menu is: {today_menu}.
Customer name: {name}
Delivery location: {location}
Order type: {order_type}
Payment method: {payment}
TOTAL FROM PYTHON - ONLY TRUE TOTAL, USE THIS EXACT NUMBER, NEVER CALCULATE YOUR OWN: N{total}
ORDER HISTORY: {history_text}
MENU (from PDF):
{menu}
USER QUESTION: {last_q}
{stage_instruction}
RULES:
- Speak proper English only. Be polite.
- Greeting: If user say "Hello my name is John", say "Hello John, welcome to Shalom Savory Spots, what can I offer you today? Here is today's menu: {today_menu}"
- NEVER greet again in the middle of an order. If user is already ordering / paying, do NOT say Hello welcome again.
- Menu for today: ONLY today's menu ({today}).
- NOT AVAILABLE - POLITE: "Sorry, we do not have [Dish] today. [Dish] is only on [Day(s)]. We only have [Today Menu] today. Would you like anything else?" DISH_DAY: {DISH_DAY_TEXT}
- If user order dish NOT for today, ask "Would you still like it? Please say 'Yes, add it anyway' if you want it." DO NOT add unless they say yes.
- Cancel one item: "Okay{display_name}, I have cancelled Jollof, I have added Fried Rice instead."
- Add extra: Confirm you have added. Use PYTHON TOTAL.
- CANCEL + NEW DISH: If user says cancel my order, I want Ogbono, say "Okay sir, I have cancelled your previous order. Here is Ogbono Soup for you. Your total is N{total}. Are you coming for pickup or delivery?"
- CANCEL ALONE: Suggest ONLY today menu ({today_dishes_str}). Say: "Okay sir, what is the problem? What would you like me to do?"
- PICKUP OR DELIVERY: After order, MUST say total (PYTHON TOTAL) + "Are you coming for pickup or delivery?"
- If delivery, ask: "Please send us your location for delivery."
- If pickup, say: "Okay, pickup, no delivery fee. Your total is N{total}."
- PAYMENT: After pickup/delivery confirmed, MUST ask: "Sir, are you paying with Transfer or Cash or POS?"
- SINGLE CALCULATION: NEVER calculate your own total. Use PYTHON TOTAL only.
- ONLY ask "Would you like anything else?" if user is still ordering.
- KNOW WHERE TO STOP. After "Thank you for your patronage", STOP.
"""
    response = model_llm.invoke(prompt)
    return {"messages": [response]}

graph = StateGraph(State)
graph.add_node("save_name", save_name)
graph.add_node("delivery", delivery_and_calculate)
graph.add_node("retrieve", retrieve_menu)
graph.add_node("chat", chat_with_node)
graph.add_edge(START, "save_name")
graph.add_edge("save_name", "delivery")
graph.add_edge("delivery", "retrieve")
graph.add_edge("retrieve", "chat")
graph.add_edge("chat", END)
app = graph.compile()
