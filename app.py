import streamlit as st

st.set_page_config(page_title="Tata Play Copilot", page_icon="📺")

# --- Beautiful Design ---
st.markdown("""
<style>
    .main { background-color: #FFF5F5; }
    .stButton>button { background-color: #E31837; color: white; border-radius: 20px; height: 45px; width: 100%; font-weight: bold; border: none; }
    .stButton>button:hover { background-color: #B3122B; color: white; }
    h1 { color: #E31837; text-align: center; }
</style>
""", unsafe_allow_html=True)

st.title("📺 Tata Play Copilot")
st.markdown("<p style='text-align: center; font-size: 18px;'>Your Personal Tata Play Assistant ❤️</p>", unsafe_allow_html=True)
st.divider()

# --- Quick Buttons ---
st.write("**👇 Tap a button for quick help:**")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("💰 Recharge"):
        st.session_state.quick = "How to recharge?"
    if st.button("📦 My Pack"):
        st.session_state.quick = "What is in my pack?"
with col2:
    if st.button("🎁 Offers"):
        st.session_state.quick = "What are the offers?"
    if st.button("📞 Customer Care"):
        st.session_state.quick = "Customer care number?"
with col3:
    if st.button("📡 No Signal"):
        st.session_state.quick = "No signal issue"
    if st.button("🆕 New Connection"):
        st.session_state.quick = "New connection price?"

st.divider()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "quick" not in st.session_state:
    st.session_state.quick = ""

# Show old messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Handle button click
question = st.session_state.quick
if question:
    st.session_state.quick = ""  # clear it
else:
    question = st.chat_input("Ask about Tata Play...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    q = question.lower()
    if "recharge" in q:
        answer = "To recharge: Go to Tata Play app > Recharge > Choose pack > Pay with UPI/Card. Or give missed call to 1800-208-6633."
    elif "pack" in q:
        answer = "Your pack has 150+ channels including Star Plus, Sony, Zee TV, Colors, and Sports channels. Go to Tata Play app > My Account > My Pack."
    elif "offer" in q:
        answer = "🎁 Current Offers:\n1) Recharge for 6 months, get 1 month FREE\n2) HD Box at Rs. 1499 only\n3) OTT apps at Rs. 99/month"
    elif "customer" in q or "care" in q:
        answer = "📞 Tata Play Customer Care: 1800-208-6633 (Toll Free). Available 24x7."
    elif "signal" in q:
        answer = "For signal issue: 1) Check cable is tight 2) Restart set-top box 3) If still no signal, call 1800-208-6633."
    elif "new connection" in q or "new" in q:
        answer = "For New Connection: Visit tataplay.com or call 1800-208-6633. HD Box starts at Rs. 1499 + installation. You will get 1 month free pack."
    elif "add" in q and "channel" in q:
        answer = "To add a channel: Open Tata Play app > Manage Packs > Add Channels > Select channel > Confirm."
    elif "balance" in q or "expiry" in q:
        answer = "To check balance & expiry: Give missed call to 1800-208-6633 from your registered mobile, or open Tata Play app > My Account."
    elif "language" in q:
        answer = "To change language: Go to Tata Play app > Settings > Language > Select Telugu / Hindi / English."
    elif "set top" in q or "box price" in q or "price" in q:
        answer = "Set-Top Box Prices: SD Box - Rs. 1299, HD Box - Rs. 1499, 4K Box - Rs. 2999."
    elif "ott" in q:
        answer = "You can add OTT: Tata Play Binge+ gives Netflix, Prime, Disney+ Hotstar, Zee5 in one pack starting Rs. 199/month."
    elif "hi" in q or "hello" in q:
        answer = "Hello! How can I help you with Tata Play today? Tap a button above or type your question!"
    else:
        answer = "I can help with recharge, packs, offers, new connection, OTT, set-top box, language and signal issues. Try tapping a button above!"

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.write(answer)